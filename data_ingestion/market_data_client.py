# data_ingestion/market_data_client.py - Fixed structure with real data capability
import yfinance as yf
import redis
import json
import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import time
import logging
import random

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MarketDataClient:
    """Market Data Client with real data from Alpha Vantage and mock data fallback"""
    
    def __init__(self, redis_client=None, use_mock_data=False):
        """Initialize the market data client"""
        self.use_mock_data = use_mock_data
        self.api_key = "gEQVUuSYhVw8wyLXZ73L1pQ4LtcXi8mM"  # Your Alpha Vantage key
        
        try:
            self.redis_client = redis_client or redis.Redis(
                host='localhost', 
                port=6379, 
                db=0,
                decode_responses=True
            )
            self.redis_client.ping()
            logger.info("✅ Redis connection established")
        except Exception as e:
            logger.warning(f"⚠️ Redis connection failed: {e}. Running without cache.")
            self.redis_client = None
    
    def _get_from_cache(self, key: str) -> Optional[Dict]:
        """Get data from Redis cache if available"""
        if not self.redis_client:
            return None
        
        try:
            cached_data = self.redis_client.get(key)
            if cached_data:
                logger.info(f"📊 Cache hit for {key}")
                return json.loads(cached_data)
        except Exception as e:
            logger.warning(f"Cache read error for {key}: {e}")
        
        return None
    
    def _set_cache(self, key: str, data: Dict, ttl: int = 60):
        """Set data in Redis cache with TTL"""
        if not self.redis_client:
            return
        
        try:
            self.redis_client.setex(key, ttl, json.dumps(data, default=str))
        except Exception as e:
            logger.warning(f"Cache write error for {key}: {e}")
    
    def get_real_historical_data(self, symbol, years=2):
        """Get real historical data from Alpha Vantage"""
        
        url = 'https://www.alphavantage.co/query'
        params = {
            'function': 'TIME_SERIES_DAILY',
            'symbol': symbol,
            'outputsize': 'full',
            'apikey': self.api_key
        }
        
        try:
            response = requests.get(url, params=params, timeout=30)
            data = response.json()
            
            if 'Time Series (Daily)' in data:
                ts_data = data['Time Series (Daily)']
                
                df_data = []
                for date_str, values in ts_data.items():
                    df_data.append({
                        'Date': pd.to_datetime(date_str),
                        'Open': float(values['1. open']),
                        'High': float(values['2. high']),
                        'Low': float(values['3. low']),
                        'Close': float(values['4. close']),
                        'Volume': int(values['5. volume'])
                    })
                
                df = pd.DataFrame(df_data)
                df.set_index('Date', inplace=True)
                df.sort_index(inplace=True)
                
                # Get recent years
                cutoff_date = datetime.now() - timedelta(days=years*365)
                df = df[df.index >= cutoff_date]
                
                logger.info(f"Retrieved {len(df)} days of real data for {symbol}")
                return df
            
            else:
                logger.warning(f"API response error for {symbol}")
                return None
                
        except Exception as e:
            logger.warning(f"Real data fetch failed: {e}")
            return None
    
    def get_historical_data(self, symbol: str, period: str = "1y") -> pd.DataFrame:
        """Get historical data - try real data first, fallback to mock"""
        
        cache_key = f"historical:{symbol.upper()}:{period}"
        
        # Try real data first (unless mock mode enabled)
        if not self.use_mock_data:
            try:
                real_data = self.get_real_historical_data(symbol)
                if real_data is not None and len(real_data) > 100:
                    return real_data
            except Exception as e:
                logger.warning(f"Real data failed for {symbol}: {e}")
        
        # Fallback to mock data
        logger.info(f"📊 Using mock historical data for {symbol}")
        return self._generate_mock_historical_data(symbol, period)
    
    def _generate_mock_historical_data(self, symbol: str, period: str = "1mo") -> pd.DataFrame:
        """Generate realistic mock historical data"""
        
        # Determine number of days
        period_days = {
            '1d': 1, '5d': 5, '1mo': 30, '3mo': 90, 
            '6mo': 180, '1y': 365, '2y': 730
        }
        
        days = period_days.get(period, 30)
        
        # Base prices
        base_prices = {
            'AAPL': 150.0, 'MSFT': 285.0, 'GOOGL': 125.0, 'TSLA': 245.0,
            'SPY': 415.0, 'QQQ': 385.0
        }
        
        base_price = base_prices.get(symbol.upper(), 100.0)
        
        # Generate dates (business days only)
        end_date = datetime.now()
        start_date = end_date - timedelta(days=int(days * 1.4))
        dates = pd.date_range(start=start_date, end=end_date, freq='B')[:days]
        
        # Generate realistic price series
        np.random.seed(hash(symbol) % 2147483647)
        
        prices = []
        current_price = base_price
        
        for i in range(len(dates)):
            daily_return = np.random.normal(0.0005, 0.02)
            current_price *= (1 + daily_return)
            prices.append(current_price)
        
        # Create OHLCV data
        data = []
        for i, (date, close) in enumerate(zip(dates, prices)):
            daily_range = close * 0.025
            high = close + np.random.uniform(0, daily_range * 0.6)
            low = close - np.random.uniform(0, daily_range * 0.6)
            open_price = low + np.random.uniform(0, high - low)
            
            # Ensure OHLC validity
            high = max(high, open_price, close)
            low = min(low, open_price, close)
            
            volume = np.random.randint(10000000, 100000000)
            
            data.append({
                'Open': round(open_price, 2),
                'High': round(high, 2),
                'Low': round(low, 2),
                'Close': round(close, 2),
                'Volume': volume
            })
        
        df = pd.DataFrame(data, index=dates)
        return df
    
    def get_live_data(self, symbol: str) -> Dict:
        """Get current stock price"""
        cache_key = f"stock_price:{symbol.upper()}"
        
        # Check cache first
        cached_data = self._get_from_cache(cache_key)
        if cached_data:
            return cached_data
        
        # Use mock data if enabled
        if self.use_mock_data:
            logger.info(f"📊 Using mock data for {symbol}")
            data = self._get_mock_stock_data(symbol)
            self._set_cache(cache_key, data, 60)
            return data
        
        # Try real data from Alpha Vantage
        try:
            url = 'https://www.alphavantage.co/query'
            params = {
                'function': 'GLOBAL_QUOTE',
                'symbol': symbol,
                'apikey': self.api_key
            }
            
            response = requests.get(url, params=params, timeout=15)
            data = response.json()
            
            if 'Global Quote' in data:
                quote = data['Global Quote']
                
                price_data = {
                    'symbol': symbol.upper(),
                    'price': float(quote['05. price']),
                    'change': float(quote['09. change']),
                    'change_percent': float(quote['10. change percent'].replace('%', '')),
                    'volume': int(quote['06. volume']),
                    'high': float(quote['03. high']),
                    'low': float(quote['04. low']),
                    'open': float(quote['02. open']),
                    'timestamp': datetime.now().isoformat(),
                    'status': 'success',
                    'data_source': 'alpha_vantage'
                }
                
                self._set_cache(cache_key, price_data, 60)
                return price_data
            
        except Exception as e:
            logger.warning(f"Alpha Vantage real-time data failed: {e}")
        
        # Fallback to mock data
        data = self._get_mock_stock_data(symbol)
        self._set_cache(cache_key, data, 60)
        return data
    
    def _get_mock_stock_data(self, symbol: str) -> Dict:
        """Generate mock stock data"""
        base_prices = {
            'AAPL': 150.0, 'MSFT': 285.0, 'GOOGL': 125.0, 'TSLA': 245.0,
            'SPY': 415.0, 'QQQ': 385.0
        }
        
        base_price = base_prices.get(symbol.upper(), 100.0)
        price_change = random.uniform(-0.05, 0.05)
        current_price = base_price * (1 + price_change)
        change = current_price - base_price
        change_percent = (change / base_price) * 100
        
        return {
            'symbol': symbol.upper(),
            'price': round(current_price, 2),
            'change': round(change, 2),
            'change_percent': round(change_percent, 2),
            'volume': random.randint(10000000, 100000000),
            'high': round(current_price * 1.02, 2),
            'low': round(current_price * 0.98, 2),
            'open': round(current_price * 0.995, 2),
            'timestamp': datetime.now().isoformat(),
            'status': 'success',
            'data_source': 'mock'
        }
    
