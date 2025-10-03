# Updated ml_models/price_prediction.py - Replace synthetic data with real data training
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import RobustScaler
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import r2_score, mean_absolute_error
from datetime import datetime, timedelta
import joblib
import warnings
warnings.filterwarnings('ignore')

class MLPricePredictionEngine:
    def __init__(self, alpha_vantage_key="gEQVUuSYhVw8wyLXZ73L1pQ4LtcXi8mM"):
        self.api_key = alpha_vantage_key
        self.models = {}
        self.scalers = {}
        self.feature_selectors = {}
        self.training_data = {}
        
        print("ML Price Prediction Engine initialized with real data capability")
        
        # Try to load existing real-data models
        try:
            self.load_pretrained_models()
        except:
            print("No pre-trained real data models found. Will train on first prediction request.")
    
    def fetch_real_market_data(self, symbol, years=3):
        """Fetch real market data from Alpha Vantage"""
        
        print(f"Fetching real market data for {symbol}...")
        
        url = 'https://www.alphavantage.co/query'
        params = {
            'function': 'TIME_SERIES_DAILY',
            'symbol': symbol,
            'outputsize': 'full',  # Get full historical data
            'apikey': self.api_key
        }
        
        try:
            response = requests.get(url, params=params, timeout=30)
            data = response.json()
            
            if 'Error Message' in data:
                print(f"API Error: {data['Error Message']}")
                return None
            
            if 'Note' in data:
                print(f"Rate limit hit: {data['Note']}")
                # Try with compact data instead
                params['outputsize'] = 'compact'
                response = requests.get(url, params=params, timeout=30)
                data = response.json()
            
            if 'Time Series (Daily)' not in data:
                print(f"No time series data in response")
                return None
            
            # Convert to DataFrame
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
            
            # Get specified years of data
            cutoff_date = datetime.now() - timedelta(days=years*365)
            df = df[df.index >= cutoff_date]
            
            # Data quality checks
            df = df[df['Volume'] > 0]  # Remove zero volume days
            df = df[df['High'] > df['Low']]  # Remove invalid price data
            
            print(f"Retrieved {len(df)} trading days from {df.index.min().date()} to {df.index.max().date()}")
            
            return df
            
        except Exception as e:
            print(f"Data fetch failed: {e}")
            return None
    
    def create_real_market_features(self, data):
        """Create features from real market data"""
        df = data.copy()
        
        # Basic return features
        df['returns'] = df['Close'].pct_change()
        df['log_returns'] = np.log(df['Close']).diff()
        
        # Multi-timeframe technical indicators
        for period in [5, 10, 20, 50]:
            # Moving averages and momentum
            df[f'sma_{period}'] = df['Close'].rolling(period).mean()
            df[f'momentum_{period}'] = df['Close'].pct_change(period)
            df[f'price_to_sma_{period}'] = df['Close'] / df[f'sma_{period}'] - 1
            
            # Volatility measures
            df[f'volatility_{period}'] = df['returns'].rolling(period).std() * np.sqrt(252)
            df[f'vol_ratio_{period}'] = df[f'volatility_{period}'] / df['volatility_20']
        
        # RSI with multiple timeframes
        for period in [14, 21]:
            delta = df['Close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
            rs = gain / loss
            df[f'rsi_{period}'] = 100 - (100 / (1 + rs))
        
        # Bollinger Band features
        bb_period = 20
        sma_bb = df['Close'].rolling(bb_period).mean()
        std_bb = df['Close'].rolling(bb_period).std()
        df['bb_upper'] = sma_bb + (2 * std_bb)
        df['bb_lower'] = sma_bb - (2 * std_bb)
        df['bb_position'] = (df['Close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / sma_bb
        
        # Volume analysis
        df['volume_sma'] = df['Volume'].rolling(20).mean()
        df['volume_ratio'] = df['Volume'] / df['volume_sma']
        df['price_volume_trend'] = df['returns'] * np.log1p(df['volume_ratio'])
        
        # Market microstructure
        df['high_low_range'] = (df['High'] - df['Low']) / df['Close']
        df['close_position'] = (df['Close'] - df['Low']) / (df['High'] - df['Low'])
        df['gap'] = (df['Open'] - df['Close'].shift(1)) / df['Close'].shift(1)
        
        # Volatility clustering detection
        short_vol = df['returns'].rolling(10).std()
        long_vol = df['returns'].rolling(50).std()
        df['vol_regime'] = (short_vol > long_vol).astype(int)
        
        # Trend strength
        df['trend_strength'] = abs(df['Close'] - df['sma_20']) / df['volatility_20']
        
        # Lag features (important for time series)
        for lag in range(1, 6):
            df[f'return_lag_{lag}'] = df['returns'].shift(lag)
            df[f'volume_ratio_lag_{lag}'] = df['volume_ratio'].shift(lag)
        
        return df
    
    def train_on_real_data(self, symbol, target_days=5):
        """Train models on real market data instead of synthetic"""
        
        print(f"Training on real market data for {symbol}")
        
        # Fetch real data
        data = self.fetch_real_market_data(symbol, years=3)
        
        if data is None or len(data) < 500:
            print(f"Insufficient real data for {symbol}. Need at least 500 trading days.")
            return False
        
        # Create features from real data
        df = self.create_real_market_features(data)
        
        # Create prediction targets
        df[f'future_return_{target_days}d'] = df['Close'].pct_change(target_days).shift(-target_days)
        df = df.dropna()
        
        if len(df) < 300:
            print(f"After feature engineering: {len(df)} samples. May be insufficient.")
        
        # Prepare features
        feature_cols = [c for c in df.columns 
                       if not c.startswith('future_') 
                       and c not in ['Open', 'High', 'Low', 'Close', 'Volume']]
        
        X = df[feature_cols]
        y = df[f'future_return_{target_days}d']
        
        print(f"Real data training: {len(X)} samples, {len(feature_cols)} features")
        
        # Feature selection for real data
        selector = SelectKBest(score_func=f_regression, k=min(25, len(feature_cols)))
        X_selected = selector.fit_transform(X.fillna(0), y)
        selected_features = [feature_cols[i] for i in selector.get_support(indices=True)]
        
        # Time series validation
        tscv = TimeSeriesSplit(n_splits=4, test_size=50)
        
        # Train multiple models
        models = {
            'random_forest': RandomForestRegressor(
                n_estimators=200, max_depth=12, min_samples_split=15,
                max_features='sqrt', random_state=42
            ),
            'gradient_boost': GradientBoostingRegressor(
                n_estimators=150, learning_rate=0.1, max_depth=5,
                min_samples_split=20, random_state=42
            )
        }
        
        model_results = {}
        
        for model_name, model in models.items():
            print(f"Training {model_name} on real {symbol} data...")
            
            # Time series cross-validation
            cv_scores = []
            cv_directions = []
            
            for train_idx, test_idx in tscv.split(X_selected):
                X_train_cv, X_test_cv = X_selected[train_idx], X_selected[test_idx]
                y_train_cv, y_test_cv = y.iloc[train_idx], y.iloc[test_idx]
                
                # Scale for this fold
                scaler = RobustScaler()
                X_train_scaled = scaler.fit_transform(X_train_cv)
                X_test_scaled = scaler.transform(X_test_cv)
                
                # Train and predict
                model.fit(X_train_scaled, y_train_cv)
                pred_cv = model.predict(X_test_scaled)
                
                cv_score = r2_score(y_test_cv, pred_cv)
                cv_direction = np.mean((y_test_cv > 0) == (pred_cv > 0))
                
                cv_scores.append(cv_score)
                cv_directions.append(cv_direction)
            
            avg_r2 = np.mean(cv_scores)
            avg_direction = np.mean(cv_directions)
            
            model_results[model_name] = {
                'avg_r2': avg_r2,
                'avg_direction_accuracy': avg_direction,
                'cv_scores': cv_scores
            }
            
            print(f"  Cross-validation R²: {avg_r2:.4f} (±{np.std(cv_scores):.3f})")
            print(f"  Direction Accuracy: {avg_direction:.1%}")
        
        # Select best model based on direction accuracy (more important for trading)
        best_model_name = max(model_results.keys(), 
                             key=lambda x: model_results[x]['avg_direction_accuracy'])
        
        best_model = models[best_model_name]
        
        # Final training on all data
        scaler = RobustScaler()
        X_final_scaled = scaler.fit_transform(X_selected)
        best_model.fit(X_final_scaled, y)
        
        # Save trained models
        self.models[f'{symbol}_{target_days}d'] = best_model
        self.scalers[f'{symbol}_{target_days}d'] = scaler
        self.feature_selectors[f'{symbol}_{target_days}d'] = selector
        
        print(f"\nBest model for {symbol}: {best_model_name}")
        print(f"Direction Accuracy: {model_results[best_model_name]['avg_direction_accuracy']:.1%}")
        print(f"R² Score: {model_results[best_model_name]['avg_r2']:.4f}")
        
        # Save to disk
        model_file = f"real_data_model_{symbol}_{datetime.now().strftime('%Y%m%d')}.joblib"
        joblib.dump({
            'models': self.models,
            'scalers': self.scalers,
            'feature_selectors': self.feature_selectors,
            'selected_features': selected_features,
            'training_info': {
                'symbol': symbol,
                'data_points': len(X),
                'date_range': f"{df.index.min().date()} to {df.index.max().date()}",
                'best_model': best_model_name,
                'performance': model_results[best_model_name]
            }
        }, model_file)
        
        print(f"Real data trained models saved to: {model_file}")
        
        return True
    
    def get_ml_enhanced_market_analysis(self, symbol, price_data=None):
        """Updated to use real data trained models"""
        
        # Train on real data if not already trained for this symbol
        model_key = f'{symbol}_5d'
        
        if model_key not in self.models:
            print(f"No trained model for {symbol}. Training on real data...")
            success = self.train_on_real_data(symbol, target_days=5)
            
            if not success:
                return {"error": "Could not train on real data", "symbol": symbol}
        
        try:
            # If price_data provided, use it; otherwise fetch fresh data
            if price_data is None or len(price_data) == 0:
                price_data = self.fetch_real_market_data(symbol, years=1)
            
            if price_data is None:
                return {"error": "Could not fetch market data", "symbol": symbol}
            
            # Create features
            df = self.create_real_market_features(price_data)
            
            if len(df) < 50:
                return {"error": "Insufficient data for analysis", "symbol": symbol}
            
            # Use trained model for prediction
            feature_cols = [c for c in df.columns 
                           if not c.startswith('future_') 
                           and c not in ['Open', 'High', 'Low', 'Close', 'Volume']]
            
            X = df[feature_cols].fillna(0)
            
            # Apply saved feature selection and scaling
            selector = self.feature_selectors[model_key]
            scaler = self.scalers[model_key]
            model = self.models[model_key]
            
            X_selected = selector.transform(X)
            X_scaled = scaler.transform(X_selected)
            
            # Get latest data point for prediction
            latest_features = X_scaled[-1:] 
            
            # Make prediction
            prediction = model.predict(latest_features)[0]
            
            # Additional analysis
            current_price = df['Close'].iloc[-1]
            volatility = df['returns'].rolling(20).std().iloc[-1] * np.sqrt(252)
            trend = "bullish" if df['sma_20'].iloc[-1] < current_price else "bearish"
            
            return {
                'symbol': symbol,
                'current_price': current_price,
                'predicted_5d_return': prediction,
                'direction': 'bullish' if prediction > 0 else 'bearish',
                'confidence': min(abs(prediction) * 100, 95),  # Convert to confidence percentage
                'volatility': volatility,
                'trend': trend,
                'model_type': 'real_data_trained',
                'data_source': 'alpha_vantage'
            }
            
        except Exception as e:
            print(f"ML analysis failed: {e}")
            return {"error": str(e), "symbol": symbol}
    
    def predict_price_direction(self, current_data, days_ahead=5):
        """Predict price direction using real data trained models"""
        
        if current_data is None or len(current_data) == 0:
            return {"error": "No price data provided"}
        
        try:
            # Extract symbol from data or use default
            symbol = 'AAPL'  # Default for now
            
            # Get enhanced analysis
            analysis = self.get_ml_enhanced_market_analysis(symbol, current_data)
            
            if 'error' in analysis:
                return analysis
            
            direction = analysis.get('direction', 'neutral')
            confidence = analysis.get('confidence', 50)
            predicted_return = analysis.get('predicted_5d_return', 0)
            
            return {
                'symbol': symbol,
                'days_ahead': days_ahead,
                'direction': direction,
                'expected_return': predicted_return,
                'confidence': confidence,
                'model_source': 'real_market_data'
            }
            
        except Exception as e:
            return {"error": str(e)}
    
    def predict_volatility(self, current_data, days_ahead=30):
        """Predict volatility using real market patterns"""
        
        try:
            if len(current_data) < 50:
                return {"error": "Insufficient data for volatility prediction"}
            
            # Calculate realized volatilities
            returns = current_data['Close'].pct_change()
            current_vol = returns.rolling(20).std().iloc[-1] * np.sqrt(252)
            
            # Simple volatility prediction based on mean reversion
            long_term_vol = returns.rolling(60).std().iloc[-1] * np.sqrt(252)
            
            # Predict mean reversion toward long-term volatility
            predicted_vol = 0.7 * current_vol + 0.3 * long_term_vol
            
            return {
                'current_volatility': current_vol,
                'predicted_volatility': predicted_vol,
                'volatility_regime': 'high' if current_vol > long_term_vol else 'normal',
                'model_source': 'real_market_data'
            }
            
        except Exception as e:
            return {"error": str(e)}
    
    def load_pretrained_models(self):
        """Load pre-trained real data models if available"""
        
        import glob
        import os
        
        # Look for most recent real data model files
        model_files = glob.glob("real_data_model_*.joblib")
        
        if model_files:
            # Load most recent
            latest_file = max(model_files, key=os.path.getctime)
            print(f"Loading pre-trained real data models from {latest_file}")
            
            saved_data = joblib.load(latest_file)
            
            self.models = saved_data.get('models', {})
            self.scalers = saved_data.get('scalers', {})
            self.feature_selectors = saved_data.get('feature_selectors', {})
            
            print("Pre-trained real data models loaded successfully")
        else:
            print("No pre-trained real data models found")
    
    def batch_train_multiple_symbols(self, symbols=['AAPL', 'MSFT', 'GOOGL', 'TSLA', 'SPY']):
        """Train models on real data for multiple symbols"""
        
        print(f"Batch training on real data for {len(symbols)} symbols")
        
        results = {}
        
        for i, symbol in enumerate(symbols):
            print(f"\nTraining {symbol} ({i+1}/{len(symbols)})...")
            
            try:
                success = self.train_on_real_data(symbol)
                results[symbol] = {'success': success}
                
                # Rate limiting for API
                if i < len(symbols) - 1:
                    print("Waiting for API rate limit...")
                    import time
                    time.sleep(12)  # Alpha Vantage: 5 calls per minute
                    
            except Exception as e:
                print(f"Training failed for {symbol}: {e}")
                results[symbol] = {'success': False, 'error': str(e)}
        
        # Save batch results
        batch_file = f"batch_trained_models_{datetime.now().strftime('%Y%m%d')}.joblib"
        joblib.dump({
            'models': self.models,
            'scalers': self.scalers,
            'feature_selectors': self.feature_selectors,
            'batch_results': results
        }, batch_file)
        
        print(f"Batch training complete. Models saved to: {batch_file}")
        
        return results

# Training workflow for real data
def real_data_training_workflow():
    """Complete workflow for training on real market data"""
    
    workflow = """
REAL DATA TRAINING WORKFLOW:

Step 1: Initialize with API key
engine = MLPricePredictionEngine(alpha_vantage_key="your_key")

Step 2: Train on real data for key symbols
engine.batch_train_multiple_symbols(['AAPL', 'MSFT', 'GOOGL', 'TSLA'])

Step 3: Validate performance
- Test predictions on out-of-sample data
- Check direction accuracy (target >52% for profitability)
- Monitor information coefficient

Step 4: Integration with your API
- Replace synthetic data models in your main.py
- Update model loading in MLPricePredictionEngine
- A/B test against current system

Step 5: Production monitoring
- Track live prediction accuracy
- Retrain models monthly/quarterly
- Monitor for concept drift

Expected Performance with Real Data:
- R² may be lower than 38% (real markets are less predictable)
- Direction accuracy 51-56% is realistic and tradeable
- Focus on consistency and risk management over perfect prediction
"""
    
    return workflow

if __name__ == "__main__":
    # Initialize with your API key
    engine = MLPricePredictionEngine()
    
    print("Starting real data training...")
    print(real_data_training_workflow())
    
    # Train on real AAPL data
    print("\nTraining AAPL on real market data...")
    success = engine.train_on_real_data('AAPL')
    
    if success:
        print("Real data training successful!")
        
        # Test the trained model
        print("\nTesting real data model...")
        test_result = engine.get_ml_enhanced_market_analysis('AAPL')
        print(f"Test result: {test_result}")
        
    else:
        print("Real data training failed. Check API connectivity and data quality.")