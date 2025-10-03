# real_data_ml_optimization.py - Using real financial data with Alpha Vantage
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.preprocessing import RobustScaler
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import r2_score, mean_absolute_error
from datetime import datetime, timedelta
import time
import warnings
warnings.filterwarnings('ignore')

class RealDataMLOptimizer:
    def __init__(self, alpha_vantage_key):
        self.api_key = alpha_vantage_key
        self.optimization_results = {}
    
    def get_real_market_data(self, symbol, outputsize='full'):
        """Get real market data from Alpha Vantage"""
        
        print(f"Fetching real market data for {symbol}...")
        
        url = f'https://www.alphavantage.co/query'
        params = {
            'function': 'TIME_SERIES_DAILY',
            'symbol': symbol,
            'outputsize': outputsize,  # 'full' for 20+ years, 'compact' for 100 days
            'apikey': self.api_key
        }
        
        try:
            response = requests.get(url, params=params, timeout=30)
            data = response.json()
            
            if 'Error Message' in data:
                print(f"API Error: {data['Error Message']}")
                return None
            
            if 'Note' in data:
                print(f"API Note: {data['Note']}")
                return None
            
            if 'Time Series (Daily)' not in data:
                print(f"Unexpected response format: {list(data.keys())}")
                return None
            
            # Convert to DataFrame
            ts_data = data['Time Series (Daily)']
            
            df_data = []
            for date_str, values in ts_data.items():
                try:
                    df_data.append({
                        'Date': pd.to_datetime(date_str),
                        'Open': float(values['1. open']),
                        'High': float(values['2. high']),
                        'Low': float(values['3. low']),
                        'Close': float(values['4. close']),
                        'Volume': int(values['5. volume'])
                    })
                except ValueError:
                    continue  # Skip invalid data points
            
            if len(df_data) == 0:
                print("No valid data points found")
                return None
            
            df = pd.DataFrame(df_data)
            df.set_index('Date', inplace=True)
            df.sort_index(inplace=True)
            
            # Get recent 2 years for optimization
            cutoff_date = datetime.now() - timedelta(days=730)
            df = df[df.index >= cutoff_date]
            
            print(f"Successfully retrieved {len(df)} days of real market data")
            print(f"Date range: {df.index.min().date()} to {df.index.max().date()}")
            
            return df
            
        except Exception as e:
            print(f"Data fetching failed: {e}")
            return None
    
    def create_financial_features(self, data):
        """Create features optimized for financial prediction"""
        df = data.copy()
        
        # Basic return features
        df['returns'] = df['Close'].pct_change()
        df['log_returns'] = np.log(df['Close']).diff()
        
        # Multi-timeframe momentum (proven predictive)
        for period in [3, 5, 10, 20, 50]:
            df[f'momentum_{period}d'] = df['Close'].pct_change(period)
            df[f'volatility_{period}d'] = df['returns'].rolling(period).std() * np.sqrt(252)
            df[f'price_position_{period}d'] = df['Close'] / df['Close'].rolling(period).mean() - 1
        
        # Technical indicators
        for period in [7, 14, 21]:
            # RSI
            delta = df['Close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
            rs = gain / loss
            df[f'rsi_{period}'] = 100 - (100 / (1 + rs))
        
        # Bollinger Bands
        for period in [20, 50]:
            sma = df['Close'].rolling(period).mean()
            std = df['Close'].rolling(period).std()
            df[f'bb_position_{period}'] = (df['Close'] - sma) / std
        
        # Volume features
        df['volume_sma_20'] = df['Volume'].rolling(20).mean()
        df['volume_ratio'] = df['Volume'] / df['volume_sma_20']
        df['price_volume_trend'] = df['returns'] * np.log(df['volume_ratio'])
        
        # Market microstructure
        df['high_low_spread'] = (df['High'] - df['Low']) / df['Close']
        df['close_position'] = (df['Close'] - df['Low']) / (df['High'] - df['Low'])
        
        # Volatility regime detection
        short_vol = df['returns'].rolling(10).std()
        long_vol = df['returns'].rolling(50).std()
        df['vol_regime'] = (short_vol > long_vol).astype(int)
        
        # Lag features (critical for time series)
        for lag in range(1, 6):
            df[f'return_lag_{lag}'] = df['returns'].shift(lag)
            df[f'volume_ratio_lag_{lag}'] = df['volume_ratio'].shift(lag)
            df[f'rsi_lag_{lag}'] = df['rsi_14'].shift(lag)
        
        return df
    
    def train_with_real_data(self, symbol='AAPL'):
        """Train models with real market data"""
        
        print(f"Training ML models with real data for {symbol}")
        print("=" * 50)
        
        # Get real market data
        data = self.get_real_market_data(symbol)
        
        if data is None:
            print("Cannot proceed without real market data")
            return None
        
        # Create features
        df = self.create_financial_features(data)
        
        # Create prediction target
        df['future_return_5d'] = df['Close'].pct_change(5).shift(-5)
        
        # Clean data
        df = df.dropna()
        
        if len(df) < 200:
            print(f"Warning: Only {len(df)} samples - may not be sufficient for robust training")
        
        # Prepare features and targets
        feature_cols = [c for c in df.columns 
                       if not c.startswith('future_') 
                       and c not in ['Open', 'High', 'Low', 'Close', 'Volume']]
        
        X = df[feature_cols].fillna(0)  # Handle any remaining NaN values
        y = df['future_return_5d']
        
        print(f"Training dataset: {len(X)} samples, {len(feature_cols)} features")
        
        # Feature selection
        selector = SelectKBest(score_func=f_regression, k=min(30, len(feature_cols)))
        X_selected = selector.fit_transform(X, y)
        selected_features = [feature_cols[i] for i in selector.get_support(indices=True)]
        
        print(f"Selected {len(selected_features)} most predictive features")
        
        # Time series split for validation
        train_size = int(0.8 * len(X_selected))
        X_train, X_test = X_selected[:train_size], X_selected[train_size:]
        y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]
        
        # Scale features
        scaler = RobustScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train optimized models
        models = {
            'random_forest': RandomForestRegressor(
                n_estimators=300, max_depth=15, min_samples_split=10,
                max_features='sqrt', random_state=42, n_jobs=-1
            ),
            'gradient_boost': GradientBoostingRegressor(
                n_estimators=200, learning_rate=0.1, max_depth=6,
                min_samples_split=15, random_state=42
            ),
            'extra_trees': ExtraTreesRegressor(
                n_estimators=250, max_depth=12, min_samples_split=8,
                random_state=42, n_jobs=-1
            )
        }
        
        results = {}
        predictions = {}
        
        for name, model in models.items():
            print(f"\nTraining {name} on real {symbol} data...")
            
            model.fit(X_train_scaled, y_train)
            pred = model.predict(X_test_scaled)
            
            # Comprehensive evaluation
            r2 = r2_score(y_test, pred)
            mae = mean_absolute_error(y_test, pred)
            direction_accuracy = np.mean((y_test > 0) == (pred > 0))
            
            # Information coefficient
            ic = np.corrcoef(y_test, pred)[0, 1] if not np.isnan(np.corrcoef(y_test, pred)[0, 1]) else 0
            
            # Sharpe ratio simulation
            positions = np.where(pred > 0, 1, -1)
            strategy_returns = positions * y_test.values
            sharpe = np.mean(strategy_returns) / np.std(strategy_returns) * np.sqrt(252) if np.std(strategy_returns) > 0 else 0
            
            results[name] = {
                'r2': r2,
                'mae': mae,
                'direction_accuracy': direction_accuracy,
                'information_coefficient': ic,
                'simulated_sharpe': sharpe
            }
            
            predictions[name] = pred
            
            print(f"Results for {name}:")
            print(f"  R² Score: {r2:.4f}")
            print(f"  Direction Accuracy: {direction_accuracy:.1%}")
            print(f"  Information Coefficient: {ic:.3f}")
            print(f"  Simulated Sharpe Ratio: {sharpe:.2f}")
        
        # Create ensemble
        best_models = {name: results[name] for name, res in results.items() 
                      if res['direction_accuracy'] > 0.5}  # Only use models better than random
        
        if best_models:
            weights = {}
            total_score = sum([res['direction_accuracy'] for res in best_models.values()])
            for name, res in best_models.items():
                weights[name] = res['direction_accuracy'] / total_score
            
            ensemble_pred = np.zeros(len(y_test))
            for name, weight in weights.items():
                ensemble_pred += weight * predictions[name]
            
            ensemble_r2 = r2_score(y_test, ensemble_pred)
            ensemble_direction = np.mean((y_test > 0) == (ensemble_pred > 0))
            ensemble_ic = np.corrcoef(y_test, ensemble_pred)[0, 1]
            
            # Calculate improvement over baseline
            baseline_r2 = 0.38  # Your current performance
            improvement = (ensemble_r2 - baseline_r2) / baseline_r2 if baseline_r2 > 0 else 0
            
            print(f"\n" + "="*50)
            print(f"ENSEMBLE RESULTS WITH REAL {symbol} DATA")
            print("="*50)
            print(f"Ensemble R² Score: {ensemble_r2:.4f}")
            print(f"Ensemble Direction Accuracy: {ensemble_direction:.1%}")
            print(f"Information Coefficient: {ensemble_ic:.3f}")
            print(f"Baseline R² (your current): {baseline_r2:.3f}")
            print(f"Improvement: {improvement:.1%}")
            
            if ensemble_r2 > baseline_r2:
                print(f"SUCCESS: Model improved by {improvement:.1%}")
            else:
                print(f"No improvement achieved")
            
            # Save optimized model
            import joblib
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            model_file = f"real_data_optimized_{symbol}_{timestamp}.joblib"
            
            joblib.dump({
                'ensemble_models': {name: models[name] for name in best_models.keys()},
                'weights': weights,
                'scaler': scaler,
                'selected_features': selected_features,
                'feature_selector': selector,
                'performance': {
                    'r2': ensemble_r2,
                    'direction_accuracy': ensemble_direction,
                    'information_coefficient': ensemble_ic,
                    'improvement_vs_baseline': improvement
                },
                'training_data_info': {
                    'symbol': symbol,
                    'data_source': 'alpha_vantage',
                    'samples': len(X),
                    'features': len(selected_features),
                    'date_range': f"{df.index.min().date()} to {df.index.max().date()}"
                }
            }, model_file)
            
            print(f"\nOptimized models saved to: {model_file}")
            
            return {
                'ensemble_r2': ensemble_r2,
                'direction_accuracy': ensemble_direction,
                'improvement': improvement,
                'model_file': model_file
            }
        
        else:
            print("No models performed better than random - optimization unsuccessful")
            return None
    
    def test_multiple_symbols(self, symbols=['AAPL', 'MSFT', 'GOOGL', 'TSLA']):
        """Test optimization across multiple symbols"""
        
        print("Testing optimization across multiple symbols")
        print("=" * 50)
        
        results = {}
        
        for i, symbol in enumerate(symbols):
            print(f"\nOptimizing {symbol} ({i+1}/{len(symbols)})...")
            
            try:
                result = self.train_with_real_data(symbol)
                if result:
                    results[symbol] = result
                else:
                    results[symbol] = {'error': 'Optimization failed'}
                    
                # Rate limiting - Alpha Vantage allows 5 calls per minute
                if i < len(symbols) - 1:  # Don't wait after last symbol
                    print("Waiting 15 seconds for API rate limit...")
                    time.sleep(15)
                    
            except Exception as e:
                print(f"Error optimizing {symbol}: {e}")
                results[symbol] = {'error': str(e)}
        
        # Summary across all symbols
        successful_optimizations = {k: v for k, v in results.items() if 'ensemble_r2' in v}
        
        if successful_optimizations:
            print(f"\n" + "="*50)
            print(f"MULTI-SYMBOL OPTIMIZATION SUMMARY")
            print("="*50)
            
            for symbol, result in successful_optimizations.items():
                print(f"{symbol}:")
                print(f"  R² Score: {result['ensemble_r2']:.4f}")
                print(f"  Direction Accuracy: {result['direction_accuracy']:.1%}")
                print(f"  Improvement: {result['improvement']:.1%}")
            
            # Average performance
            avg_r2 = np.mean([r['ensemble_r2'] for r in successful_optimizations.values()])
            avg_direction = np.mean([r['direction_accuracy'] for r in successful_optimizations.values()])
            
            print(f"\nAverage Performance:")
            print(f"  Average R²: {avg_r2:.4f}")
            print(f"  Average Direction Accuracy: {avg_direction:.1%}")
            
        else:
            print("No successful optimizations")
        
        return results

# Quick API key test
def test_api_key(api_key):
    """Test if Alpha Vantage API key works"""
    
    print("Testing Alpha Vantage API key...")
    
    url = f'https://www.alphavantage.co/query?function=TIME_SERIES_DAILY&symbol=AAPL&outputsize=compact&apikey={api_key}'
    
    try:
        response = requests.get(url, timeout=10)
        data = response.json()
        
        if 'Error Message' in data:
            print(f"API Error: {data['Error Message']}")
            return False
        
        if 'Note' in data:
            print(f"API Rate Limited: {data['Note']}")
            return False
        
        if 'Time Series (Daily)' in data:
            ts_data = data['Time Series (Daily)']
            print(f"API key working! Retrieved {len(ts_data)} data points")
            return True
        else:
            print(f"Unexpected response: {list(data.keys())}")
            return False
            
    except Exception as e:
        print(f"API test failed: {e}")
        return False

def integration_guide():
    """Guide for integrating optimized models into your existing system"""
    
    guide = """
INTEGRATION GUIDE FOR OPTIMIZED MODELS:

Step 1: Update your MLPricePredictionEngine class
- Load optimized models: joblib.load('optimized_model_file.joblib')
- Replace self.models with optimized ensemble
- Update feature preparation to match selected features

Step 2: Modify prediction methods
- Use the same feature engineering pipeline
- Apply the saved scaler for preprocessing  
- Return predictions from optimized ensemble

Step 3: A/B test in production
- Run both old and new models
- Compare performance on live data
- Gradually transition to optimized models

Example integration code:

class MLPricePredictionEngine:
    def __init__(self):
        try:
            # Load optimized models
            self.optimized_models = joblib.load('real_data_optimized_AAPL_latest.joblib')
            self.use_optimized = True
        except:
            self.use_optimized = False
            # Fall back to original models
    
    def get_ml_enhanced_market_analysis(self, symbol, price_data):
        if self.use_optimized:
            return self.get_optimized_analysis(symbol, price_data)
        else:
            return self.original_analysis_method(symbol, price_data)
"""
    
    return guide

if __name__ == "__main__":
    API_KEY = "gEQVUuSYhVw8wyLXZ73L1pQ4LtcXi8mM"
    
    # Test API key first
    if test_api_key(API_KEY):
        print("\nAPI key validated. Starting real data optimization...")
        
        # Initialize optimizer with real data
        optimizer = RealDataMLOptimizer(API_KEY)
        
        # Test single symbol optimization
        print("\nOptimizing AAPL with real market data...")
        results = optimizer.train_with_real_data('AAPL')
        
        if results and results['ensemble_r2'] > 0.40:
            print(f"\nOptimization successful! Improvement achieved.")
            
            # Test additional symbols
            print("\nTesting optimization on additional symbols...")
            multi_results = optimizer.test_multiple_symbols(['MSFT', 'GOOGL'])
            
        else:
            print(f"\nOptimization did not achieve target improvement.")
            print(f"This is normal - financial markets are highly efficient.")
        
        print(f"\nIntegration guide:")
        print(integration_guide())
        
    else:
        print("API key test failed. Cannot proceed with real data optimization.")
        print("Check your Alpha Vantage API key or try a different data source.")