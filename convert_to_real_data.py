# convert_to_real_data.py - Systematic conversion from synthetic to real data
import time
from datetime import datetime

def test_data_sources():
    """Test if real data sources are working"""
    print("Testing data sources...")
    
    # Test MarketDataClient
    try:
        from data_ingestion.market_data_client import MarketDataClient
        
        # Test with mock data first
        client = MarketDataClient(use_mock_data=True)
        mock_data = client.get_historical_data('AAPL', period='1y')
        print(f"Mock data test: {len(mock_data)} days")
        
        # Test with real data
        client_real = MarketDataClient(use_mock_data=False)
        real_data = client_real.get_real_historical_data('AAPL', years=1)
        
        if real_data is not None and len(real_data) > 100:
            print(f"Real data test: {len(real_data)} days - SUCCESS")
            return True
        else:
            print("Real data test: FAILED")
            return False
            
    except Exception as e:
        print(f"Data source test failed: {e}")
        return False

def backup_current_models():
    """Backup current synthetic models before replacement"""
    import os
    import shutil
    
    print("Backing up current models...")
    
    backup_dir = f"backup_synthetic_models_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(backup_dir, exist_ok=True)
    
    files_to_backup = [
        'ml_models/price_prediction.py',
        'strategy_engine/strategy_generator.py'
    ]
    
    for file_path in files_to_backup:
        if os.path.exists(file_path):
            shutil.copy2(file_path, backup_dir)
            print(f"Backed up: {file_path}")
    
    print(f"Backup created in: {backup_dir}")
    return backup_dir

def train_real_data_models():
    """Train models on real market data"""
    print("Training models on real market data...")
    
    try:
        from ml_models.price_prediction import MLPricePredictionEngine
        
        # Initialize with real data capability
        engine = MLPricePredictionEngine()
        
        # Start with core symbols
        core_symbols = ['AAPL', 'SPY', 'QQQ']
        
        results = {}
        
        for i, symbol in enumerate(core_symbols):
            print(f"\nTraining {symbol} ({i+1}/{len(core_symbols)})...")
            
            try:
                success = engine.train_on_real_data(symbol, target_days=5)
                
                if success:
                    # Test the trained model
                    test_result = engine.get_ml_enhanced_market_analysis(symbol)
                    results[symbol] = {
                        'training': 'success',
                        'test_result': test_result
                    }
                    print(f"Training successful for {symbol}")
                else:
                    results[symbol] = {'training': 'failed'}
                    print(f"Training failed for {symbol}")
                
                # Rate limiting for Alpha Vantage (5 calls per minute)
                if i < len(core_symbols) - 1:
                    print("Waiting for API rate limit...")
                    time.sleep(15)
                    
            except Exception as e:
                print(f"Error training {symbol}: {e}")
                results[symbol] = {'training': 'error', 'error': str(e)}
        
        return results
        
    except Exception as e:
        print(f"Model training setup failed: {e}")
        return None

def validate_conversion():
    """Validate that the conversion was successful"""
    print("\nValidating conversion to real data...")
    
    try:
        # Test API endpoints
        import requests
        
        # Test health endpoint
        response = requests.get('http://localhost:8000/health', timeout=10)
        if response.status_code == 200:
            health_data = response.json()
            print(f"API Health: {health_data['status']}")
            print(f"ML Models: {health_data['ml_models']}")
        
        # Test ML test endpoint
        response = requests.get('http://localhost:8000/api/v1/ml/test', timeout=30)
        if response.status_code == 200:
            test_data = response.json()
            
            price_pred_status = test_data['test_results']['price_prediction']['status']
            print(f"Price Prediction: {price_pred_status}")
            
            if price_pred_status == 'working':
                print("Real data models are working in API")
                return True
        
    except Exception as e:
        print(f"Validation failed: {e}")
    
    return False

def main():
    """Main conversion workflow"""
    print("CONVERTING OPTIONS TRADING SYSTEM TO REAL DATA")
    print("=" * 60)
    
    # Step 1: Test data sources
    print("\nStep 1: Testing data sources...")
    if not test_data_sources():
        print("Data source test failed. Cannot proceed with conversion.")
        return False
    
    # Step 2: Backup current models
    print("\nStep 2: Backing up current models...")
    backup_dir = backup_current_models()
    
    # Step 3: Train on real data
    print("\nStep 3: Training on real market data...")
    training_results = train_real_data_models()
    
    if training_results:
        successful_trainings = sum(1 for result in training_results.values() 
                                 if result.get('training') == 'success')
        print(f"\nTraining Summary:")
        print(f"Successful: {successful_trainings}/{len(training_results)} symbols")
        
        for symbol, result in training_results.items():
            status = result.get('training', 'unknown')
            print(f"  {symbol}: {status}")
    
    # Step 4: Test API integration
    print("\nStep 4: Testing API integration...")
    print("Start your API server in another terminal: python3 main.py")
    
    user_input = input("Is your API server running? (y/n): ").lower()
    if user_input == 'y':
        if validate_conversion():
            print("\n✅ CONVERSION SUCCESSFUL!")
            print("Your system is now using real market data.")
        else:
            print("\n❌ CONVERSION VALIDATION FAILED")
            print(f"Your backup is available in: {backup_dir}")
    else:
        print("Start your API server and run validation manually.")
    
    # Step 5: Performance comparison
    print(f"\nStep 5: Expected performance changes...")
    print("Before (synthetic data): ~38% R² with artificial patterns")
    print("After (real data): 5-15% R² with actual market patterns")
    print("Direction accuracy: Target 52-56% (enables profitable trading)")
    print("\nLower numbers are expected and more realistic for financial prediction.")
    
    return True

if __name__ == "__main__":
    main()