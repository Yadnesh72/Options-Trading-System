# train_real_models.py
from ml_models.price_prediction import MLPricePredictionEngine

# Initialize with your API key  
engine = MLPricePredictionEngine()

# Train on real data for key symbols
symbols = ['AAPL', 'MSFT', 'GOOGL', 'TSLA']

for symbol in symbols:
    print(f"Training {symbol}...")
    success = engine.train_on_real_data(symbol)
    
    if success:
        # Test the model
        result = engine.get_ml_enhanced_market_analysis(symbol)
        print(f"{symbol} result: {result}")
    
    # Wait for API rate limit
    import time
    time.sleep(12)