#!/usr/bin/env python3
"""
Debug script to test enhanced ML integration
Run this to diagnose issues with the enhanced predictor
"""

import sys
import os

print("🔍 Testing Enhanced ML Integration")
print("=" * 50)

# Test 1: Check file exists
print("\n1. Checking file structure...")
required_files = [
    "models/price_prediction.py",
    "main.py"
]

for file in required_files:
    if os.path.exists(file):
        print(f"✅ {file} exists")
    else:
        print(f"❌ {file} missing")

# Test 2: Test imports
print("\n2. Testing imports...")

# Test Ollama connection
try:
    import requests
    response = requests.get("http://localhost:11434/api/version", timeout=2)
    if response.status_code == 200:
        print("✅ Ollama server responding")
    else:
        print(f"❌ Ollama server error: {response.status_code}")
except Exception as e:
    print(f"❌ Ollama not running: {e}")
    print("   Start with: ollama serve")

# Test enhanced predictor import
try:
    from models.price_prediction import AdvancedPricePredictor
    print("✅ AdvancedPricePredictor import successful")
    
    # Test initialization
    try:
        predictor = AdvancedPricePredictor()
        print("✅ AdvancedPricePredictor initialized")
        
        # Test Ollama connection
        ollama_status = predictor.check_ollama_connection()
        print(f"🤖 Ollama connected: {ollama_status}")
        
    except Exception as e:
        print(f"❌ AdvancedPricePredictor initialization failed: {e}")
        
except Exception as e:
    print(f"❌ AdvancedPricePredictor import failed: {e}")
    print("   Check if models/price_prediction.py exists and is valid")

# Test original ML models
print("\n3. Testing original ML models...")
try:
    from ml_models.price_prediction import MLPricePredictionEngine
    print("✅ MLPricePredictionEngine import successful")
except Exception as e:
    print(f"❌ MLPricePredictionEngine import failed: {e}")

try:
    from strategy_engine.strategy_generator import StrategyEngineWithAI
    print("✅ StrategyEngineWithAI import successful")
except Exception as e:
    print(f"❌ StrategyEngineWithAI import failed: {e}")

# Test 3: Dependencies
print("\n4. Testing dependencies...")
required_packages = [
    "fastapi", "pandas", "numpy", "scikit-learn", 
    "yfinance", "requests", "sqlalchemy", "pydantic"
]

for package in required_packages:
    try:
        __import__(package)
        print(f"✅ {package}")
    except ImportError:
        print(f"❌ {package} missing - install with: pip install {package}")

print("\n" + "=" * 50)
print("🎯 Quick Fix Recommendations:")

if not os.path.exists("models/price_prediction.py"):
    print("1. Create models/price_prediction.py with the enhanced predictor code")

try:
    requests.get("http://localhost:11434/api/version", timeout=1)
except:
    print("2. Start Ollama server: ollama serve")

print("3. Restart your FastAPI server after fixing issues")
print("4. Test with: GET http://localhost:8000/health")

print("\n✅ Run this script after making changes to verify fixes")