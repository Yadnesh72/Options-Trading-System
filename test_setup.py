import sys

def test_setup():
    print("🧪 Testing Options Trading System Setup...")
    print(f"Python version: {sys.version}")
    
    # Test imports
    try:
        import pandas as pd
        print(f"✅ Pandas: {pd.__version__}")
    except ImportError:
        print("❌ Pandas not installed")
    
    try:
        import numpy as np
        print(f"✅ NumPy: {np.__version__}")
    except ImportError:
        print("❌ NumPy not installed")
    
    try:
        import yfinance as yf
        print("✅ Yahoo Finance: Available")
    except ImportError:
        print("❌ Yahoo Finance not installed")
    
    try:
        import redis
        r = redis.Redis(host='127.0.0.1', port=6379, db=0)
        r.ping()
        print("✅ Redis: Connected")
    except Exception as e:
        print(f"❌ Redis: {e}")
    
    try:
        import psycopg2
        conn = psycopg2.connect(
            host="localhost",
            database="options_trading",
            user="postgres",
            password="Sastyson7272@"  # Replace with your actual password
        )
        print("✅ PostgreSQL: Connected")
        conn.close()
    except Exception as e:
        print(f"❌ PostgreSQL: {e}")
    
    print("\n🎉 Setup test complete!")

if __name__ == "__main__":
    test_setup()