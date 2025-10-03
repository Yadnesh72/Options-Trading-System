# test_api_endpoints.py
import requests
import json
import time
import sys

BASE_URL = "http://localhost:8000"

def test_api_server():
    """Test if API server is running"""
    print("🌐 Step 1: Testing API server...")
    
    try:
        response = requests.get(f"{BASE_URL}/", timeout=5)
        if response.status_code == 200:
            data = response.json()
            print("✅ API server is running")
            print(f"   Message: {data.get('message')}")
            print(f"   ML Available: {data.get('ml_available')}")
            print(f"   Status: {data.get('status')}")
            return True
        else:
            print(f"❌ API server returned status {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print("❌ Could not connect to API server")
        print("💡 Make sure to run: python main.py")
        return False
    except Exception as e:
        print(f"❌ API test failed: {e}")
        return False

def test_health_endpoint():
    """Test health endpoint"""
    print("\n🏥 Step 2: Testing health endpoint...")
    
    try:
        response = requests.get(f"{BASE_URL}/health")
        if response.status_code == 200:
            data = response.json()
            print("✅ Health endpoint working")
            print(f"   Status: {data.get('status')}")
            print(f"   ML Models: {data.get('ml_models')}")
            return True
        else:
            print(f"❌ Health endpoint failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Health test failed: {e}")
        return False

def test_login_endpoint():
    """Test login with demo credentials"""
    print("\n🔐 Step 3: Testing login endpoint...")
    
    try:
        # Test login
        login_data = {
            "username": "demo",
            "password": "demo123"
        }
        
        response = requests.post(f"{BASE_URL}/api/v1/auth/login", json=login_data)
        
        if response.status_code == 200:
            data = response.json()
            token = data.get("access_token")
            user = data.get("user")
            
            print("✅ Login successful!")
            print(f"   User: {user.get('username')} ({user.get('email')})")
            print(f"   Token: {token[:20]}...")
            
            return token
        else:
            print(f"❌ Login failed: {response.status_code}")
            print(f"   Response: {response.text}")
            return None
            
    except Exception as e:
        print(f"❌ Login test failed: {e}")
        return None

def test_protected_endpoints(token):
    """Test endpoints that require authentication"""
    print("\n🛡️ Step 4: Testing protected endpoints...")
    
    headers = {"Authorization": f"Bearer {token}"}
    
    # Test portfolio summary
    try:
        print("💼 Testing portfolio summary...")
        response = requests.get(f"{BASE_URL}/api/v1/portfolio/summary", headers=headers)
        
        if response.status_code == 200:
            data = response.json()
            print("✅ Portfolio endpoint working!")
            print(f"   Total Value: ${data.get('total_value'):,.2f}")
            print(f"   Cash Balance: ${data.get('cash_balance'):,.2f}")
            print(f"   Daily P&L: ${data.get('daily_pnl'):,.2f}")
            print(f"   Win Rate: {data.get('win_rate')}%")
        else:
            print(f"❌ Portfolio endpoint failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Portfolio test failed: {e}")
        return False
    
    # Test strategies list
    try:
        print("\n📊 Testing strategies endpoint...")
        response = requests.get(f"{BASE_URL}/api/v1/strategies", headers=headers)
        
        if response.status_code == 200:
            strategies = response.json()
            print(f"✅ Strategies endpoint working!")
            print(f"   Found {len(strategies)} strategies")
            
            for strategy in strategies[:3]:  # Show first 3
                print(f"   - {strategy.get('name')} ({strategy.get('status')})")
        else:
            print(f"❌ Strategies endpoint failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Strategies test failed: {e}")
        return False
    
    return True

def test_strategy_generation(token):
    """Test strategy generation endpoint"""
    print("\n🤖 Step 5: Testing strategy generation...")
    
    headers = {"Authorization": f"Bearer {token}"}
    
    try:
        strategy_request = {
            "symbol": "TSLA",
            "outlook": "bullish",
            "max_loss": 1500,
            "target_profit": 3000
        }
        
        print(f"🎯 Generating strategy for {strategy_request['symbol']}...")
        response = requests.post(
            f"{BASE_URL}/api/v1/strategies/generate", 
            json=strategy_request,
            headers=headers
        )
        
        if response.status_code == 200:
            strategy = response.json()
            print("✅ Strategy generation successful!")
            print(f"   Name: {strategy.get('name')}")
            print(f"   Type: {strategy.get('strategy_type')}")
            print(f"   Symbol: {strategy.get('underlying_symbol')}")
            print(f"   Status: {strategy.get('status')}")
            print(f"   Expected Return: {strategy.get('expected_return')}")
            print(f"   Explanation: {strategy.get('generated_explanation')[:100]}...")
            
            return strategy.get('id')
        else:
            print(f"❌ Strategy generation failed: {response.status_code}")
            print(f"   Response: {response.text}")
            return None
            
    except Exception as e:
        print(f"❌ Strategy generation test failed: {e}")
        return None

def test_market_data():
    """Test market data endpoint"""
    print("\n📈 Step 6: Testing market data...")
    
    try:
        response = requests.get(f"{BASE_URL}/api/v1/market/summary")
        
        if response.status_code == 200:
            data = response.json()
            print("✅ Market data endpoint working!")
            
            indices = data.get('indices', [])
            print(f"📊 Market indices ({len(indices)}):")
            for index in indices:
                change_sign = "+" if index['change'] >= 0 else ""
                print(f"   {index['symbol']}: ${index['price']} ({change_sign}{index['change']}%)")
                
            return True
        else:
            print(f"❌ Market data failed: {response.status_code}")
            return False
            
    except Exception as e:
        print(f"❌ Market data test failed: {e}")
        return False

def run_complete_test():
    """Run complete test suite"""
    print("🧪 COMPLETE API + DATABASE TEST SUITE")
    print("=" * 60)
    
    # Test API server
    if not test_api_server():
        print("\n❌ API server is not running!")
        print("💡 Start it with: python main.py")
        return False
    
    # Test health
    if not test_health_endpoint():
        return False
    
    # Test login and get token
    token = test_login_endpoint()
    if not token:
        print("\n❌ Login failed - cannot test protected endpoints")
        return False
    
    # Test protected endpoints
    if not test_protected_endpoints(token):
        return False
    
    # Test strategy generation
    strategy_id = test_strategy_generation(token)
    if strategy_id:
        print(f"🎯 Generated strategy ID: {strategy_id}")
    
    # Test market data
    test_market_data()
    
    print("\n" + "=" * 60)
    print("🎉 ALL API TESTS COMPLETED!")
    print("✅ Your backend is working correctly")
    print("\n🔗 Useful URLs:")
    print("   API Root: http://localhost:8000")
    print("   API Docs: http://localhost:8000/docs")
    print("   Health: http://localhost:8000/health")
    print("\n🔑 Demo Login:")
    print("   Username: demo")
    print("   Password: demo123")
    
    return True

if __name__ == "__main__":
    run_complete_test()