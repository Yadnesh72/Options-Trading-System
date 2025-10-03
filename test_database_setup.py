# simple_database_test.py
import psycopg2
import subprocess

def test_docker_containers():
    """Check if Docker containers are running"""
    print("🐳 Testing Docker containers...")
    
    try:
        result = subprocess.run(['docker', 'ps'], capture_output=True, text=True)
        if 'postgres' in result.stdout and 'redis' in result.stdout:
            print("✅ PostgreSQL and Redis containers are running")
            return True
        else:
            print("❌ Containers not running")
            return False
    except Exception as e:
        print(f"❌ Docker check failed: {e}")
        return False

def test_connection():
    """Test direct PostgreSQL connection"""
    print("\n🔗 Testing PostgreSQL connection...")
    
    try:
        conn = psycopg2.connect(
            host="localhost",
            port=5433,
            database="options_trading_db",
            user="options_trader",
            password="password123"
        )
        
        cursor = conn.cursor()
        cursor.execute("SELECT version();")
        version = cursor.fetchone()[0]
        
        print("✅ Connection successful!")
        print(f"   Database: options_trading_db")
        print(f"   User: options_trader")
        print(f"   Version: {version.split(',')[0]}")
        
        cursor.close()
        conn.close()
        return True
        
    except Exception as e:
        print(f"❌ Connection failed: {e}")
        return False

def main():
    print("🧪 SIMPLE DATABASE TEST")
    print("=" * 40)
    
    # Test Docker
    docker_ok = test_docker_containers()
    
    # Test connection
    connection_ok = test_connection()
    
    # Summary
    print("\n" + "=" * 40)
    print("📊 TEST SUMMARY")
    print("=" * 40)
    
    if docker_ok and connection_ok:
        print("✅ ALL BASIC TESTS PASSED!")
        print("\n🎯 Next steps:")
        print("   1. Run: python database/database.py")
        print("   2. Run: python main.py")
        print("   3. Visit: http://localhost:8000/docs")
        return True
    else:
        print("❌ Some tests failed")
        return False

if __name__ == "__main__":
    main()