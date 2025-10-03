# setup_postgres.py - Create database and user using Python
import psycopg2
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT
import sys

def setup_database():
    """Create database and user for options trading system"""
    print("🔧 Setting up PostgreSQL database...")
    
    # First, connect to default postgres database to create our user and database
    try:
        print("🔗 Connecting to PostgreSQL...")
        
        # Try different common PostgreSQL setups on Mac
        connection_params = [
            # Default PostgreSQL setup
            {"host": "localhost", "port": 5432, "database": "postgres", "user": "postgres", "password": "S@styson7272"},
            # Homebrew PostgreSQL setup
            {"host": "localhost", "port": 5432, "database": "postgres", "user": "yadnesh", "password": "S@styson7272"},
            # Another common setup
            {"host": "localhost", "port": 5432, "database": "template1", "user": "yadnesh", "password": "S@styson7272"},
            # System user setup
            {"host": "localhost", "port": 5432, "database": "postgres", "user": "yadnesh"},
        ]
        
        conn = None
        for params in connection_params:
            try:
                print(f"   Trying connection with user: {params.get('user', 'default')}")
                conn = psycopg2.connect(**params)
                conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
                print(f"✅ Connected successfully with user: {params.get('user', 'default')}")
                break
            except Exception as e:
                print(f"   Failed: {e}")
                continue
        
        if conn is None:
            print("❌ Could not connect to PostgreSQL")
            print("💡 Try installing PostgreSQL client tools:")
            print("   brew install postgresql")
            return False
        
        cursor = conn.cursor()
        
        # Check if user already exists
        print("👤 Checking if user 'options_trader' exists...")
        cursor.execute("SELECT 1 FROM pg_roles WHERE rolname='options_trader'")
        user_exists = cursor.fetchone()
        
        if not user_exists:
            print("👤 Creating user 'options_trader'...")
            cursor.execute("CREATE USER options_trader WITH PASSWORD 'password123'")
            print("✅ User created successfully")
        else:
            print("✅ User 'options_trader' already exists")
        
        # Check if database already exists
        print("🗄️ Checking if database 'options_trading_db' exists...")
        cursor.execute("SELECT 1 FROM pg_database WHERE datname='options_trading_db'")
        db_exists = cursor.fetchone()
        
        if not db_exists:
            print("🗄️ Creating database 'options_trading_db'...")
            cursor.execute("CREATE DATABASE options_trading_db OWNER options_trader")
            print("✅ Database created successfully")
        else:
            print("✅ Database 'options_trading_db' already exists")
        
        # Grant privileges
        print("🔑 Granting privileges...")
        cursor.execute("GRANT ALL PRIVILEGES ON DATABASE options_trading_db TO options_trader")
        print("✅ Privileges granted")
        
        cursor.close()
        conn.close()
        
        print("\n🎉 PostgreSQL setup complete!")
        print("📋 Connection details:")
        print("   Host: localhost")
        print("   Port: 5432") 
        print("   Database: options_trading_db")
        print("   Username: options_trader")
        print("   Password: password123")
        
        return True
        
    except Exception as e:
        print(f"❌ Setup failed: {e}")
        return False

def test_connection():
    """Test connection to our new database"""
    print("\n🧪 Testing connection to options_trading_db...")
    
    try:
        conn = psycopg2.connect(
            host="localhost",
            port=5432,
            database="options_trading_db",
            user="options_trader",
            password="password123"
        )
        
        cursor = conn.cursor()
        cursor.execute("SELECT version();")
        version = cursor.fetchone()[0]
        
        cursor.execute("SELECT current_database(), current_user;")
        db_info = cursor.fetchone()
        
        print("✅ Connection test successful!")
        print(f"   Database: {db_info[0]}")
        print(f"   User: {db_info[1]}")
        print(f"   PostgreSQL: {version.split(',')[0]}")
        
        cursor.close()
        conn.close()
        
        return True
        
    except Exception as e:
        print(f"❌ Connection test failed: {e}")
        return False

def main():
    print("🚀 PostgreSQL Setup for Options Trading System")
    print("=" * 50)
    
    # Setup database and user
    if setup_database():
        # Test the connection
        if test_connection():
            print("\n✅ All setup complete!")
            print("🎯 Next steps:")
            print("   1. Run: python database/database.py")
            print("   2. Run: python test_database_setup.py")
            print("   3. Run: python main.py")
            return True
        else:
            print("\n⚠️ Setup completed but connection test failed")
            return False
    else:
        print("\n❌ Setup failed")
        return False

if __name__ == "__main__":
    main()