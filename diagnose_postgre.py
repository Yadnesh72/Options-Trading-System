# diagnose_postgres.py - Figure out your PostgreSQL setup
import subprocess
import os
import psycopg2

def check_postgres_installation():
    """Check how PostgreSQL was installed"""
    print("🔍 Checking PostgreSQL installation...")
    
    # Check Homebrew installation
    try:
        result = subprocess.run(['brew', 'list', 'postgresql'], 
                              capture_output=True, text=True)
        if result.returncode == 0:
            print("✅ PostgreSQL installed via Homebrew")
            
            # Get version
            try:
                version_result = subprocess.run(['postgres', '--version'], 
                                              capture_output=True, text=True)
                print(f"   Version: {version_result.stdout.strip()}")
            except:
                pass
            
            return "homebrew"
    except:
        pass
    
    # Check if installed via PostgreSQL.app
    postgres_app_path = "/Applications/Postgres.app"
    if os.path.exists(postgres_app_path):
        print("✅ PostgreSQL installed via Postgres.app")
        return "postgres_app"
    
    # Check system installation
    try:
        result = subprocess.run(['which', 'postgres'], capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✅ PostgreSQL found at: {result.stdout.strip()}")
            return "system"
    except:
        pass
    
    print("❌ Could not determine PostgreSQL installation method")
    return "unknown"

def try_common_credentials():
    """Try common PostgreSQL credential combinations"""
    print("\n🔑 Trying common credential combinations...")
    
    # Common credential combinations for different installations
    credentials = [
        # Homebrew default
        {"user": os.getenv("USER"), "password": "", "database": "postgres"},
        {"user": os.getenv("USER"), "password": "", "database": os.getenv("USER")},
        
        # Postgres.app default
        {"user": os.getenv("USER"), "password": "", "database": "postgres"},
        
        # Common defaults
        {"user": "postgres", "password": "", "database": "postgres"},
        {"user": "postgres", "password": "postgres", "database": "postgres"},
        
        # Empty password attempts
        {"user": os.getenv("USER"), "password": None, "database": "postgres"},
        {"user": "postgres", "password": None, "database": "postgres"},
    ]
    
    for i, creds in enumerate(credentials):
        try:
            print(f"   Trying #{i+1}: user={creds['user']}, database={creds['database']}")
            
            # Handle None password
            if creds['password'] is None:
                conn = psycopg2.connect(
                    host="localhost",
                    port=5432,
                    database=creds['database'],
                    user=creds['user']
                )
            else:
                conn = psycopg2.connect(
                    host="localhost",
                    port=5432,
                    database=creds['database'],
                    user=creds['user'],
                    password=creds['password']
                )
            
            cursor = conn.cursor()
            cursor.execute("SELECT current_user, current_database();")
            result = cursor.fetchone()
            
            print(f"✅ SUCCESS! Connected as {result[0]} to database {result[1]}")
            print(f"   Connection details:")
            print(f"   Host: localhost")
            print(f"   Port: 5432")
            print(f"   User: {creds['user']}")
            print(f"   Password: {'(empty)' if not creds['password'] else creds['password']}")
            print(f"   Database: {creds['database']}")
            
            cursor.close()
            conn.close()
            
            return creds
            
        except Exception as e:
            print(f"   Failed: {str(e)}")
            continue
    
    print("❌ Could not find working credentials")
    return None

def show_postgres_processes():
    """Show running PostgreSQL processes"""
    print("\n🔍 Checking running PostgreSQL processes...")
    
    try:
        result = subprocess.run(['ps', 'aux'], capture_output=True, text=True)
        postgres_lines = [line for line in result.stdout.split('\n') if 'postgres' in line.lower()]
        
        if postgres_lines:
            print("📊 PostgreSQL processes:")
            for line in postgres_lines:
                print(f"   {line}")
        else:
            print("❌ No PostgreSQL processes found")
            
    except Exception as e:
        print(f"❌ Could not check processes: {e}")

def check_postgres_config():
    """Look for PostgreSQL configuration files"""
    print("\n📁 Looking for PostgreSQL config files...")
    
    common_locations = [
        "/usr/local/var/postgresql",
        "/opt/homebrew/var/postgresql", 
        f"/Users/{os.getenv('USER')}/Library/Application Support/Postgres",
        "/usr/local/var/postgres",
        "/opt/homebrew/var/postgres"
    ]
    
    for location in common_locations:
        if os.path.exists(location):
            print(f"✅ Found PostgreSQL directory: {location}")
            
            # Look for config files
            config_files = ['postgresql.conf', 'pg_hba.conf']
            for config_file in config_files:
                config_path = os.path.join(location, config_file)
                if os.path.exists(config_path):
                    print(f"   Found config: {config_path}")

def main():
    print("🔍 POSTGRESQL DIAGNOSIS TOOL")
    print("=" * 50)
    
    # Check installation type
    install_type = check_postgres_installation()
    
    # Show running processes
    show_postgres_processes()
    
    # Check config locations
    check_postgres_config()
    
    # Try to connect
    working_creds = try_common_credentials()
    
    print("\n" + "=" * 50)
    print("📊 DIAGNOSIS SUMMARY")
    print("=" * 50)
    
    if working_creds:
        print("🎉 GREAT NEWS! Found working PostgreSQL credentials")
        print("\n🔧 Next steps:")
        print("1. Use these credentials to create your trading database")
        print("2. Update your database/database.py with these credentials")
        print("3. Run: python setup_with_found_credentials.py")
    else:
        print("❌ Could not find working credentials")
        print("\n🔧 Recommended solutions:")
        print("1. Use Docker instead (different port)")
        print("2. Reset PostgreSQL password")
        print("3. Reinstall PostgreSQL with known credentials")
    
    return working_creds

if __name__ == "__main__":
    main()