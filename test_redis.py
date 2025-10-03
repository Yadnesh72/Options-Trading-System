import redis
import time

print("🔴 Testing Redis connection...")

try:
    # Create Redis connection with explicit settings
    r = redis.Redis(
        host='127.0.0.1',  # Use 127.0.0.1 instead of localhost
        port=6379,
        db=0,
        socket_timeout=5,
        socket_connect_timeout=5,
        retry_on_timeout=True
    )
    
    print("Redis client created")
    
    # Test connection
    response = r.ping()
    print(f"Ping response: {response}")
    
    if response:
        print("✅ Redis: Connected successfully!")
        
        # Test basic operations
        r.set('test_key', 'hello')
        value = r.get('test_key')
        print(f"Test value: {value.decode()}")
        r.delete('test_key')
        
    else:
        print("❌ Redis: Ping failed")
        
except redis.ConnectionError as e:
    print(f"❌ Redis connection error: {e}")
except Exception as e:
    print(f"❌ Redis error: {e}")