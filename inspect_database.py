# inspect_database.py
from sqlalchemy import create_engine, text, inspect
from database.database import SessionLocal
from database.models import User, Portfolio, Strategy, Position
import json
from datetime import datetime

def show_database_schema():
    """Show database schema and table structure"""
    print("🏗️ DATABASE SCHEMA")
    print("=" * 50)
    
    try:
        DATABASE_URL = "postgresql://options_trader:password123@localhost:5432/options_trading_db"
        engine = create_engine(DATABASE_URL)
        inspector = inspect(engine)
        
        # Get all tables
        tables = inspector.get_table_names()
        print(f"📋 Tables in database: {len(tables)}")
        
        for table_name in tables:
            print(f"\n📊 Table: {table_name}")
            columns = inspector.get_columns(table_name)
            
            for column in columns:
                col_type = str(column['type'])
                nullable = "NULL" if column['nullable'] else "NOT NULL"
                primary_key = "PRIMARY KEY" if column.get('primary_key') else ""
                print(f"   {column['name']:20} {col_type:20} {nullable:10} {primary_key}")
        
        return True
        
    except Exception as e:
        print(f"❌ Schema inspection failed: {e}")
        return False

def show_all_data():
    """Show all data in the database"""
    print("\n📊 DATABASE CONTENTS")
    print("=" * 50)
    
    try:
        db = SessionLocal()
        
        # Show users
        users = db.query(User).all()
        print(f"\n👥 USERS ({len(users)}):")
        if users:
            for user in users:
                print(f"   ID: {user.id}")
                print(f"   Username: {user.username}")
                print(f"   Email: {user.email}")
                print(f"   Risk Tolerance: {user.risk_tolerance}")
                print(f"   Created: {user.created_at}")
                print(f"   Active: {user.is_active}")
                print("   " + "-" * 40)
        else:
            print("   No users found")
        
        # Show portfolios
        portfolios = db.query(Portfolio).all()
        print(f"\n💼 PORTFOLIOS ({len(portfolios)}):")
        if portfolios:
            for portfolio in portfolios:
                print(f"   ID: {portfolio.id}")
                print(f"   Name: {portfolio.name}")
                print(f"   Owner ID: {portfolio.user_id}")
                print(f"   Total Value: ${portfolio.total_value:,.2f}")
                print(f"   Cash Balance: ${portfolio.cash_balance:,.2f}")
                print(f"   Daily P&L: ${portfolio.daily_pnl:,.2f}")
                print(f"   Created: {portfolio.created_at}")
                print("   " + "-" * 40)
        else:
            print("   No portfolios found")
        
        # Show strategies
        strategies = db.query(Strategy).all()
        print(f"\n📊 STRATEGIES ({len(strategies)}):")
        if strategies:
            for strategy in strategies:
                print(f"   ID: {strategy.id}")
                print(f"   Name: {strategy.name}")
                print(f"   Type: {strategy.strategy_type}")
                print(f"   Symbol: {strategy.underlying_symbol}")
                print(f"   Status: {strategy.status}")
                print(f"   Expected Return: {strategy.expected_return}")
                print(f"   Max Loss: ${strategy.max_loss}")
                print(f"   Target Profit: ${strategy.target_profit}")
                print(f"   Created: {strategy.created_at}")
                if strategy.generated_explanation:
                    print(f"   Explanation: {strategy.generated_explanation[:100]}...")
                print("   " + "-" * 40)
        else:
            print("   No strategies found")
        
        # Show positions
        positions = db.query(Position).all()
        print(f"\n📈 POSITIONS ({len(positions)}):")
        if positions:
            for position in positions:
                print(f"   ID: {position.id}")
                print(f"   Portfolio ID: {position.portfolio_id}")
                print(f"   Symbol: {position.symbol}")
                print(f"   Type: {position.position_type}")
                print(f"   Quantity: {position.quantity}")
                print(f"   Avg Cost: ${position.avg_cost}")
                print(f"   Current Price: ${position.current_price}")
                print(f"   Unrealized P&L: ${position.unrealized_pnl}")
                print("   " + "-" * 40)
        else:
            print("   No positions found")
        
        db.close()
        return True
        
    except Exception as e:
        print(f"❌ Data inspection failed: {e}")
        return False

def test_database_queries():
    """Test complex database queries"""
    print("\n🔍 ADVANCED DATABASE QUERIES")
    print("=" * 50)
    
    try:
        db = SessionLocal()
        
        # Test joins
        print("🔗 Testing user-portfolio relationships...")
        user_portfolios = db.query(User, Portfolio).join(Portfolio).all()
        for user, portfolio in user_portfolios:
            print(f"   {user.username} owns '{portfolio.name}' (${portfolio.total_value:,.2f})")
        
        # Test aggregations
        print("\n📊 Testing aggregations...")
        total_portfolio_value = db.query(Portfolio.total_value).all()
        total_value = sum([p[0] for p in total_portfolio_value])
        print(f"   Total value across all portfolios: ${total_value:,.2f}")
        
        # Test strategy statistics
        strategy_counts = db.query(Strategy.status, db.func.count(Strategy.id)).group_by(Strategy.status).all()
        print(f"\n📈 Strategy status breakdown:")
        for status, count in strategy_counts:
            print(f"   {status}: {count} strategies")
        
        # Test recent strategies
        recent_strategies = db.query(Strategy).order_by(Strategy.created_at.desc()).limit(3).all()
        print(f"\n🕐 Most recent strategies:")
        for strategy in recent_strategies:
            print(f"   {strategy.name} - {strategy.created_at}")
        
        db.close()
        return True
        
    except Exception as e:
        print(f"❌ Advanced queries failed: {e}")
        return False

def run_manual_sql_test():
    """Run manual SQL commands to test database"""
    print("\n💻 MANUAL SQL TEST")
    print("=" * 50)
    
    try:
        DATABASE_URL = "postgresql://options_trader:password123@localhost:5432/options_trading_db"
        engine = create_engine(DATABASE_URL)
        
        # Test custom SQL queries
        with engine.connect() as conn:
            # Count all records
            result = conn.execute(text("""
                SELECT 
                    'users' as table_name, COUNT(*) as count FROM users
                UNION ALL
                SELECT 'portfolios', COUNT(*) FROM portfolios  
                UNION ALL
                SELECT 'strategies', COUNT(*) FROM strategies
                UNION ALL
                SELECT 'positions', COUNT(*) FROM positions;
            """))
            
            print("📊 Record counts by table:")
            for row in result:
                print(f"   {row[0]}: {row[1]} records")
            
            # Test database performance
            print(f"\n⚡ Testing database performance...")
            start_time = time.time()
            
            result = conn.execute(text("""
                SELECT u.username, p.name, p.total_value, COUNT(s.id) as strategy_count
                FROM users u
                LEFT JOIN portfolios p ON u.id = p.user_id
                LEFT JOIN strategies s ON u.id = s.user_id
                GROUP BY u.username, p.name, p.total_value;
            """))
            
            end_time = time.time()
            query_time = (end_time - start_time) * 1000
            
            print(f"   Query completed in {query_time:.2f}ms")
            
            results = result.fetchall()
            print(f"📋 User summary ({len(results)} records):")
            for row in results:
                username, portfolio_name, value, strategy_count = row
                print(f"   {username}: {portfolio_name} (${value:,.2f}) - {strategy_count} strategies")
        
        return True
        
    except Exception as e:
        print(f"❌ Manual SQL test failed: {e}")
        return False

def main():
    """Run complete database inspection"""
    print("🔍 OPTIONS TRADING DATABASE INSPECTION")
    print("=" * 60)
    
    # Run all inspections
    tests = [
        ("Schema Inspection", show_database_schema),
        ("Data Contents", show_all_data),
        ("Advanced Queries", test_database_queries),
        ("Manual SQL Test", run_manual_sql_test)
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} failed with error: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 INSPECTION SUMMARY")
    print("=" * 60)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} {test_name}")
    
    all_passed = all(result for _, result in results)
    
    if all_passed:
        print("\n🎉 Database inspection complete!")
        print("✅ Your database is set up correctly and working")
    else:
        print("\n⚠️ Some issues found - check the details above")
    
    return all_passed

if __name__ == "__main__":
    main()