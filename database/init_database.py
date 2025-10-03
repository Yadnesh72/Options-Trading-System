# init_database.py - Fixed version for SQLAlchemy 2.0
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text, Boolean, ForeignKey, JSON, text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import declarative_base, relationship, sessionmaker  # Updated import
import uuid
from datetime import datetime
from passlib.context import CryptContext

# Database connection
DATABASE_URL = "postgresql://options_trader:password123@localhost:5433/options_trading_db"

# Create engine and session
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()  # Updated to use the new import

# Define models directly in this file to avoid import issues
class User(Base):
    __tablename__ = "users"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    username = Column(String(50), unique=True, nullable=False)
    email = Column(String(100), unique=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    is_active = Column(Boolean, default=True)
    risk_tolerance = Column(String(20), default="medium")
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    portfolios = relationship("Portfolio", back_populates="user")
    strategies = relationship("Strategy", back_populates="user")

class Portfolio(Base):
    __tablename__ = "portfolios"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id"))
    name = Column(String(100), nullable=False)
    total_value = Column(Float, default=0.0)
    cash_balance = Column(Float, default=0.0)
    daily_pnl = Column(Float, default=0.0)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    user = relationship("User", back_populates="portfolios")
    positions = relationship("Position", back_populates="portfolio")

class Position(Base):
    __tablename__ = "positions"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    portfolio_id = Column(UUID(as_uuid=True), ForeignKey("portfolios.id"))
    symbol = Column(String(10), nullable=False)
    position_type = Column(String(20), nullable=False)
    quantity = Column(Integer, nullable=False)
    avg_cost = Column(Float, nullable=False)
    current_price = Column(Float)
    unrealized_pnl = Column(Float, default=0.0)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    portfolio = relationship("Portfolio", back_populates="positions")

class Strategy(Base):
    __tablename__ = "strategies"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id"))
    name = Column(String(100), nullable=False)
    description = Column(Text)
    strategy_type = Column(String(50), nullable=False)
    underlying_symbol = Column(String(10), nullable=False)
    parameters = Column(JSON)
    expected_return = Column(Float)
    max_loss = Column(Float)
    target_profit = Column(Float)
    generated_explanation = Column(Text)
    status = Column(String(20), default="draft")
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    user = relationship("User", back_populates="strategies")

def create_tables():
    """Create all database tables"""
    print("🗄️ Creating database tables...")
    Base.metadata.create_all(bind=engine)
    print("✅ Tables created successfully!")

def create_sample_data():
    """Create sample data for testing"""
    print("📝 Creating sample data...")
    
    pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
    db = SessionLocal()
    
    try:
        # Check if demo user exists
        existing_user = db.query(User).filter(User.username == "demo").first()
        if existing_user:
            print("✅ Sample data already exists")
            return
        
        # Create demo user
        user = User(
            username="demo",
            email="demo@trading.com",
            hashed_password=pwd_context.hash("demo123"),
            risk_tolerance="medium"
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        print(f"👤 Created user: {user.username}")
        
        # Create portfolio
        portfolio = Portfolio(
            user_id=user.id,
            name="Demo Portfolio",
            total_value=50000.0,
            cash_balance=25000.0,
            daily_pnl=1200.0
        )
        db.add(portfolio)
        db.commit()
        print(f"💼 Created portfolio: {portfolio.name}")
        
        # Create sample strategy
        strategy = Strategy(
            user_id=user.id,
            name="AAPL Bull Call Strategy",
            description="AI-generated bullish strategy",
            strategy_type="bull_call_spread",
            underlying_symbol="AAPL",
            parameters={"strike1": 150, "strike2": 160},
            expected_return=0.20,
            max_loss=-1000.0,
            target_profit=2000.0,
            generated_explanation="This strategy benefits from moderate upward movement in AAPL stock",
            status="active"
        )
        db.add(strategy)
        db.commit()
        print(f"📊 Created strategy: {strategy.name}")
        
        print("\n✅ Sample data created successfully!")
        print("🔑 Login credentials:")
        print("   Username: demo")
        print("   Password: demo123")
        
    except Exception as e:
        print(f"❌ Error creating sample data: {e}")
        db.rollback()
        raise
    finally:
        db.close()

def show_database_contents():
    """Show what's in the database"""
    print("\n📊 Database contents:")
    
    db = SessionLocal()
    try:
        # Show tables
        from sqlalchemy import inspect
        inspector = inspect(engine)
        tables = inspector.get_table_names()
        print(f"📋 Tables: {', '.join(tables)}")
        
        # Show users
        users = db.query(User).all()
        print(f"👥 Users: {len(users)}")
        for user in users:
            print(f"   - {user.username} ({user.email})")
        
        # Show portfolios  
        portfolios = db.query(Portfolio).all()
        print(f"💼 Portfolios: {len(portfolios)}")
        for portfolio in portfolios:
            print(f"   - {portfolio.name}: ${portfolio.total_value:,.2f}")
            
        # Show strategies
        strategies = db.query(Strategy).all()
        print(f"📊 Strategies: {len(strategies)}")
        for strategy in strategies:
            print(f"   - {strategy.name} ({strategy.status})")
            
    except Exception as e:
        print(f"❌ Error reading database: {e}")
    finally:
        db.close()

def main():
    """Main initialization function"""
    print("🚀 INITIALIZING OPTIONS TRADING DATABASE")
    print("=" * 50)
    
    try:
        # Test connection first - FIXED to use text()
        print("🔗 Testing database connection...")
        with engine.connect() as conn:
            result = conn.execute(text("SELECT 1"))  # Fixed: wrapped in text()
            print("✅ Connection successful!")
        
        # Create tables
        create_tables()
        
        # Create sample data
        create_sample_data()
        
        # Show contents
        show_database_contents()
        
        print("\n🎉 Database initialization complete!")
        print("🚀 Next steps:")
        print("   1. Run: python main.py")
        print("   2. Visit: http://localhost:8000/docs")
        
    except Exception as e:
        print(f"❌ Database initialization failed: {e}")
        return False
        
    return True

if __name__ == "__main__":
    main()