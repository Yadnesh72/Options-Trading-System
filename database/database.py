# database/database.py
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from database.models import Base, User, Portfolio, Strategy
from passlib.context import CryptContext

# Database connection - UPDATED TO PORT 5433
DATABASE_URL = "postgresql://options_trader:password123@localhost:5433/options_trading_db"

# Create engine and session
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def get_db():
    """Get database session"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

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
        
        print("✅ Sample data created!")
        print("   Login: demo / demo123")
        
    except Exception as e:
        print(f"❌ Error creating sample data: {e}")
        db.rollback()
    finally:
        db.close()

if __name__ == "__main__":
    create_tables()
    create_sample_data()