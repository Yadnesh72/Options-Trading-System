# main.py
from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy.orm import Session
from typing import List, Optional
from pydantic import BaseModel
from datetime import datetime, timedelta
import jwt
from passlib.context import CryptContext

# Import your database
from database.database import get_db, create_tables, create_sample_data
from database.models import User, Portfolio, Strategy, Position

# Try to import your ML models
try:
    from ml_models.price_prediction import PricePredictionModel
    from strategy_engine.strategy_generator import StrategyGenerator
    ML_AVAILABLE = True
    print("✅ ML models loaded successfully")
except ImportError as e:
    print(f"⚠️ ML models not available: {e}")
    ML_AVAILABLE = False

# Create FastAPI app
app = FastAPI(title="Options Trading API", version="1.0.0")

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Security
security = HTTPBearer()
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
SECRET_KEY = "your-secret-key-change-this"
ALGORITHM = "HS256"

# Initialize ML models if available
if ML_AVAILABLE:
    try:
        price_model = PricePredictionModel()
        strategy_generator = StrategyGenerator()
        print("✅ ML services initialized")
    except Exception as e:
        print(f"❌ Failed to initialize ML: {e}")
        ML_AVAILABLE = False

# Pydantic models for API
class UserLogin(BaseModel):
    username: str
    password: str

class StrategyCreate(BaseModel):
    symbol: str
    outlook: str
    risk_tolerance: str = "medium"
    max_loss: float = 1000.0
    target_profit: float = 2000.0

# Utility functions
def create_access_token(data: dict):
    to_encode = data.copy()
    expire = datetime.utcnow() + timedelta(hours=24)
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)

def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security), db: Session = Depends(get_db)):
    try:
        payload = jwt.decode(credentials.credentials, SECRET_KEY, algorithms=[ALGORITHM])
        username = payload.get("sub")
        user = db.query(User).filter(User.username == username).first()
        if user is None:
            raise HTTPException(status_code=401, detail="Invalid token")
        return user
    except jwt.PyJWTError:
        raise HTTPException(status_code=401, detail="Invalid token")

# API Routes
@app.get("/")
async def root():
    return {
        "message": "Options Trading System API",
        "ml_available": ML_AVAILABLE,
        "status": "running"
    }

@app.get("/health")
async def health():
    return {"status": "healthy", "ml_models": ML_AVAILABLE}

# Authentication
@app.post("/api/v1/auth/login")
async def login(credentials: UserLogin, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.username == credentials.username).first()
    
    if not user or not pwd_context.verify(credentials.password, user.hashed_password):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    
    token = create_access_token(data={"sub": user.username})
    
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "id": str(user.id),
            "username": user.username,
            "email": user.email
        }
    }

@app.get("/api/v1/auth/me")
async def get_current_user(current_user: User = Depends(verify_token)):
    return {
        "id": str(current_user.id),
        "username": current_user.username,
        "email": current_user.email,
        "risk_tolerance": current_user.risk_tolerance
    }

# Portfolio endpoints
@app.get("/api/v1/portfolio/summary")
async def get_portfolio_summary(current_user: User = Depends(verify_token), db: Session = Depends(get_db)):
    portfolio = db.query(Portfolio).filter(Portfolio.user_id == current_user.id).first()
    
    if not portfolio:
        # Create default portfolio if none exists
        portfolio = Portfolio(
            user_id=current_user.id,
            name="Main Portfolio",
            total_value=10000.0,
            cash_balance=10000.0
        )
        db.add(portfolio)
        db.commit()
        db.refresh(portfolio)
    
    # Generate sample performance data
    performance_history = []
    for i in range(30):
        date = (datetime.now() - timedelta(days=29-i)).strftime("%Y-%m-%d")
        value = portfolio.total_value + (i * 100)