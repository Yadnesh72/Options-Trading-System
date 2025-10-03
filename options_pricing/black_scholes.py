import numpy as np
import pandas as pd
from scipy.stats import norm
from typing import Dict, Tuple, Optional
import logging
from datetime import datetime, timedelta
import math

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BlackScholesModel:
    """
    Black-Scholes Options Pricing Model
    
    This class implements the famous Black-Scholes formula for pricing European options.
    It can calculate option prices, Greeks, and implied volatility.
    """
    
    def __init__(self, risk_free_rate: float = 0.05):
        """
        Initialize the Black-Scholes model
        
        Args:
            risk_free_rate: Annual risk-free interest rate (default: 5% = 0.05)
        """
        self.risk_free_rate = risk_free_rate
        logger.info(f"🧮 Black-Scholes model initialized with risk-free rate: {risk_free_rate:.2%}")
    
    def calculate_option_price(
        self, 
        S: float,                    # Current stock price
        K: float,                    # Strike price
        T: float,                    # Time to expiration (in years)
        r: float = None,             # Risk-free rate (optional)
        sigma: float = 0.25,         # Volatility (annual)
        option_type: str = 'call'    # 'call' or 'put'
    ) -> float:
        """
        Calculate option price using Black-Scholes formula
        
        The Black-Scholes formula:
        Call: C = S₀ * N(d₁) - K * e^(-rT) * N(d₂)
        Put:  P = K * e^(-rT) * N(-d₂) - S₀ * N(-d₁)
        
        Where:
        d₁ = [ln(S₀/K) + (r + σ²/2)T] / (σ√T)
        d₂ = d₁ - σ√T
        
        Args:
            S: Current stock price
            K: Strike price  
            T: Time to expiration in years (e.g., 30 days = 30/365)
            r: Risk-free rate (uses default if None)
            sigma: Volatility (annual, as decimal - e.g., 0.25 = 25%)
            option_type: 'call' or 'put'
            
        Returns:
            Option price (theoretical fair value)
        """
        
        if r is None:
            r = self.risk_free_rate
        
        # Input validation
        if S <= 0:
            raise ValueError("Stock price must be positive")
        if K <= 0:
            raise ValueError("Strike price must be positive")
        if T <= 0:
            raise ValueError("Time to expiration must be positive")
        if sigma <= 0:
            raise ValueError("Volatility must be positive")
        
        try:
            # Calculate d1 and d2
            d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
            d2 = d1 - sigma * math.sqrt(T)
            
            if option_type.lower() == 'call':
                # Call option: C = S₀ * N(d₁) - K * e^(-rT) * N(d₂)
                price = S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
            elif option_type.lower() == 'put':
                # Put option: P = K * e^(-rT) * N(-d₂) - S₀ * N(-d₁)
                price = K * math.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
            else:
                raise ValueError("option_type must be 'call' or 'put'")
            
            return max(price, 0)  # Option price cannot be negative
            
        except Exception as e:
            logger.error(f"❌ Error calculating option price: {e}")
            raise
    
    def calculate_greeks(
        self,
        S: float,                    # Current stock price
        K: float,                    # Strike price
        T: float,                    # Time to expiration (in years)
        r: float = None,             # Risk-free rate
        sigma: float = 0.25,         # Volatility
        option_type: str = 'call'    # 'call' or 'put'
    ) -> Dict[str, float]:
        """
        Calculate option Greeks (risk sensitivities)
        
        Greeks measure how option prices change with respect to various factors:
        
        🔵 Delta (Δ): Price sensitivity to stock price changes
           - Call delta: 0 to +1
           - Put delta: -1 to 0
           - Interpretation: For $1 stock move, option moves $Delta
        
        🟢 Gamma (Γ): Rate of change of Delta
           - Always positive for long options
           - Highest when option is at-the-money
           - Interpretation: How much Delta changes for $1 stock move
        
        🔴 Theta (Θ): Time decay (per day)
           - Usually negative for long options
           - Interpretation: How much option loses value per day
        
        🟡 Vega (ν): Volatility sensitivity (per 1% vol change)
           - Always positive for long options
           - Interpretation: How much option gains for 1% vol increase
        
        🟣 Rho (ρ): Interest rate sensitivity (per 1% rate change)
           - Positive for calls, negative for puts
           - Interpretation: How much option changes for 1% rate change
        
        Returns:
            Dictionary with all Greeks
        """
        
        if r is None:
            r = self.risk_free_rate
        
        try:
            # Calculate d1 and d2
            d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
            d2 = d1 - sigma * math.sqrt(T)
            
            # Standard normal probability density function at d1
            pdf_d1 = norm.pdf(d1)
            
            # Calculate Greeks
            if option_type.lower() == 'call':
                # Call option Greeks
                delta = norm.cdf(d1)
                theta = ((-S * pdf_d1 * sigma) / (2 * math.sqrt(T)) 
                        - r * K * math.exp(-r * T) * norm.cdf(d2)) / 365
                rho = K * T * math.exp(-r * T) * norm.cdf(d2) / 100
            else:  # put option
                # Put option Greeks
                delta = norm.cdf(d1) - 1
                theta = ((-S * pdf_d1 * sigma) / (2 * math.sqrt(T)) 
                        + r * K * math.exp(-r * T) * norm.cdf(-d2)) / 365
                rho = -K * T * math.exp(-r * T) * norm.cdf(-d2) / 100
            
            # Gamma and Vega are the same for calls and puts
            gamma = pdf_d1 / (S * sigma * math.sqrt(T))
            vega = S * pdf_d1 * math.sqrt(T) / 100
            
            greeks = {
                'delta': round(delta, 4),      # Stock price sensitivity
                'gamma': round(gamma, 4),      # Delta sensitivity  
                'theta': round(theta, 4),      # Time decay (per day)
                'vega': round(vega, 4),        # Volatility sensitivity
                'rho': round(rho, 4)           # Interest rate sensitivity
            }
            
            return greeks
            
        except Exception as e:
            logger.error(f"❌ Error calculating Greeks: {e}")
            raise
    
    def calculate_implied_volatility(
        self,
        market_price: float,         # Current market price of option
        S: float,                    # Current stock price
        K: float,                    # Strike price
        T: float,                    # Time to expiration
        r: float = None,             # Risk-free rate
        option_type: str = 'call',   # 'call' or 'put'
        max_iterations: int = 100,   # Maximum iterations for convergence
        tolerance: float = 1e-6      # Convergence tolerance
    ) -> float:
        """
        Calculate implied volatility using Newton-Raphson method
        
        Implied volatility is the volatility that makes the Black-Scholes 
        theoretical price equal to the current market price.
        
        It represents the market's expectation of future volatility.
        
        Args:
            market_price: Current market price of the option
            S, K, T, r: Black-Scholes parameters
            option_type: 'call' or 'put'
            max_iterations: Maximum number of iterations
            tolerance: Convergence tolerance
            
        Returns:
            Implied volatility (as decimal, e.g., 0.25 = 25%)
        """
        
        if r is None:
            r = self.risk_free_rate
        
        # Initial guess for volatility (25%)
        sigma = 0.25
        
        for i in range(max_iterations):
            try:
                # Calculate option price with current volatility guess
                calculated_price = self.calculate_option_price(S, K, T, r, sigma, option_type)
                
                # Calculate vega (sensitivity to volatility)
                d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
                vega = S * norm.pdf(d1) * math.sqrt(T)
                
                # Price difference
                price_diff = calculated_price - market_price
                
                # Check for convergence
                if abs(price_diff) < tolerance:
                    return round(sigma, 4)
                
                # Newton-Raphson update: σ_new = σ_old - f(σ)/f'(σ)
                if vega != 0:
                    sigma = sigma - price_diff / vega
                else:
                    break
                
                # Keep volatility positive and reasonable (0.1% to 500%)
                sigma = max(0.001, min(sigma, 5.0))
                
            except Exception as e:
                logger.warning(f"⚠️ Error in implied volatility iteration {i}: {e}")
                break
        
        logger.warning(f"⚠️ Implied volatility did not converge after {max_iterations} iterations")
        return sigma
    
    def analyze_option_strategy(
        self,
        stock_price: float,
        strategy_legs: list,  # List of option legs
        volatility: float = 0.25
    ) -> Dict:
        """
        Analyze a complete options strategy (multiple legs)
        
        Args:
            stock_price: Current stock price
            strategy_legs: List of dictionaries, each containing:
                - action: 'buy' or 'sell'
                - option_type: 'call' or 'put'
                - strike: Strike price
                - quantity: Number of contracts
                - time_to_expiration: Time in years
            volatility: Expected volatility
            
        Returns:
            Strategy analysis including total cost, max profit/loss, breakevens
        """
        
        total_cost = 0
        total_delta = 0
        total_gamma = 0
        total_theta = 0
        total_vega = 0
        
        leg_details = []
        
        for leg in strategy_legs:
            try:
                # Calculate option price
                option_price = self.calculate_option_price(
                    S=stock_price,
                    K=leg['strike'],
                    T=leg['time_to_expiration'],
                    sigma=volatility,
                    option_type=leg['option_type']
                )
                
                # Calculate Greeks
                greeks = self.calculate_greeks(
                    S=stock_price,
                    K=leg['strike'],
                    T=leg['time_to_expiration'],
                    sigma=volatility,
                    option_type=leg['option_type']
                )
                
                # Determine cost (buy = negative, sell = positive)
                cost_multiplier = -1 if leg['action'] == 'buy' else 1
                quantity = leg['quantity']
                
                leg_cost = cost_multiplier * option_price * quantity * 100  # 100 shares per contract
                total_cost += leg_cost
                
                # Aggregate Greeks
                greek_multiplier = -1 if leg['action'] == 'buy' else 1
                total_delta += greek_multiplier * greeks['delta'] * quantity
                total_gamma += greek_multiplier * greeks['gamma'] * quantity
                total_theta += greek_multiplier * greeks['theta'] * quantity
                total_vega += greek_multiplier * greeks['vega'] * quantity
                
                leg_details.append({
                    'action': leg['action'],
                    'option_type': leg['option_type'],
                    'strike': leg['strike'],
                    'quantity': quantity,
                    'option_price': round(option_price, 2),
                    'leg_cost': round(leg_cost, 2),
                    'delta': round(greeks['delta'] * quantity, 4),
                    'gamma': round(greeks['gamma'] * quantity, 4),
                    'theta': round(greeks['theta'] * quantity, 4),
                    'vega': round(greeks['vega'] * quantity, 4)
                })
                
            except Exception as e:
                logger.error(f"❌ Error analyzing strategy leg: {e}")
                continue
        
        return {
            'total_cost': round(total_cost, 2),
            'net_credit': total_cost > 0,  # True if we receive money
            'total_delta': round(total_delta, 4),
            'total_gamma': round(total_gamma, 4),
            'total_theta': round(total_theta, 4),
            'total_vega': round(total_vega, 4),
            'leg_details': leg_details,
            'strategy_type': self._identify_strategy_type(strategy_legs),
            'analysis_timestamp': datetime.now().isoformat()
        }
    
    def _identify_strategy_type(self, strategy_legs: list) -> str:
        """Helper method to identify common strategy types"""
        
        if len(strategy_legs) == 1:
            leg = strategy_legs[0]
            return f"{leg['action'].title()} {leg['option_type'].title()}"
        
        elif len(strategy_legs) == 2:
            if all(leg['option_type'] == 'call' for leg in strategy_legs):
                return "Call Spread"
            elif all(leg['option_type'] == 'put' for leg in strategy_legs):
                return "Put Spread"
            else:
                return "Straddle/Strangle"
        
        elif len(strategy_legs) == 4:
            return "Iron Condor/Iron Butterfly"
        
        else:
            return "Complex Strategy"

# Example usage and testing
if __name__ == "__main__":
    print("🧮 Testing Black-Scholes Options Pricing Model...")
    print("=" * 70)
    
    # Initialize the model
    bs = BlackScholesModel(risk_free_rate=0.05)
    
    # Example parameters (using realistic Apple data)
    S = 149.45   # Current stock price from our mock data
    K = 150.0    # Strike price: $150 (at-the-money)
    T = 30/365   # Time to expiration: 30 days
    sigma = 0.291 # Volatility: 29.1% (from our mock data)
    
    print(f"\n📊 Example Option Analysis:")
    print(f"Stock Price (S): ${S}")
    print(f"Strike Price (K): ${K}")
    print(f"Time to Expiration: {T*365:.0f} days ({T:.4f} years)")
    print(f"Volatility (σ): {sigma:.1%}")
    print(f"Risk-free Rate (r): {bs.risk_free_rate:.1%}")
    
    # Test 1: Calculate call option price
    print(f"\n🔵 Call Option Analysis:")
    try:
        call_price = bs.calculate_option_price(S, K, T, sigma=sigma, option_type='call')
        print(f"✅ Theoretical Call Price: ${call_price:.2f}")
        
        call_greeks = bs.calculate_greeks(S, K, T, sigma=sigma, option_type='call')
        print(f"📈 Call Greeks:")
        print(f"   Delta (Δ): {call_greeks['delta']:+.4f} (for $1 stock move, option moves ${call_greeks['delta']:.2f})")
        print(f"   Gamma (Γ): {call_greeks['gamma']:+.4f} (Delta changes by {call_greeks['gamma']:.4f} for $1 stock move)")
        print(f"   Theta (Θ): {call_greeks['theta']:+.4f} (option loses ${abs(call_greeks['theta']):.2f} per day)")
        print(f"   Vega (ν):  {call_greeks['vega']:+.4f} (option gains ${call_greeks['vega']:.2f} for 1% vol increase)")
        print(f"   Rho (ρ):   {call_greeks['rho']:+.4f} (option changes ${call_greeks['rho']:.2f} for 1% rate increase)")
    except Exception as e:
        print(f"❌ Call option calculation failed: {e}")
    
    # Test 2: Calculate put option price
    print(f"\n🔴 Put Option Analysis:")
    try:
        put_price = bs.calculate_option_price(S, K, T, sigma=sigma, option_type='put')
        print(f"✅ Theoretical Put Price: ${put_price:.2f}")
        
        put_greeks = bs.calculate_greeks(S, K, T, sigma=sigma, option_type='put')
        print(f"📉 Put Greeks:")
        print(f"   Delta (Δ): {put_greeks['delta']:+.4f} (for $1 stock move, option moves ${abs(put_greeks['delta']):.2f} opposite)")
        print(f"   Gamma (Γ): {put_greeks['gamma']:+.4f} (same as call)")
        print(f"   Theta (Θ): {put_greeks['theta']:+.4f} (option loses ${abs(put_greeks['theta']):.2f} per day)")
        print(f"   Vega (ν):  {put_greeks['vega']:+.4f} (same as call)")
        print(f"   Rho (ρ):   {put_greeks['rho']:+.4f} (option changes ${put_greeks['rho']:.2f} for 1% rate increase)")
    except Exception as e:
        print(f"❌ Put option calculation failed: {e}")
    
    # Test 3: Implied volatility
    print(f"\n🎯 Implied Volatility Analysis:")
    try:
        market_price = 3.75  # Assume market is trading at $3.75
        impl_vol = bs.calculate_implied_volatility(market_price, S, K, T, option_type='call')
        print(f"✅ Market Price: ${market_price:.2f}")
        print(f"✅ Implied Volatility: {impl_vol:.1%}")
        print(f"✅ Our Model Volatility: {sigma:.1%}")
        
        vol_diff = impl_vol - sigma
        if abs(vol_diff) < 0.01:
            print(f"💡 Fairly priced (vol difference: {vol_diff:+.1%})")
        elif vol_diff > 0.01:
            print(f"💰 Option may be overpriced (implied vol {vol_diff:+.1%} higher)")
        else:
            print(f"🎯 Option may be underpriced (implied vol {abs(vol_diff):.1%} lower)")
        
        # Verify by calculating price with implied volatility
        verify_price = bs.calculate_option_price(S, K, T, sigma=impl_vol, option_type='call')
        print(f"✅ Verification: ${verify_price:.2f} (should equal market price)")
    except Exception as e:
        print(f"❌ Implied volatility calculation failed: {e}")
    
    # Test 4: Strategy analysis (Covered Call example)
    print(f"\n📊 Strategy Analysis - Covered Call:")
    try:
        # Covered Call = Buy 100 shares + Sell 1 call
        covered_call_legs = [
            {
                'action': 'sell',
                'option_type': 'call',
                'strike': 155.0,  # Sell call $5 out-of-the-money
                'quantity': 1,
                'time_to_expiration': T
            }
        ]
        
        strategy_analysis = bs.analyze_option_strategy(S, covered_call_legs, sigma)
        
        print(f"✅ Strategy: {strategy_analysis['strategy_type']}")
        print(f"💰 Option Premium Received: ${strategy_analysis['total_cost']:.2f}")
        print(f"📊 Net Greeks:")
        print(f"   Delta: {strategy_analysis['total_delta']:+.4f}")
        print(f"   Theta: {strategy_analysis['total_theta']:+.4f} (daily income)")
        print(f"   Vega: {strategy_analysis['total_vega']:+.4f}")
        
        # Calculate max profit for covered call
        call_strike = 155.0
        stock_cost = S * 100  # 100 shares
        option_premium = strategy_analysis['total_cost']
        max_profit = (call_strike - S) * 100 + option_premium
        print(f"💎 Max Profit: ${max_profit:.2f} (if stock reaches ${call_strike})")
        
    except Exception as e:
        print(f"❌ Strategy analysis failed: {e}")
    
    # Test 5: Sensitivity analysis
    print(f"\n📈 Price Sensitivity Analysis:")
    print(f"How call option price changes with stock price:")
    stock_range = [140, 145, 149.45, 155, 160]  # Include current price
    for price in stock_range:
        try:
            option_price = bs.calculate_option_price(price, K, T, sigma=sigma, option_type='call')
            price_indicator = " ← Current" if price == S else ""
            print(f"   Stock: ${price:<6} → Call: ${option_price:.2f}{price_indicator}")
        except Exception as e:
            print(f"   Stock: ${price:<6} → Error: {e}")
    
    print(f"\n🎉 Black-Scholes model testing complete!")
    print(f"💡 The model is ready to price options for our trading strategies!")
    print("=" * 70)