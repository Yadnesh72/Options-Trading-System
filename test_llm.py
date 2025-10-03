import requests
import json
from typing import Dict, List, Optional
import logging
from datetime import datetime
import time
import os

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FreeFinancialLLM:
    """
    Free Financial LLM using multiple free APIs
    
    Supports:
    1. Hugging Face Inference API (completely free)
    2. Groq API (free tier: 6,000 requests/day)
    3. Together AI (free tier: $25/month credit)
    4. Cohere API (free tier: 1000 requests/month)
    5. Your existing Ollama (enhanced with financial prompts)
    """
    
    def __init__(self, preferred_api="huggingface", fallback_to_ollama=True):
        """
        Initialize Free Financial LLM
        
        Args:
            preferred_api: "huggingface", "groq", "together", "cohere", or "ollama"
            fallback_to_ollama: Fallback to local Ollama if APIs fail
        """
        self.preferred_api = preferred_api
        self.fallback_to_ollama = fallback_to_ollama
        self.available_apis = {}
        
        # Test which APIs are available
        self._test_api_availability()
        
        # Build financial knowledge base
        self.financial_knowledge = self._build_financial_knowledge_base()
        
        logger.info(f"🤖 Free Financial LLM initialized")
        logger.info(f"📊 Preferred API: {preferred_api}")
        logger.info(f"✅ Available APIs: {list(self.available_apis.keys())}")
    
    def _test_api_availability(self):
        """Test which free APIs are available"""
        
        # Test Hugging Face (no API key required for many models)
        try:
            response = requests.get("https://api-inference.huggingface.co/models/microsoft/DialoGPT-medium", timeout=5)
            if response.status_code in [200, 503]:  # 503 = model loading
                self.available_apis['huggingface'] = True
                logger.info("✅ Hugging Face API available (free)")
        except:
            pass
        
        # Test Groq (free API key required)
        groq_key = os.getenv('GROQ_API_KEY')
        if groq_key:
            try:
                headers = {"Authorization": f"Bearer {groq_key}"}
                response = requests.get("https://api.groq.com/openai/v1/models", headers=headers, timeout=5)
                if response.status_code == 200:
                    self.available_apis['groq'] = True
                    logger.info("✅ Groq API available (free tier)")
            except:
                pass
        
        # Test Together AI (free credits)
        together_key = os.getenv('TOGETHER_API_KEY')
        if together_key:
            try:
                headers = {"Authorization": f"Bearer {together_key}"}
                response = requests.get("https://api.together.xyz/models", headers=headers, timeout=5)
                if response.status_code == 200:
                    self.available_apis['together'] = True
                    logger.info("✅ Together AI available (free credits)")
            except:
                pass
        
        # Test Ollama (your existing setup)
        if self.fallback_to_ollama:
            try:
                response = requests.get("http://localhost:11434/api/tags", timeout=3)
                if response.status_code == 200:
                    self.available_apis['ollama'] = True
                    logger.info("✅ Ollama available (local)")
            except:
                pass
    
    def _build_financial_knowledge_base(self) -> str:
        """Build comprehensive financial knowledge for context"""
        
        return """
SPECIALIZED FINANCIAL KNOWLEDGE BASE:

OPTIONS TRADING STRATEGIES:
- Covered Call: Own stock + sell call (income, neutral-bullish)
- Iron Condor: Sell call spread + put spread (neutral, high IV)
- Long Straddle: Buy call + put (volatility, direction uncertain)
- Bull Call Spread: Buy call + sell higher call (moderately bullish)
- Bear Put Spread: Buy put + sell lower put (moderately bearish)
- Protective Put: Own stock + buy put (insurance)

MARKET CONDITIONS:
- High Volatility (>30%): Sell premium strategies (iron condors, covered calls)
- Low Volatility (<15%): Buy options cheap (straddles, long calls/puts)
- Bullish Market: Bull spreads, covered calls, cash-secured puts
- Bearish Market: Bear spreads, protective puts, covered calls
- Neutral Market: Iron condors, covered calls, short strangles

RISK MANAGEMENT:
- Position Size: Max 2-5% per trade, 1-2% for long options
- Time Decay: Close positions 30-45 days before expiration
- Profit Taking: 25-50% of max profit for short options
- Stop Losses: 50% loss for long options, 200% of credit for short

OPTION GREEKS:
- Delta: Directional exposure (calls 0-1, puts -1-0)
- Theta: Time decay (negative for longs, positive for shorts)
- Vega: Volatility sensitivity (positive for longs)
- Gamma: Delta acceleration (highest ATM near expiration)
"""
    
    def generate_financial_response(
        self, 
        question: str, 
        symbol: str = None,
        market_data: Dict = None,
        user_level: str = "beginner"
    ) -> Dict:
        """
        Generate financial response using best available free API
        
        Args:
            question: Financial question
            symbol: Stock symbol for context
            market_data: Current market data
            user_level: User experience level
            
        Returns:
            Financial response with explanations
        """
        
        logger.info(f"💬 Generating financial response: {question[:50]}...")
        
        # Build comprehensive prompt with financial context
        prompt = self._build_financial_prompt(question, symbol, market_data, user_level)
        
        # Try APIs in order of preference
        api_order = [self.preferred_api] + [api for api in self.available_apis.keys() if api != self.preferred_api]
        
        for api_name in api_order:
            if api_name not in self.available_apis:
                continue
                
            try:
                if api_name == "huggingface":
                    response = self._call_huggingface_api(prompt)
                elif api_name == "groq":
                    response = self._call_groq_api(prompt)
                elif api_name == "together":
                    response = self._call_together_api(prompt)
                elif api_name == "cohere":
                    response = self._call_cohere_api(prompt)
                elif api_name == "ollama":
                    response = self._call_ollama_api(prompt)
                else:
                    continue
                
                if response:
                    logger.info(f"✅ Financial response generated using {api_name}")
                    
                    return {
                        'response': response,
                        'api_used': api_name,
                        'symbol': symbol,
                        'market_data': market_data,
                        'user_level': user_level,
                        'confidence': self._calculate_confidence(response),
                        'timestamp': datetime.now().isoformat(),
                        'cost': 'free' if api_name != 'openai' else 'paid'
                    }
                    
            except Exception as e:
                logger.warning(f"⚠️ {api_name} API failed: {e}")
                continue
        
        # If all APIs fail, provide knowledge-based response
        return {
            'response': self._get_knowledge_based_response(question, symbol, market_data),
            'api_used': 'knowledge_base_fallback',
            'symbol': symbol,
            'confidence': 60,
            'timestamp': datetime.now().isoformat(),
            'cost': 'free'
        }
    
    def _build_financial_prompt(
        self, 
        question: str, 
        symbol: str = None,
        market_data: Dict = None,
        user_level: str = "beginner"
    ) -> str:
        """Build specialized financial prompt"""
        
        market_context = ""
        if symbol and market_data:
            price = market_data.get('price', 0)
            change = market_data.get('change_percent', 0)
            vol = market_data.get('volatility', 0)
            
            market_context = f"""
CURRENT MARKET DATA FOR {symbol}:
- Price: ${price:.2f} ({change:+.1f}%)
- Volatility: {vol:.1%}
- Trend: {'Bullish' if change > 1 else 'Bearish' if change < -1 else 'Neutral'}
"""
        
        prompt = f"""You are a specialized financial advisor focused exclusively on options trading and stock market analysis.

FINANCIAL EXPERTISE:
{self.financial_knowledge}

{market_context}

USER LEVEL: {user_level.title()}
{"- Explain concepts clearly, define technical terms" if user_level == "beginner" else "- Assume basic knowledge, focus on analysis" if user_level == "intermediate" else "- Use advanced terminology, focus on nuanced strategies"}

QUESTION: {question}

INSTRUCTIONS:
- Answer ONLY financial and trading questions
- Be specific and educational
- Include risk warnings
- Use market data if provided
- Explain WHY strategies work
- Provide actionable advice

Response (2-3 paragraphs):"""
        
        return prompt
    
    def _call_huggingface_api(self, prompt: str) -> str:
        """Call Hugging Face Inference API (completely free)"""
        
        # Use a good free model for text generation
        api_url = "https://api-inference.huggingface.co/models/microsoft/DialoGPT-large"
        
        payload = {
            "inputs": prompt,
            "parameters": {
                "max_length": 500,
                "temperature": 0.7,
                "do_sample": True,
                "top_p": 0.9,
                "return_full_text": False
            }
        }
        
        response = requests.post(api_url, json=payload, timeout=30)
        
        if response.status_code == 200:
            result = response.json()
            if isinstance(result, list) and len(result) > 0:
                return result[0].get('generated_text', '').strip()
        elif response.status_code == 503:
            # Model is loading, wait and retry
            time.sleep(20)
            response = requests.post(api_url, json=payload, timeout=30)
            if response.status_code == 200:
                result = response.json()
                if isinstance(result, list) and len(result) > 0:
                    return result[0].get('generated_text', '').strip()
        
        raise Exception(f"Hugging Face API error: {response.status_code}")
    
    def _call_groq_api(self, prompt: str) -> str:
        """Call Groq API (free tier: 6,000 requests/day)"""
        
        api_key = os.getenv('GROQ_API_KEY')
        if not api_key:
            raise Exception("GROQ_API_KEY not found in environment")
        
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "messages": [
                {
                    "role": "system",
                    "content": "You are a specialized financial advisor focused on options trading."
                },
                {
                    "role": "user", 
                    "content": prompt
                }
            ],
            "model": "llama3-8b-8192",  # Free tier model
            "max_tokens": 400,
            "temperature": 0.7
        }
        
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=30
        )
        
        if response.status_code == 200:
            result = response.json()
            return result['choices'][0]['message']['content'].strip()
        else:
            raise Exception(f"Groq API error: {response.status_code}")
    
    def _call_together_api(self, prompt: str) -> str:
        """Call Together AI (free credits)"""
        
        api_key = os.getenv('TOGETHER_API_KEY')
        if not api_key:
            raise Exception("TOGETHER_API_KEY not found in environment")
        
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": "meta-llama/Llama-2-7b-chat-hf",
            "prompt": prompt,
            "max_tokens": 400,
            "temperature": 0.7,
            "top_p": 0.9,
            "stop": ["</s>"]
        }
        
        response = requests.post(
            "https://api.together.xyz/inference",
            headers=headers,
            json=payload,
            timeout=30
        )
        
        if response.status_code == 200:
            result = response.json()
            return result['output']['choices'][0]['text'].strip()
        else:
            raise Exception(f"Together AI error: {response.status_code}")
    
    def _call_cohere_api(self, prompt: str) -> str:
        """Call Cohere API (free tier)"""
        
        api_key = os.getenv('COHERE_API_KEY')
        if not api_key:
            raise Exception("COHERE_API_KEY not found in environment")
        
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": "command",
            "prompt": prompt,
            "max_tokens": 400,
            "temperature": 0.7
        }
        
        response = requests.post(
            "https://api.cohere.ai/v1/generate",
            headers=headers,
            json=payload,
            timeout=30
        )
        
        if response.status_code == 200:
            result = response.json()
            return result['generations'][0]['text'].strip()
        else:
            raise Exception(f"Cohere API error: {response.status_code}")
    
    def _call_ollama_api(self, prompt: str) -> str:
        """Call your existing Ollama setup"""
        
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "llama3",
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.7,
                    "num_predict": 200,
                    "top_k": 40
                }
            },
            timeout=45
        )
        
        if response.status_code == 200:
            result = response.json()
            return result.get('response', '').strip()
        else:
            raise Exception(f"Ollama error: {response.status_code}")
    
    def _calculate_confidence(self, response: str) -> float:
        """Calculate confidence score"""
        
        confidence = 70
        
        # Higher confidence for financial terminology
        financial_terms = ['volatility', 'delta', 'theta', 'strategy', 'risk', 'premium']
        terms_used = sum(1 for term in financial_terms if term in response.lower())
        confidence += terms_used * 5
        
        # Lower confidence for uncertain language
        uncertain_words = ['maybe', 'might', 'could', 'possibly']
        uncertainty = sum(1 for word in uncertain_words if word in response.lower())
        confidence -= uncertainty * 10
        
        return min(100, max(40, confidence))
    
    def _get_knowledge_based_response(self, question: str, symbol: str = None, market_data: Dict = None) -> str:
        """Generate response using financial knowledge base"""
        
        question_lower = question.lower()
        
        # Match question to knowledge areas
        if any(word in question_lower for word in ['covered call', 'sell call']):
            response = "A covered call strategy involves owning 100 shares of stock and selling a call option against those shares. This generates immediate income through premium collection while maintaining upside potential to the strike price. Best used in neutral to slightly bullish markets with moderate to high implied volatility."
        
        elif any(word in question_lower for word in ['iron condor', 'condor']):
            response = "An iron condor is a neutral strategy involving selling both a call spread and put spread. You collect premium upfront and profit if the stock stays within the range defined by your sold strikes. Best for range-bound stocks with high implied volatility."
        
        elif any(word in question_lower for word in ['straddle', 'volatility']):
            response = "A long straddle involves buying both a call and put at the same strike price. This strategy profits from large price movements in either direction. Best used when expecting significant volatility but uncertain about direction, such as before earnings announcements."
        
        elif any(word in question_lower for word in ['delta', 'gamma', 'theta', 'vega', 'greek']):
            response = "Option Greeks measure risk sensitivities: Delta shows directional risk, Gamma measures delta changes, Theta represents time decay, and Vega indicates volatility sensitivity. Understanding Greeks is crucial for managing options positions and portfolio risk."
        
        else:
            response = "I specialize in options trading and financial analysis. I can help with strategy selection, risk management, market analysis, and options fundamentals. Please ask about specific trading strategies or market conditions."
        
        # Add market context if available
        if symbol and market_data:
            price = market_data.get('price', 0)
            vol = market_data.get('volatility', 0)
            response += f"\n\nFor {symbol} specifically at ${price:.2f} with {vol:.1%} volatility, consider how current market conditions align with the strategy requirements."
        
        return response
    
    def chat_interface(self) -> None:
        """Interactive chat interface for testing"""
        
        print("🤖 Free Financial LLM Chat Interface")
        print("=" * 60)
        print("💬 Ask me anything about options trading or financial markets!")
        print("💡 Example: 'What's the best strategy for AAPL?'")
        print("🛑 Type 'quit' to exit")
        print()
        
        while True:
            try:
                # Get user input
                question = input("💬 You: ").strip()
                
                if question.lower() in ['quit', 'exit', 'q']:
                    print("👋 Thanks for using Free Financial LLM!")
                    break
                
                if not question:
                    continue
                
                # Extract symbol if mentioned
                symbol = None
                words = question.upper().split()
                for word in words:
                    if len(word) >= 2 and len(word) <= 5 and word.isalpha():
                        # Simple symbol detection
                        if word in ['AAPL', 'MSFT', 'GOOGL', 'TSLA', 'AMZN', 'NVDA', 'META', 'SPY', 'QQQ']:
                            symbol = word
                            break
                
                # Get market data if symbol detected
                market_data = None
                if symbol:
                    try:
                        # Use your existing market data client
                        import sys
                        sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                        from data_ingestion.market_data_client import MarketDataClient
                        
                        client = MarketDataClient(use_mock_data=True)
                        stock_data = client.get_stock_price(symbol)
                        vol = client.calculate_volatility(symbol)
                        
                        market_data = {
                            'symbol': symbol,
                            'price': stock_data['price'],
                            'change_percent': stock_data['change_percent'],
                            'volatility': vol
                        }
                        
                        print(f"📊 Using market data for {symbol}: ${stock_data['price']:.2f} ({stock_data['change_percent']:+.1f}%)")
                        
                    except Exception as e:
                        logger.warning(f"⚠️ Market data fetch failed: {e}")
                
                # Generate response
                print("🤖 Thinking...")
                
                response = self.generate_financial_response(
                    question=question,
                    symbol=symbol,
                    market_data=market_data,
                    user_level="beginner"
                )
                
                # Display response
                print(f"\n🤖 FinanceBot ({response['api_used']}): ")
                print("-" * 60)
                
                # Word wrap response
                answer = response['response']
                words = answer.split()
                lines = []
                current_line = []
                
                for word in words:
                    current_line.append(word)
                    if len(' '.join(current_line)) > 70:
                        lines.append(' '.join(current_line[:-1]))
                        current_line = [word]
                
                if current_line:
                    lines.append(' '.join(current_line))
                
                for line in lines:
                    print(line)
                
                print("-" * 60)
                print(f"💡 Confidence: {response['confidence']}% | API: {response['api_used']} | Cost: {response['cost']}")
                print()
                
            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
                continue

# Quick setup guide for free APIs
def setup_free_apis():
    """Guide for setting up free API keys"""
    
    print("🆓 FREE LLM API SETUP GUIDE")
    print("=" * 60)
    
    print("\n🥇 Option 1: Hugging Face (NO API KEY REQUIRED)")
    print("✅ Completely free for many models")
    print("✅ No signup required for basic usage")
    print("✅ Works immediately")
    print("🔗 Visit: https://huggingface.co/")
    
    print("\n🥈 Option 2: Groq (FREE API KEY)")
    print("✅ 6,000 free requests per day")
    print("✅ Lightning fast inference")
    print("✅ High-quality Llama models")
    print("🔗 Visit: https://console.groq.com/")
    print("📝 Add to .env: GROQ_API_KEY=your_free_key")
    
    print("\n🥉 Option 3: Together AI (FREE CREDITS)")
    print("✅ $25 free credits monthly")
    print("✅ Multiple model options")
    print("✅ Good for experimentation")
    print("🔗 Visit: https://together.ai/")
    print("📝 Add to .env: TOGETHER_API_KEY=your_key")
    
    print("\n🎯 Option 4: Cohere (FREE TIER)")
    print("✅ 1,000 free requests monthly")
    print("✅ Good text generation")
    print("✅ Easy integration")
    print("🔗 Visit: https://cohere.com/")
    print("📝 Add to .env: COHERE_API_KEY=your_key")
    
    print("\n🦙 Option 5: Your Existing Ollama (ALWAYS FREE)")
    print("✅ Unlimited usage")
    print("✅ Already working in your system")
    print("✅ No internet required")
    print("✅ Complete privacy")

# Example usage and testing
if __name__ == "__main__":
    print("🆓 Testing Free Financial LLM APIs...")
    print("=" * 80)
    
    try:
        # Initialize free financial LLM
        free_llm = FreeFinancialLLM(preferred_api="huggingface", fallback_to_ollama=True)
        
        # Test financial questions
        test_questions = [
            {
                'question': "What's a covered call strategy?",
                'symbol': None
            },
            {
                'question': "Should I buy AAPL call options right now?",
                'symbol': "AAPL"
            },
            {
                'question': "How do I manage risk in options trading?",
                'symbol': None
            }
        ]
        
        for i, test in enumerate(test_questions, 1):
            print(f"\n📝 Test {i}: {test['question']}")
            
            # Add mock market data for AAPL
            market_data = None
            if test['symbol'] == 'AAPL':
                market_data = {
                    'symbol': 'AAPL',
                    'price': 150.25,
                    'change_percent': 1.8,
                    'volatility': 0.285
                }
                print(f"📊 Using market data: AAPL at $150.25 (+1.8%)")
            
            try:
                response = free_llm.generate_financial_response(
                    question=test['question'],
                    symbol=test['symbol'],
                    market_data=market_data
                )
                
                print(f"✅ Response generated using: {response['api_used']}")
                print(f"💰 Cost: {response['cost']}")
                print(f"🎯 Confidence: {response['confidence']}%")
                
                # Show first part of response
                answer = response['response']
                if len(answer) > 200:
                    answer = answer[:200] + "..."
                
                print(f"📝 Answer: {answer}")
                
            except Exception as e:
                print(f"❌ Test {i} failed: {e}")
        
        print(f"\n💬 Starting interactive chat interface...")
        print(f"🎯 Available APIs: {list(free_llm.available_apis.keys())}")
        
        # Start chat interface
        free_llm.chat_interface()
        
    except Exception as e:
        print(f"❌ Free LLM test failed: {e}")
        print("\n🔧 Setup one of these free options:")
        setup_free_apis()