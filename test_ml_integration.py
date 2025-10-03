# test_ml_integration.py - Figure out what's in your ML files
import os
import sys
import importlib.util
import inspect

def analyze_ml_file(file_path, module_name):
    """Analyze an ML Python file to see what's inside"""
    print(f"\n🔍 Analyzing: {file_path}")
    print("=" * 50)
    
    if not os.path.exists(file_path):
        print(f"❌ File not found: {file_path}")
        return None
    
    try:
        # Load the module
        spec = importlib.util.spec_from_file_location(module_name, file_path)
        module = importlib.util.module_from_spec(spec)
        
        # Add the path to sys.path to handle imports
        sys.path.insert(0, os.path.dirname(file_path))
        
        try:
            spec.loader.exec_module(module)
            print("✅ Module loaded successfully")
        except Exception as e:
            print(f"⚠️ Module loaded with errors: {e}")
            # Continue anyway to see what we can find
        
        # Find all classes
        classes = []
        functions = []
        
        for name, obj in inspect.getmembers(module):
            if inspect.isclass(obj) and obj.__module__ == module.__name__:
                classes.append((name, obj))
            elif inspect.isfunction(obj) and obj.__module__ == module.__name__:
                functions.append((name, obj))
        
        print(f"📋 Found {len(classes)} classes and {len(functions)} functions")
        
        # Show classes
        if classes:
            print("\n🏗️ CLASSES:")
            for class_name, class_obj in classes:
                print(f"   📦 {class_name}")
                
                # Show methods
                methods = [method for method in dir(class_obj) 
                          if not method.startswith('_') and callable(getattr(class_obj, method, None))]
                if methods:
                    print(f"      Methods: {', '.join(methods[:5])}{'...' if len(methods) > 5 else ''}")
        
        # Show key functions
        if functions:
            print("\n⚙️ FUNCTIONS:")
            for func_name, func_obj in functions[:10]:  # Show first 10
                print(f"   🔧 {func_name}")
        
        return {"classes": classes, "functions": functions}
        
    except Exception as e:
        print(f"❌ Analysis failed: {e}")
        return None
    finally:
        # Clean up sys.path
        if os.path.dirname(file_path) in sys.path:
            sys.path.remove(os.path.dirname(file_path))

def find_prediction_methods(file_path):
    """Look for prediction-related methods"""
    print(f"\n🎯 Looking for prediction methods in: {file_path}")
    
    try:
        with open(file_path, 'r') as f:
            content = f.read()
        
        # Look for key patterns
        prediction_patterns = [
            'def predict',
            'def predict_',
            'class.*Model',
            'class.*Prediction',
            'class.*Engine'
        ]
        
        found_patterns = []
        for pattern in prediction_patterns:
            import re
            matches = re.findall(pattern + r'[^(\n]*', content, re.IGNORECASE)
            if matches:
                found_patterns.extend(matches)
        
        if found_patterns:
            print("🎯 Found prediction-related code:")
            for pattern in found_patterns[:10]:  # Show first 10
                print(f"   {pattern}")
        else:
            print("❌ No prediction patterns found")
            
        return found_patterns
        
    except Exception as e:
        print(f"❌ Pattern search failed: {e}")
        return []

def main():
    """Analyze all ML files"""
    print("🧪 ML MODELS INTEGRATION ANALYSIS")
    print("=" * 60)
    
    # Files to analyze
    ml_files = [
        ("ml_models/price_prediction.py", "price_prediction"),
        ("strategy_engine/strategy_generator.py", "strategy_generator"),
        ("strategy_engine/enhance_strategy_engine.py", "enhance_strategy_engine")
    ]
    
    results = {}
    
    for file_path, module_name in ml_files:
        if os.path.exists(file_path):
            results[module_name] = analyze_ml_file(file_path, module_name)
            find_prediction_methods(file_path)
        else:
            print(f"\n❌ File not found: {file_path}")
    
    # Generate integration suggestions
    print("\n" + "=" * 60)
    print("🔧 INTEGRATION SUGGESTIONS")
    print("=" * 60)
    
    print("Based on the analysis above, update your main.py imports:")
    print("1. Find the correct class names from the analysis")
    print("2. Update the import statements in main.py")
    print("3. Update the method calls to match available methods")
    
    # Show current import attempt
    print(f"\n📝 Current imports in main.py:")
    print(f"   from ml_models.price_prediction import PricePredictionModel")
    print(f"   from strategy_engine.strategy_generator import StrategyGenerator")
    
    print(f"\n💡 If the class names are different, update them in main.py")
    
    return results

if __name__ == "__main__":
    main()