"""
Test script to verify TensorFlow installation and GPU availability
"""

import sys

def test_tensorflow():
    """Test TensorFlow installation"""
    try:
        import tensorflow as tf
        print(f"✅ TensorFlow version: {tf.__version__}")
        
        # Check GPU availability
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print(f"✅ GPU Available: {len(gpus)} GPU(s) detected")
            for i, gpu in enumerate(gpus):
                print(f"   GPU {i}: {gpu}")
        else:
            print("⚠️  No GPU detected - will use CPU")
        
        # Test basic operations
        print("🧪 Testing basic TensorFlow operations...")
        a = tf.constant([1, 2, 3])
        b = tf.constant([4, 5, 6])
        c = tf.add(a, b)
        print(f"   Test computation: {a.numpy()} + {b.numpy()} = {c.numpy()}")
        
        return True
        
    except ImportError as e:
        print(f"❌ TensorFlow not installed: {e}")
        return False
    except Exception as e:
        print(f"❌ TensorFlow test failed: {e}")
        return False

def test_other_packages():
    """Test other required packages"""
    packages = {
        'numpy': 'numpy',
        'matplotlib': 'matplotlib.pyplot',
        'seaborn': 'seaborn',
        'sklearn': 'sklearn.metrics'
    }
    
    results = {}
    for name, import_path in packages.items():
        try:
            __import__(import_path)
            print(f"✅ {name}: OK")
            results[name] = True
        except ImportError:
            print(f"❌ {name}: Not installed")
            results[name] = False
    
    return all(results.values())

def main():
    """Main test function"""
    print("🔍 TESTING DEEP LEARNING ENVIRONMENT SETUP")
    print("=" * 50)
    
    # Test TensorFlow
    tf_ok = test_tensorflow()
    
    print("\n" + "=" * 50)
    print("🔍 TESTING OTHER PACKAGES")
    print("=" * 50)
    
    # Test other packages
    packages_ok = test_other_packages()
    
    print("\n" + "=" * 50)
    print("📋 SUMMARY")
    print("=" * 50)
    
    if tf_ok and packages_ok:
        print("✅ All tests passed! Environment is ready for deep learning.")
        print("🚀 You can now run the CNN and RNN implementations.")
    else:
        print("❌ Some tests failed. Please install missing packages:")
        print("   pip install tensorflow numpy matplotlib seaborn scikit-learn pandas")
    
    print("=" * 50)

if __name__ == "__main__":
    main()