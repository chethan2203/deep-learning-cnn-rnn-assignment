"""
Complete setup script for unique datasets:
- Fashion-MNIST (CNN): Built-in TensorFlow dataset
- SMS Spam Collection (RNN): Downloaded from UCI repository
"""

import os
import sys
import subprocess

def check_tensorflow():
    """Check if TensorFlow is installed"""
    try:
        import tensorflow as tf
        print(f"✅ TensorFlow {tf.__version__} is installed")
        return True
    except ImportError:
        print("❌ TensorFlow not found. Installing...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "tensorflow"])
        return True

def check_dependencies():
    """Check and install required dependencies"""
    required_packages = [
        'numpy', 'matplotlib', 'seaborn', 'scikit-learn', 'pandas'
    ]
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"✅ {package} is available")
        except ImportError:
            print(f"❌ {package} not found. Installing...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])

def setup_fashion_mnist():
    """Setup Fashion-MNIST dataset (built-in)"""
    print("\n🔄 Setting up Fashion-MNIST dataset...")
    
    try:
        import tensorflow as tf
        
        # Download Fashion-MNIST (this will cache it locally)
        print("📥 Downloading Fashion-MNIST dataset...")
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
        
        print(f"✅ Fashion-MNIST loaded successfully!")
        print(f"   Training samples: {len(x_train)}")
        print(f"   Test samples: {len(x_test)}")
        print(f"   Image shape: {x_train[0].shape}")
        print(f"   Classes: 10 (clothing items)")
        
        return True
        
    except Exception as e:
        print(f"❌ Error setting up Fashion-MNIST: {e}")
        return False

def setup_sms_spam():
    """Setup SMS Spam Collection dataset"""
    print("\n🔄 Setting up SMS Spam Collection dataset...")
    
    # Run the download script
    try:
        from download_sms_dataset import download_sms_spam_dataset, load_processed_sms_data
        
        # Download and process the dataset
        download_sms_spam_dataset()
        
        # Verify the data
        data = load_processed_sms_data()
        if data:
            print(f"✅ SMS Spam dataset setup successfully!")
            print(f"   Training samples: {len(data['X_train'])}")
            print(f"   Test samples: {len(data['X_test'])}")
            print(f"   Classes: 2 (Ham/Spam)")
            return True
        else:
            return False
            
    except Exception as e:
        print(f"❌ Error setting up SMS Spam dataset: {e}")
        print("📝 Manual setup instructions:")
        print("1. Go to: https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection")
        print("2. Download the dataset")
        print("3. Run: python download_sms_dataset.py")
        return False

def test_models():
    """Test if the models can be imported and run"""
    print("\n🧪 Testing model implementations...")
    
    try:
        # Test CNN import
        from cnn_image_classification import CNNImageClassifier
        cnn = CNNImageClassifier()
        print("✅ CNN model can be imported")
        
        # Test RNN import
        from rnn_sentiment_analysis import RNNSpamDetector
        rnn = RNNSpamDetector()
        print("✅ RNN model can be imported")
        
        return True
        
    except Exception as e:
        print(f"❌ Error testing models: {e}")
        return False

def create_project_structure():
    """Create necessary directories"""
    print("\n📁 Creating project structure...")
    
    directories = ['models', 'results', 'data']
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✅ Created/verified directory: {directory}/")

def main():
    """Main setup function"""
    print("🚀 UNIQUE DATASETS SETUP")
    print("=" * 60)
    print("Setting up Fashion-MNIST + SMS Spam Collection")
    print("=" * 60)
    
    # Create project structure
    create_project_structure()
    
    # Check dependencies
    print("\n📦 Checking dependencies...")
    check_tensorflow()
    check_dependencies()
    
    # Setup datasets
    fashion_ok = setup_fashion_mnist()
    sms_ok = setup_sms_spam()
    
    # Test models
    models_ok = test_models()
    
    # Summary
    print("\n" + "=" * 60)
    print("📋 SETUP SUMMARY")
    print("=" * 60)
    
    print(f"Fashion-MNIST (CNN): {'✅ Ready' if fashion_ok else '❌ Failed'}")
    print(f"SMS Spam (RNN): {'✅ Ready' if sms_ok else '❌ Failed'}")
    print(f"Model imports: {'✅ Working' if models_ok else '❌ Failed'}")
    
    if fashion_ok and sms_ok and models_ok:
        print("\n🎉 SETUP COMPLETED SUCCESSFULLY!")
        print("\n🚀 Next steps:")
        print("1. Run: python cnn_image_classification.py")
        print("2. Run: python rnn_sentiment_analysis.py")
        print("3. Or run both: python run_all_models.py")
        print("\n📊 Your assignment will use UNIQUE datasets:")
        print("   - CNN: Fashion-MNIST (clothing classification)")
        print("   - RNN: SMS Spam Collection (spam detection)")
    else:
        print("\n⚠️  Some issues occurred. Please check the errors above.")
    
    print("=" * 60)

if __name__ == "__main__":
    main()