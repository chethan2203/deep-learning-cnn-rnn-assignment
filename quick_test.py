"""
Quick test to verify both unique datasets work
"""

def test_fashion_mnist():
    """Test Fashion-MNIST loading"""
    print("🧪 Testing Fashion-MNIST...")
    
    try:
        import tensorflow as tf
        
        # Load Fashion-MNIST
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
        
        print(f"✅ Fashion-MNIST loaded successfully!")
        print(f"   Training: {x_train.shape}, Labels: {y_train.shape}")
        print(f"   Test: {x_test.shape}, Labels: {y_test.shape}")
        print(f"   Sample classes: {set(y_train[:10])}")
        
        return True
        
    except Exception as e:
        print(f"❌ Fashion-MNIST test failed: {e}")
        return False

def test_sms_spam():
    """Test SMS Spam dataset loading"""
    print("\n🧪 Testing SMS Spam Collection...")
    
    try:
        import pickle
        import os
        
        # Check if processed data exists
        if os.path.exists('data/sms_spam_processed.pkl'):
            with open('data/sms_spam_processed.pkl', 'rb') as f:
                data = pickle.load(f)
            
            print(f"✅ SMS Spam data loaded successfully!")
            print(f"   Training: {len(data['X_train'])} messages")
            print(f"   Test: {len(data['X_test'])} messages")
            print(f"   Classes: {list(data['label_encoder'].classes_)}")
            
            # Show sample
            sample_msg = data['X_train'][0][:50]
            sample_label = "SPAM" if data['y_train'][0] == 1 else "HAM"
            print(f"   Sample: [{sample_label}] {sample_msg}...")
            
            return True
        else:
            print("⚠️  SMS data not found. Run: python download_sms_dataset.py")
            return False
            
    except Exception as e:
        print(f"❌ SMS Spam test failed: {e}")
        return False

def test_model_imports():
    """Test if models can be imported"""
    print("\n🧪 Testing model imports...")
    
    try:
        from cnn_image_classification import CNNImageClassifier
        from rnn_sentiment_analysis import RNNSpamDetector
        
        print("✅ Both models imported successfully!")
        
        # Test basic initialization
        cnn = CNNImageClassifier()
        rnn = RNNSpamDetector()
        
        print("✅ Models can be initialized!")
        return True
        
    except Exception as e:
        print(f"❌ Model import test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🚀 QUICK DATASET & MODEL TEST")
    print("=" * 50)
    
    # Run tests
    fashion_ok = test_fashion_mnist()
    sms_ok = test_sms_spam()
    models_ok = test_model_imports()
    
    # Summary
    print("\n" + "=" * 50)
    print("📋 TEST RESULTS")
    print("=" * 50)
    
    print(f"Fashion-MNIST: {'✅ PASS' if fashion_ok else '❌ FAIL'}")
    print(f"SMS Spam: {'✅ PASS' if sms_ok else '❌ FAIL'}")
    print(f"Model Imports: {'✅ PASS' if models_ok else '❌ FAIL'}")
    
    if fashion_ok and sms_ok and models_ok:
        print("\n🎉 ALL TESTS PASSED!")
        print("🚀 Ready to run your unique deep learning models!")
        print("\nNext steps:")
        print("1. python cnn_image_classification.py")
        print("2. python rnn_sentiment_analysis.py")
    else:
        print("\n⚠️  Some tests failed. Run setup first:")
        print("python setup_unique_datasets.py")
    
    print("=" * 50)

if __name__ == "__main__":
    main()