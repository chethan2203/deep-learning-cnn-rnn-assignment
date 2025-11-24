"""
Main script to run both CNN and RNN models
Complete Deep Learning Assignment Implementation
"""

import sys
import time
from cnn_image_classification import main as run_cnn
from rnn_sentiment_analysis import main as run_rnn

def main():
    """Run both CNN and RNN implementations"""
    print("🚀 DEEP LEARNING MODELS IMPLEMENTATION")
    print("=" * 80)
    print("CNN: Fashion-MNIST (Clothing Classification)")
    print("RNN: SMS Spam Collection (Spam Detection)")
    print("=" * 80)
    
    start_time = time.time()
    
    try:
        # Run CNN Implementation
        print("\n🔥 STARTING CNN IMPLEMENTATION...")
        run_cnn()
        
        print("\n" + "="*80)
        print("✅ CNN IMPLEMENTATION COMPLETED!")
        print("="*80)
        
        # Run RNN Implementation
        print("\n🔥 STARTING RNN IMPLEMENTATION...")
        run_rnn()
        
        print("\n" + "="*80)
        print("✅ RNN IMPLEMENTATION COMPLETED!")
        print("="*80)
        
        # Summary
        end_time = time.time()
        total_time = end_time - start_time
        
        print(f"\n🎉 ALL MODELS COMPLETED SUCCESSFULLY!")
        print(f"⏱️  Total execution time: {total_time/60:.2f} minutes")
        print("\n📁 Generated Files:")
        print("   - models/cnn_model.h5")
        print("   - models/rnn_model.h5")
        print("   - results/cnn_training_history.png")
        print("   - results/cnn_confusion_matrix.png")
        print("   - results/rnn_training_history.png")
        print("   - results/rnn_confusion_matrix.png")
        
    except Exception as e:
        print(f"❌ Error occurred: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()