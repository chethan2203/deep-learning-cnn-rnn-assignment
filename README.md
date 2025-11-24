# Deep Learning Models Implementation - UNIQUE DATASETS

This project implements two deep learning models using TensorFlow/Keras with **unique datasets** to stand out:

## Part A: Convolutional Neural Network (CNN) - Fashion Classification
- **Dataset**: Fashion-MNIST (28x28 grayscale clothing images, 10 classes)
- **Architecture**: CNN with convolution, pooling, dropout, and dense layers
- **Task**: Multi-class clothing classification (T-shirt, Trouser, Dress, etc.)
- **Uniqueness**: More interesting than standard CIFAR-10

## Part B: Recurrent Neural Network (RNN) - SMS Spam Detection
- **Dataset**: SMS Spam Collection (5,574 SMS messages)
- **Architecture**: RNN with embedding layer and LSTM units
- **Task**: Binary spam detection (Ham vs Spam)
- **Uniqueness**: Real-world application, different from IMDb sentiment

## Project Structure
```
├── README.md
├── requirements.txt
├── cnn_image_classification.py
├── rnn_sentiment_analysis.py
├── models/
│   ├── cnn_model.h5
│   └── rnn_model.h5
└── results/
    ├── cnn_training_history.png
    ├── cnn_confusion_matrix.png
    ├── rnn_training_history.png
    └── rnn_confusion_matrix.png
```

## Quick Setup
```bash
# Complete setup (installs dependencies + downloads datasets)
python setup_unique_datasets.py

# Or manual installation:
pip install -r requirements.txt
python download_sms_dataset.py
```

## Usage
```bash
# Test environment
python test_setup.py

# Run CNN model (Fashion-MNIST)
python cnn_image_classification.py

# Run RNN model (SMS Spam Detection)
python rnn_sentiment_analysis.py

# Run both models
python run_all_models.py
```

## Why These Datasets Are Unique

### Fashion-MNIST vs CIFAR-10
- ✅ **More practical**: Clothing classification has real-world applications
- ✅ **Cleaner data**: Better image quality than CIFAR-10
- ✅ **Unique choice**: Most students use CIFAR-10 or basic MNIST

### SMS Spam vs IMDb Reviews
- ✅ **Real-world problem**: Spam detection is actively used in industry
- ✅ **Different text type**: Short messages vs long movie reviews
- ✅ **Practical application**: Everyone deals with spam messages

## Results
Both models achieve competitive performance with detailed analysis:
- Training/validation curves
- Confusion matrices
- Classification reports
- Model architecture summaries