# 🎯 Dataset Modification Guide

## Quick Swaps to Make Your Assignment Unique

### Option 1: Fashion-MNIST (Easiest Swap)

**In `cnn_image_classification.py`, replace the data loading section:**

```python
# OLD (CIFAR-10):
(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
self.class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']

# NEW (Fashion-MNIST):
(x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()
self.class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                   'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

# Also change input shape in model:
# OLD: input_shape=(32, 32, 3)
# NEW: input_shape=(28, 28, 1)

# And reshape data:
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)
```

### Option 2: Reuters News (RNN Swap)

**In `rnn_sentiment_analysis.py`, replace the data loading:**

```python
# OLD (IMDb):
(x_train, y_train), (x_test, y_test) = keras.datasets.imdb.load_data(num_words=self.max_features)

# NEW (Reuters):
(x_train, y_train), (x_test, y_test) = keras.datasets.reuters.load_data(num_words=self.max_features)

# Change output layer:
# OLD: layers.Dense(1, activation='sigmoid')  # Binary
# NEW: layers.Dense(46, activation='softmax')  # 46 news topics

# Change loss function:
# OLD: loss='binary_crossentropy'
# NEW: loss='categorical_crossentropy'

# Convert labels:
y_train = keras.utils.to_categorical(y_train, 46)
y_test = keras.utils.to_categorical(y_test, 46)
```

## 🔥 Recommended Unique Combinations

### Combination 1: Fashion + Reuters
- **CNN**: Fashion-MNIST (clothing classification)
- **RNN**: Reuters (news topic classification)
- **Uniqueness**: High - rarely used together

### Combination 2: MNIST + Amazon Reviews
- **CNN**: MNIST digits
- **RNN**: Amazon product reviews (if available)
- **Uniqueness**: Medium-High

### Combination 3: Custom Kaggle Datasets
- **CNN**: Intel Image Classification (6 classes)
- **RNN**: SMS Spam Detection
- **Uniqueness**: Very High

## 📥 Kaggle Dataset Setup

### 1. Download Intel Image Classification
```bash
# Go to: https://www.kaggle.com/puneet6060/intel-image-classification
# Download and extract to: data/intel-image-classification/
```

### 2. Modify CNN code for custom dataset:
```python
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def load_intel_images():
    datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)
    
    train_generator = datagen.flow_from_directory(
        'data/intel-image-classification/seg_train',
        target_size=(150, 150),
        batch_size=32,
        class_mode='categorical',
        subset='training'
    )
    
    val_generator = datagen.flow_from_directory(
        'data/intel-image-classification/seg_train',
        target_size=(150, 150),
        batch_size=32,
        class_mode='categorical',
        subset='validation'
    )
    
    return train_generator, val_generator
```

## 🚀 Quick Implementation Steps

### Step 1: Choose Your Combination
Pick one of these unique combinations:
- Fashion-MNIST + Reuters
- MNIST + Custom text dataset
- Kaggle image + Kaggle text

### Step 2: Modify Existing Code
Use the code snippets above to modify your existing files.

### Step 3: Update Documentation
Change the README.md to reflect your unique datasets:
```markdown
## Datasets Used
- **CNN**: Fashion-MNIST (28x28 grayscale clothing images, 10 classes)
- **RNN**: Reuters News (News topic classification, 46 classes)
```

### Step 4: Test Your Changes
```bash
python test_setup.py
python cnn_image_classification.py
python rnn_sentiment_analysis.py
```

## 💡 Pro Tips

1. **Fashion-MNIST**: Most unique while staying simple
2. **Reuters**: Multi-class makes it more challenging than binary IMDb
3. **Document your choice**: Explain why you chose these datasets
4. **Compare performance**: Mention how your results compare to standard benchmarks

## 🎯 Scoring Advantage

Using unique datasets shows:
- **Initiative**: You went beyond the basic requirements
- **Understanding**: You can adapt code to different data types
- **Professionalism**: Real-world projects use diverse datasets
- **Originality**: Your submission stands out from others

Choose Fashion-MNIST + Reuters for the best balance of uniqueness and simplicity!