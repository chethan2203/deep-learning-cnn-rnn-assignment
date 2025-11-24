"""
Examples of how to use unique datasets for your assignment
Choose any of these to make your project stand out!
"""

import tensorflow as tf
from tensorflow import keras
import numpy as np

# ============================================================================
# UNIQUE CNN DATASETS
# ============================================================================

def load_fashion_mnist():
    """Fashion-MNIST: Clothing classification (10 classes)"""
    print("Loading Fashion-MNIST dataset...")
    
    (x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()
    
    # Normalize and reshape for CNN
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    
    # Add channel dimension (grayscale)
    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test = x_test.reshape(-1, 28, 28, 1)
    
    # Convert to categorical
    y_train = keras.utils.to_categorical(y_train, 10)
    y_test = keras.utils.to_categorical(y_test, 10)
    
    class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                   'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
    
    return (x_train, y_train), (x_test, y_test), class_names

def load_mnist_digits():
    """MNIST: Handwritten digit classification (10 classes)"""
    print("Loading MNIST dataset...")
    
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    
    # Normalize and reshape
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test = x_test.reshape(-1, 28, 28, 1)
    
    # Convert to categorical
    y_train = keras.utils.to_categorical(y_train, 10)
    y_test = keras.utils.to_categorical(y_test, 10)
    
    class_names = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
    
    return (x_train, y_train), (x_test, y_test), class_names

def build_cnn_for_grayscale():
    """CNN model for 28x28 grayscale images (Fashion-MNIST, MNIST)"""
    model = keras.Sequential([
        # First Conv Block
        keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        keras.layers.BatchNormalization(),
        keras.layers.Conv2D(32, (3, 3), activation='relu'),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Dropout(0.25),
        
        # Second Conv Block
        keras.layers.Conv2D(64, (3, 3), activation='relu'),
        keras.layers.BatchNormalization(),
        keras.layers.Conv2D(64, (3, 3), activation='relu'),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Dropout(0.25),
        
        # Dense layers
        keras.layers.Flatten(),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.5),
        keras.layers.Dense(10, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

# ============================================================================
# UNIQUE RNN DATASETS
# ============================================================================

def load_reuters_news():
    """Reuters: News topic classification (46 classes)"""
    print("Loading Reuters dataset...")
    
    max_features = 10000
    (x_train, y_train), (x_test, y_test) = keras.datasets.reuters.load_data(
        num_words=max_features
    )
    
    # Pad sequences
    max_length = 500
    x_train = keras.preprocessing.sequence.pad_sequences(x_train, maxlen=max_length)
    x_test = keras.preprocessing.sequence.pad_sequences(x_test, maxlen=max_length)
    
    # Convert to categorical (46 news topics)
    num_classes = np.max(y_train) + 1
    y_train = keras.utils.to_categorical(y_train, num_classes)
    y_test = keras.utils.to_categorical(y_test, num_classes)
    
    return (x_train, y_train), (x_test, y_test), max_features, max_length, num_classes

def build_rnn_for_multiclass(max_features, max_length, num_classes):
    """RNN model for multi-class classification (Reuters)"""
    model = keras.Sequential([
        keras.layers.Embedding(max_features, 128, input_length=max_length),
        keras.layers.Dropout(0.2),
        keras.layers.LSTM(64, dropout=0.2, recurrent_dropout=0.2, return_sequences=True),
        keras.layers.LSTM(32, dropout=0.2, recurrent_dropout=0.2),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dropout(0.5),
        keras.layers.Dense(num_classes, activation='softmax')  # Multi-class
    ])
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',  # Multi-class
        metrics=['accuracy']
    )
    
    return model

# ============================================================================
# KAGGLE DATASET LOADING EXAMPLE
# ============================================================================

def load_kaggle_dataset_example():
    """
    Example of how to load a Kaggle dataset
    
    Steps:
    1. Download dataset from Kaggle
    2. Extract to 'data/' folder
    3. Load using pandas/tensorflow
    """
    
    # Example for image dataset
    import os
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    
    # Assuming you downloaded and extracted to 'data/intel-image-classification/'
    data_dir = 'data/intel-image-classification'
    
    if os.path.exists(data_dir):
        # Create data generators
        datagen = ImageDataGenerator(
            rescale=1./255,
            validation_split=0.2
        )
        
        # Training data
        train_generator = datagen.flow_from_directory(
            os.path.join(data_dir, 'seg_train'),
            target_size=(150, 150),
            batch_size=32,
            class_mode='categorical',
            subset='training'
        )
        
        # Validation data
        val_generator = datagen.flow_from_directory(
            os.path.join(data_dir, 'seg_train'),
            target_size=(150, 150),
            batch_size=32,
            class_mode='categorical',
            subset='validation'
        )
        
        return train_generator, val_generator
    else:
        print("Dataset not found. Please download from Kaggle first.")
        return None, None

# ============================================================================
# TENSORFLOW DATASETS EXAMPLE
# ============================================================================

def load_tensorflow_dataset_example():
    """
    Example using TensorFlow Datasets
    Install: pip install tensorflow-datasets
    """
    try:
        import tensorflow_datasets as tfds
        
        # Load a unique dataset
        (ds_train, ds_test), ds_info = tfds.load(
            'cats_vs_dogs',
            split=['train[:80%]', 'train[80%:]'],
            shuffle_files=True,
            as_supervised=True,
            with_info=True,
        )
        
        def preprocess(image, label):
            image = tf.cast(image, tf.float32) / 255.0
            image = tf.image.resize(image, [128, 128])
            return image, label
        
        ds_train = ds_train.map(preprocess).batch(32)
        ds_test = ds_test.map(preprocess).batch(32)
        
        return ds_train, ds_test, ds_info
        
    except ImportError:
        print("tensorflow-datasets not installed. Run: pip install tensorflow-datasets")
        return None, None, None

# ============================================================================
# USAGE EXAMPLES
# ============================================================================

def example_fashion_mnist_cnn():
    """Complete example with Fashion-MNIST"""
    # Load data
    (x_train, y_train), (x_test, y_test), class_names = load_fashion_mnist()
    
    # Build model
    model = build_cnn_for_grayscale()
    
    # Train
    history = model.fit(
        x_train, y_train,
        batch_size=32,
        epochs=10,
        validation_data=(x_test, y_test),
        verbose=1
    )
    
    # Evaluate
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Fashion-MNIST Test Accuracy: {test_accuracy:.4f}")
    
    return model, history

def example_reuters_rnn():
    """Complete example with Reuters news classification"""
    # Load data
    (x_train, y_train), (x_test, y_test), max_features, max_length, num_classes = load_reuters_news()
    
    # Build model
    model = build_rnn_for_multiclass(max_features, max_length, num_classes)
    
    # Train
    history = model.fit(
        x_train, y_train,
        batch_size=32,
        epochs=10,
        validation_data=(x_test, y_test),
        verbose=1
    )
    
    # Evaluate
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Reuters Test Accuracy: {test_accuracy:.4f}")
    
    return model, history

if __name__ == "__main__":
    print("🎯 UNIQUE DATASET OPTIONS FOR YOUR ASSIGNMENT")
    print("=" * 60)
    print("1. Fashion-MNIST (Clothing classification)")
    print("2. MNIST Digits (Handwritten digits)")
    print("3. Reuters News (News topic classification)")
    print("4. Kaggle datasets (Custom download)")
    print("5. TensorFlow Datasets (Various options)")
    print("=" * 60)
    
    # Uncomment to test:
    # example_fashion_mnist_cnn()
    # example_reuters_rnn()