"""
CNN Implementation for Image Classification using Fashion-MNIST Dataset
Part A of Deep Learning Assignment - 10 Marks
UNIQUE DATASET: Fashion-MNIST (Clothing Classification)
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import os

# Create directories for saving models and results
os.makedirs('models', exist_ok=True)
os.makedirs('results', exist_ok=True)

class CNNImageClassifier:
    def __init__(self):
        self.model = None
        self.history = None
        self.class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                           'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
        
    def load_and_preprocess_data(self):
        """Load and preprocess Fashion-MNIST dataset"""
        print("Loading Fashion-MNIST dataset...")
        
        # Load Fashion-MNIST dataset
        (x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()
        
        # Normalize pixel values to range [0, 1]
        x_train = x_train.astype('float32') / 255.0
        x_test = x_test.astype('float32') / 255.0
        
        # Reshape for CNN (add channel dimension for grayscale)
        x_train = x_train.reshape(-1, 28, 28, 1)
        x_test = x_test.reshape(-1, 28, 28, 1)
        
        # Convert labels to categorical one-hot encoding
        y_train = keras.utils.to_categorical(y_train, 10)
        y_test = keras.utils.to_categorical(y_test, 10)
        
        print(f"Training data shape: {x_train.shape}")
        print(f"Training labels shape: {y_train.shape}")
        print(f"Test data shape: {x_test.shape}")
        print(f"Test labels shape: {y_test.shape}")
        
        return (x_train, y_train), (x_test, y_test)
    
    def build_cnn_model(self):
        """Build CNN architecture with convolution, pooling, dropout, and dense layers"""
        print("Building CNN model...")
        
        model = keras.Sequential([
            # First Convolutional Block
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Second Convolutional Block
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Third Convolutional Block
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.25),
            
            # Flatten and Dense Layers
            layers.Flatten(),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(10, activation='softmax')  # 10 classes for Fashion-MNIST
        ])
        
        # Compile model with categorical cross-entropy loss and Adam optimizer
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        print("Model compiled successfully!")
        print(model.summary())
        
        return model
    
    def train_model(self, x_train, y_train, x_test, y_test, epochs=10):
        """Train the CNN model"""
        print(f"Training model for {epochs} epochs...")
        
        # Define callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(factor=0.2, patience=2)
        ]
        
        # Train the model
        self.history = self.model.fit(
            x_train, y_train,
            batch_size=32,
            epochs=epochs,
            validation_data=(x_test, y_test),
            callbacks=callbacks,
            verbose=1
        )
        
        # Save the trained model
        self.model.save('models/cnn_model.h5')
        print("Model saved to models/cnn_model.h5")
        
        return self.history
    
    def evaluate_model(self, x_test, y_test):
        """Evaluate model performance and generate visualizations"""
        print("Evaluating model performance...")
        
        # Evaluate on test set
        test_loss, test_accuracy = self.model.evaluate(x_test, y_test, verbose=0)
        print(f"Test Accuracy: {test_accuracy:.4f}")
        print(f"Test Loss: {test_loss:.4f}")
        
        # Generate predictions
        y_pred = self.model.predict(x_test)
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_true_classes = np.argmax(y_test, axis=1)
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(y_true_classes, y_pred_classes, 
                                  target_names=self.class_names))
        
        # Plot training history
        self.plot_training_history()
        
        # Plot confusion matrix
        self.plot_confusion_matrix(y_true_classes, y_pred_classes)
        
        return test_accuracy, test_loss
    
    def plot_training_history(self):
        """Plot training and validation accuracy/loss curves"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Plot accuracy
        ax1.plot(self.history.history['accuracy'], label='Training Accuracy')
        ax1.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True)
        
        # Plot loss
        ax2.plot(self.history.history['loss'], label='Training Loss')
        ax2.plot(self.history.history['val_loss'], label='Validation Loss')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig('results/cnn_training_history.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("Training history plot saved to results/cnn_training_history.png")
    
    def plot_confusion_matrix(self, y_true, y_pred):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names,
                   yticklabels=self.class_names)
        plt.title('Confusion Matrix - CNN Image Classification')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.tight_layout()
        plt.savefig('results/cnn_confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("Confusion matrix plot saved to results/cnn_confusion_matrix.png")

def main():
    """Main function to run CNN image classification"""
    print("=" * 60)
    print("CNN IMAGE CLASSIFICATION - FASHION-MNIST DATASET")
    print("=" * 60)
    
    # Initialize classifier
    cnn_classifier = CNNImageClassifier()
    
    # Load and preprocess data
    (x_train, y_train), (x_test, y_test) = cnn_classifier.load_and_preprocess_data()
    
    # Build model
    model = cnn_classifier.build_cnn_model()
    
    # Train model (reduced epochs for demo)
    history = cnn_classifier.train_model(x_train, y_train, x_test, y_test, epochs=3)
    
    # Evaluate model
    accuracy, loss = cnn_classifier.evaluate_model(x_test, y_test)
    
    print("=" * 60)
    print("CNN TRAINING COMPLETED SUCCESSFULLY!")
    print(f"Final Test Accuracy: {accuracy:.4f}")
    print("=" * 60)

if __name__ == "__main__":
    main()