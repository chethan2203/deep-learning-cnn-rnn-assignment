"""
RNN Implementation for SMS Spam Detection using SMS Spam Collection Dataset
Part B of Deep Learning Assignment - 10 Marks
UNIQUE DATASET: SMS Spam Collection (Spam vs Ham Classification)
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd
import pickle
import os
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Create directories for saving models and results
os.makedirs('models', exist_ok=True)
os.makedirs('results', exist_ok=True)

class RNNSpamDetector:
    def __init__(self, max_features=10000, max_length=100):
        self.model = None
        self.history = None
        self.max_features = max_features  # Maximum number of words to keep
        self.max_length = max_length      # Maximum sequence length (SMS are shorter)
        self.tokenizer = None
        
    def load_and_preprocess_data(self):
        """Load and preprocess SMS Spam Collection dataset"""
        print("Loading SMS Spam Collection dataset...")
        
        # Try to load processed data first
        try:
            with open('data/sms_spam_processed.pkl', 'rb') as f:
                data = pickle.load(f)
            
            X_train_text = data['X_train']
            X_test_text = data['X_test']
            y_train = data['y_train']
            y_test = data['y_test']
            
            print("✅ Loaded processed SMS data")
            
        except FileNotFoundError:
            print("❌ Processed SMS data not found. Please run download_sms_dataset.py first!")
            print("Or manually download SMS Spam Collection dataset.")
            
            # Fallback: create sample data for demonstration
            print("Creating sample data for demonstration...")
            X_train_text = np.array([
                "Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005",
                "Hey how are you doing today?",
                "WINNER!! As a valued network customer you have been selected",
                "Can you pick up some milk on your way home?",
                "Congratulations ur awarded 500 of CD vouchers or 125gift guaranteed",
                "What time is the meeting tomorrow?"
            ] * 1000)  # Repeat for demo
            
            X_test_text = np.array([
                "Free money! Call now!",
                "See you later",
                "URGENT! You have won a prize",
                "Thanks for the help"
            ] * 500)  # Repeat for demo
            
            y_train = np.array([1, 0, 1, 0, 1, 0] * 1000)  # 1=spam, 0=ham
            y_test = np.array([1, 0, 1, 0] * 500)
        
        print(f"Training samples: {len(X_train_text)}")
        print(f"Test samples: {len(X_test_text)}")
        print(f"Spam ratio in training: {np.mean(y_train):.2f}")
        
        # Tokenize the text data
        print("Tokenizing text data...")
        self.tokenizer = Tokenizer(num_words=self.max_features, oov_token="<OOV>")
        self.tokenizer.fit_on_texts(X_train_text)
        
        # Convert text to sequences
        X_train_seq = self.tokenizer.texts_to_sequences(X_train_text)
        X_test_seq = self.tokenizer.texts_to_sequences(X_test_text)
        
        # Pad sequences to ensure uniform input size
        x_train = pad_sequences(X_train_seq, maxlen=self.max_length, padding='post')
        x_test = pad_sequences(X_test_seq, maxlen=self.max_length, padding='post')
        
        print(f"Vocabulary size: {len(self.tokenizer.word_index)}")
        print(f"Training data shape after padding: {x_train.shape}")
        print(f"Test data shape after padding: {x_test.shape}")
        
        # Display sample messages
        print("\n📝 Sample messages:")
        for i in range(3):
            label = "SPAM" if y_train[i] == 1 else "HAM"
            print(f"[{label}] {X_train_text[i][:80]}...")
        
        return (x_train, y_train), (x_test, y_test)
    
    def build_rnn_model(self):
        """Build RNN architecture with embedding layer and LSTM units for spam detection"""
        print("Building RNN model with LSTM units for spam detection...")
        
        model = keras.Sequential([
            # Embedding layer to convert word indices to dense vectors
            layers.Embedding(
                input_dim=self.max_features,
                output_dim=128,
                input_length=self.max_length
            ),
            
            # Dropout for regularization
            layers.Dropout(0.3),
            
            # First LSTM layer with return sequences for stacking
            layers.LSTM(64, dropout=0.3, recurrent_dropout=0.3, return_sequences=True),
            
            # Second LSTM layer
            layers.LSTM(32, dropout=0.3, recurrent_dropout=0.3),
            
            # Dense layers for classification
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(16, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(1, activation='sigmoid')  # Binary classification (spam/ham)
        ])
        
        # Compile model with binary cross-entropy loss and Adam optimizer
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        print("Model compiled successfully!")
        print(model.summary())
        
        return model
    
    def train_model(self, x_train, y_train, x_test, y_test, epochs=10):
        """Train the RNN model"""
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
        self.model.save('models/rnn_model.h5')
        print("Model saved to models/rnn_model.h5")
        
        return self.history
    
    def evaluate_model(self, x_test, y_test):
        """Evaluate model performance and generate visualizations"""
        print("Evaluating model performance...")
        
        # Evaluate on test set
        test_loss, test_accuracy = self.model.evaluate(x_test, y_test, verbose=0)
        print(f"Test Accuracy: {test_accuracy:.4f}")
        print(f"Test Loss: {test_loss:.4f}")
        
        # Generate predictions
        y_pred_prob = self.model.predict(x_test)
        y_pred = (y_pred_prob > 0.5).astype(int).flatten()
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, 
                                  target_names=['Ham (Not Spam)', 'Spam']))
        
        # Plot training history
        self.plot_training_history()
        
        # Plot confusion matrix
        self.plot_confusion_matrix(y_test, y_pred)
        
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
        plt.savefig('results/rnn_training_history.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("Training history plot saved to results/rnn_training_history.png")
    
    def plot_confusion_matrix(self, y_true, y_pred):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Ham (Not Spam)', 'Spam'],
                   yticklabels=['Ham (Not Spam)', 'Spam'])
        plt.title('Confusion Matrix - RNN SMS Spam Detection')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.tight_layout()
        plt.savefig('results/rnn_confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("Confusion matrix plot saved to results/rnn_confusion_matrix.png")
    
    def predict_sentiment(self, text_sequences):
        """Predict sentiment for new text sequences"""
        if self.model is None:
            raise ValueError("Model not trained yet!")
            
        predictions = self.model.predict(text_sequences)
        return predictions

def main():
    """Main function to run RNN spam detection"""
    print("=" * 60)
    print("RNN SMS SPAM DETECTION - SMS SPAM COLLECTION DATASET")
    print("=" * 60)
    
    # Initialize detector
    rnn_analyzer = RNNSpamDetector()
    
    # Load and preprocess data
    (x_train, y_train), (x_test, y_test) = rnn_analyzer.load_and_preprocess_data()
    
    # Build model
    model = rnn_analyzer.build_rnn_model()
    
    # Train model
    history = rnn_analyzer.train_model(x_train, y_train, x_test, y_test, epochs=10)
    
    # Evaluate model
    accuracy, loss = rnn_analyzer.evaluate_model(x_test, y_test)
    
    print("=" * 60)
    print("RNN SMS SPAM DETECTION COMPLETED SUCCESSFULLY!")
    print(f"Final Test Accuracy: {accuracy:.4f}")
    print("=" * 60)

if __name__ == "__main__":
    main()