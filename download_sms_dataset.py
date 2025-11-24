"""
Script to download and prepare SMS Spam Collection dataset
"""

import pandas as pd
import numpy as np
import urllib.request
import zipfile
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle

def download_sms_spam_dataset():
    """Download SMS Spam Collection dataset from UCI repository"""
    
    print("📥 Downloading SMS Spam Collection dataset...")
    
    # Create data directory
    os.makedirs('data', exist_ok=True)
    
    # Download URL
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
    zip_path = "data/smsspamcollection.zip"
    
    try:
        # Download the dataset
        urllib.request.urlretrieve(url, zip_path)
        print("✅ Dataset downloaded successfully!")
        
        # Extract the zip file
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall('data/')
        
        print("✅ Dataset extracted successfully!")
        
        # Load and process the data
        process_sms_data()
        
    except Exception as e:
        print(f"❌ Error downloading dataset: {e}")
        print("📝 Manual download instructions:")
        print("1. Go to: https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection")
        print("2. Download 'SMSSpamCollection' file")
        print("3. Place it in 'data/' folder")
        print("4. Run this script again")

def process_sms_data():
    """Process the SMS spam dataset"""
    
    print("🔄 Processing SMS data...")
    
    try:
        # Read the dataset
        data_path = "data/SMSSpamCollection"
        
        # Read with tab separator
        df = pd.read_csv(data_path, sep='\t', header=None, names=['label', 'message'])
        
        print(f"📊 Dataset loaded: {len(df)} messages")
        print(f"📊 Spam messages: {sum(df['label'] == 'spam')}")
        print(f"📊 Ham messages: {sum(df['label'] == 'ham')}")
        
        # Encode labels (ham=0, spam=1)
        label_encoder = LabelEncoder()
        df['label_encoded'] = label_encoder.fit_transform(df['label'])
        
        # Split into train/test
        X_train, X_test, y_train, y_test = train_test_split(
            df['message'].values,
            df['label_encoded'].values,
            test_size=0.2,
            random_state=42,
            stratify=df['label_encoded']
        )
        
        # Save processed data
        data_dict = {
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test,
            'label_encoder': label_encoder
        }
        
        with open('data/sms_spam_processed.pkl', 'wb') as f:
            pickle.dump(data_dict, f)
        
        print("✅ Data processed and saved to 'data/sms_spam_processed.pkl'")
        
        # Display sample data
        print("\n📝 Sample messages:")
        for i in range(3):
            label = "SPAM" if y_train[i] == 1 else "HAM"
            print(f"[{label}] {X_train[i][:100]}...")
        
        return True
        
    except FileNotFoundError:
        print("❌ SMSSpamCollection file not found in data/ folder")
        return False
    except Exception as e:
        print(f"❌ Error processing data: {e}")
        return False

def load_processed_sms_data():
    """Load the processed SMS data"""
    
    try:
        with open('data/sms_spam_processed.pkl', 'rb') as f:
            data = pickle.load(f)
        
        print("✅ Processed SMS data loaded successfully!")
        return data
        
    except FileNotFoundError:
        print("❌ Processed data not found. Run download_sms_spam_dataset() first.")
        return None

if __name__ == "__main__":
    print("🚀 SMS SPAM DATASET SETUP")
    print("=" * 50)
    
    # Download and process dataset
    download_sms_spam_dataset()
    
    # Test loading
    data = load_processed_sms_data()
    if data:
        print(f"\n📊 Final dataset info:")
        print(f"   Training samples: {len(data['X_train'])}")
        print(f"   Test samples: {len(data['X_test'])}")
        print(f"   Classes: {list(data['label_encoder'].classes_)}")
    
    print("=" * 50)
    print("✅ Setup complete! You can now use SMS spam dataset in your RNN model.")