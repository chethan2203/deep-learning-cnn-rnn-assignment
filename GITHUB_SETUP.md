# GitHub Setup Guide

## Steps to Submit Your Assignment

### 1. Initialize Git Repository
```bash
git init
git add .
git commit -m "Initial commit: Deep Learning Assignment - CNN and RNN implementation"
```

### 2. Create GitHub Repository
1. Go to [GitHub.com](https://github.com)
2. Click "New Repository"
3. Name it: `deep-learning-cnn-rnn-assignment`
4. Make it public
5. Don't initialize with README (we already have one)

### 3. Connect Local Repository to GitHub
```bash
git remote add origin https://github.com/YOUR_USERNAME/deep-learning-cnn-rnn-assignment.git
git branch -M main
git push -u origin main
```

### 4. Upload to Google Colab
1. Upload `Deep_Learning_Assignment.ipynb` to Google Colab
2. Run all cells
3. Download as PDF: File → Print → Save as PDF

### 5. Final Submission
- **GitHub Link**: `https://github.com/YOUR_USERNAME/deep-learning-cnn-rnn-assignment`
- **Colab PDF**: Download and submit the notebook PDF

## Repository Structure
Your GitHub repository should contain:
```
├── README.md                           # Project documentation
├── requirements.txt                    # Python dependencies
├── cnn_image_classification.py         # CNN implementation
├── rnn_sentiment_analysis.py          # RNN implementation
├── run_all_models.py                  # Script to run both models
├── test_setup.py                      # Environment test script
├── Deep_Learning_Assignment.ipynb     # Jupyter notebook for Colab
├── GITHUB_SETUP.md                   # This file
├── models/                            # Saved model files (after training)
│   ├── cnn_model.h5
│   └── rnn_model.h5
└── results/                           # Generated plots and results
    ├── cnn_training_history.png
    ├── cnn_confusion_matrix.png
    ├── rnn_training_history.png
    └── rnn_confusion_matrix.png
```

## Important Notes
- Make sure all files are committed and pushed to GitHub
- The repository should be public for submission
- Include both the Python scripts and Jupyter notebook
- Generated plots and model files will be created after running the code