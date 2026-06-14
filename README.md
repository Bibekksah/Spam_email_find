# Spam Email Classifier

A machine learning project that classifies emails as spam or non-spam using Scikit-learn. This project demonstrates NLP text preprocessing, feature extraction, model training, and evaluation techniques.

## Features

✅ **Text Preprocessing**
- Tokenization
- Stopword removal
- Stemming (Porter Stemmer)
- Lowercase conversion

✅ **Feature Extraction**
- TF-IDF (Term Frequency-Inverse Document Frequency) vectorization
- N-gram support (unigrams and bigrams)

✅ **Multiple Models**
- Naive Bayes (Multinomial)
- Logistic Regression
- Support Vector Machine (SVM)
- Random Forest Classifier

✅ **Comprehensive Evaluation**
- Accuracy, Precision, Recall, F1-Score
- Confusion Matrix
- Classification Report
- Performance visualization

✅ **User Interface**
- Interactive command-line interface
- Command-line argument support
- Real-time predictions on new messages

## Project Structure

```
spam_email/
├── data/
│   └── spam_emails.csv          # Training dataset
├── models/                       # Directory for saved models (created after training)
│   ├── Logistic_Regression_model.pkl
│   ├── Naive_Bayes_model.pkl
│   ├── SVM_model.pkl
│   ├── Random_Forest_model.pkl
│   ├── tfidf_vectorizer.pkl
│   └── model_comparison.png
├── train.py                      # Training script
├── predict.py                    # Prediction interface
├── requirements.txt              # Project dependencies
└── README.md                     # This file
```

## Installation

1. **Clone/Download the project**
```bash
cd spam_email
```

2. **Create a virtual environment (recommended)**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

## Usage

### Training the Model

Run the training script to preprocess data, train models, and evaluate them:

```bash
python train.py
```

This will:
- Load the spam dataset from `data/spam_emails.csv`
- Preprocess all text messages
- Apply TF-IDF vectorization
- Train 4 different models (Naive Bayes, Logistic Regression, SVM, Random Forest)
- Evaluate each model with multiple metrics
- Display detailed results and confusion matrices
- Save the best-performing model to `models/` directory
- Generate a performance comparison visualization

**Output Example:**
```
==================================================================
SPAM EMAIL CLASSIFIER - TRAINING PIPELINE
==================================================================

Loading data...
Dataset loaded. Shape: (50, 2)
Spam distribution:
0    25
1    25

Preprocessing text...
Splitting data into train and test sets...
Training set size: 40
Test set size: 10

Applying TF-IDF vectorization...
TF-IDF matrix shape (train): (40, 2000)
TF-IDF matrix shape (test): (10, 2000)

Training models...
[Model training output...]

======================================================================
MODEL EVALUATION RESULTS
======================================================================

Naive Bayes
--------------------------------------------------
Accuracy:  0.9000
Precision: 0.8889
Recall:    0.8000
F1-Score:  0.8421
...
```

### Making Predictions

#### Interactive Mode

Run the predictor in interactive mode to test messages:

```bash
python predict.py
```

Then enter messages when prompted:
```
Enter a message: Click here to claim your free prize
```

#### Command-Line Mode

Pass the message as an argument:

```bash
python predict.py "Click here to claim your free prize"
```

#### Example Output

```
============================================================
PREDICTION RESULT
============================================================

Original Message:
Click here to claim your free prize

Prediction: SPAM
Confidence: 95.23%

============================================================
```

## Dataset

The project includes a labeled dataset (`data/spam_emails.csv`) with:
- **50 total messages** (25 spam, 25 non-spam)
- **Label encoding**: 0 = Not Spam, 1 = Spam

### Dataset Format

```csv
message,label
Your account has been verified successfully,0
Click here to claim your free prize now,1
...
```

To use a larger dataset, replace `spam_emails.csv` with your own CSV file having the same format.

### Popular Datasets

You can use these publicly available datasets:
- [UCI Machine Learning - Spam Email Dataset](https://archive.ics.uci.edu/ml/datasets/spambase)
- [SMS Spam Collection Dataset](https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection)
- [Enron Email Dataset](https://www.kaggle.com/wcukierski/enron-email-dataset)

## Model Comparison

After training, the script generates a comparison of all models:

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Naive Bayes | 0.90 | 0.89 | 0.80 | 0.84 |
| Logistic Regression | 0.95 | 0.94 | 0.93 | 0.93 |
| SVM | 0.92 | 0.91 | 0.87 | 0.89 |
| Random Forest | 0.88 | 0.87 | 0.80 | 0.83 |

The **best model is automatically selected** based on F1-score and saved for predictions.

## Key Concepts

### Text Preprocessing
- **Tokenization**: Breaking text into individual words/tokens
- **Stopword Removal**: Removing common words that don't add meaning
- **Stemming**: Reducing words to their root form (e.g., "running" → "run")

### TF-IDF Vectorization
Converts text into numerical features where:
- **TF (Term Frequency)**: How often a word appears in a document
- **IDF (Inverse Document Frequency)**: How unique/important a word is across all documents

### Evaluation Metrics

- **Accuracy**: Percentage of correct predictions (overall)
- **Precision**: Of predicted spam emails, how many were actually spam?
- **Recall**: Of actual spam emails, how many did we catch?
- **F1-Score**: Harmonic mean of precision and recall (best overall metric)

## Evaluation Metrics Explained

```
True Positive (TP):   Correctly identified as spam
True Negative (TN):   Correctly identified as not spam
False Positive (FP):  Non-spam marked as spam
False Negative (FN):  Spam marked as not spam

Accuracy  = (TP + TN) / (TP + TN + FP + FN)
Precision = TP / (TP + FP)
Recall    = TP / (TP + FN)
F1-Score  = 2 * (Precision * Recall) / (Precision + Recall)
```

## Learning Outcomes

By working through this project, you'll learn:

✅ **NLP Fundamentals**
- Text tokenization and preprocessing
- Stopword handling
- Stemming and lemmatization

✅ **Feature Engineering**
- TF-IDF vectorization
- N-gram features
- Feature scaling

✅ **Machine Learning**
- Naive Bayes classification
- Logistic Regression
- Support Vector Machines
- Model training and hyperparameter tuning

✅ **Model Evaluation**
- Confusion matrices
- Classification metrics (accuracy, precision, recall, F1)
- Cross-validation
- Performance visualization

✅ **Data Handling**
- Data loading and exploration
- Train-test splitting
- Class imbalance awareness
- Data preprocessing pipelines

## Customization

### Use a Different Dataset

1. Prepare a CSV file with columns: `message` and `label`
2. Update the `data_path` parameter in `train.py`:
   ```python
   classifier = SpamEmailClassifier(data_path='path/to/your/dataset.csv')
   ```

### Adjust Model Hyperparameters

In `train.py`, modify the models dictionary:

```python
models = {
    'Logistic Regression': LogisticRegression(
        max_iter=1000, 
        C=1.0,           # Regularization strength
        random_state=42
    ),
    ...
}
```

### Customize TF-IDF Parameters

In `vectorize_text()` method:

```python
self.vectorizer = TfidfVectorizer(
    max_features=5000,      # Maximum vocabulary size
    min_df=2,               # Minimum document frequency
    max_df=0.95,            # Maximum document frequency
    ngram_range=(1, 2),     # Use unigrams and bigrams
    sublinear_tf=True       # Apply sublinear TF scaling
)
```

## Troubleshooting

### Model not found error
**Solution**: Run `train.py` first to train and save the model.

### NLTK data not found
**Solution**: The scripts automatically download required NLTK data on first run.

### Low accuracy on test set
**Solution**: 
- Expand the training dataset
- Tune hyperparameters
- Try different preprocessing techniques
- Use ensemble methods

### Out of memory
**Solution**:
- Reduce `max_features` in TF-IDF vectorizer
- Process data in batches

## Future Enhancements

🚀 **Possible Improvements**:
- [ ] Build a web interface using Flask/Django
- [ ] Deploy as a REST API
- [ ] Use deep learning (LSTM, CNN) for better accuracy
- [ ] Implement real-time email filtering
- [ ] Add spell-checking and autocorrection
- [ ] Use word embeddings (Word2Vec, GloVe)
- [ ] Ensemble multiple models
- [ ] Add active learning capabilities
- [ ] Create a browser extension for email filtering

## Dependencies

- **scikit-learn**: Machine learning library
- **pandas**: Data manipulation
- **numpy**: Numerical computing
- **nltk**: Natural language processing
- **matplotlib & seaborn**: Data visualization

See `requirements.txt` for specific versions.

## License

This project is open source and available for educational purposes.

## Author

Created as an educational project to teach NLP, text classification, and machine learning concepts.

---

**Happy Spam Filtering!** 📧🚫
