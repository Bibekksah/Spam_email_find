# Quick Start Guide - Spam Email Classifier

## 🚀 Get Started in 3 Steps

### Step 1: Install Dependencies

**Option A: Using Setup Script (Recommended)**

**Linux/macOS:**
```bash
chmod +x setup.sh
./setup.sh
```

**Windows:**
```bash
setup.bat
```

**Option B: Manual Installation**

```bash
# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

### Step 2: Train the Model

```bash
python train.py
```

**What happens:**
- Loads 50 pre-labeled emails from `data/spam_emails.csv`
- Preprocesses text (tokenization, stopword removal, stemming)
- Applies TF-IDF vectorization
- Trains 4 models: Naive Bayes, Logistic Regression, SVM, Random Forest
- Displays performance metrics for each model
- Saves the best model to `models/` directory
- Generates a performance comparison chart

**Expected Output:**
```
==================================================================
SPAM EMAIL CLASSIFIER - TRAINING PIPELINE
==================================================================

Loading data...
Dataset loaded. Shape: (50, 2)

Preprocessing text...
Splitting data into train and test sets...
Training set size: 40
Test set size: 10

Applying TF-IDF vectorization...
Training models...

======================================================================
MODEL EVALUATION RESULTS
======================================================================

Naive Bayes
--------------------------------------------------
Accuracy:  0.9000
Precision: 0.8889
Recall:    0.8000
F1-Score:  0.8421

[Additional models...]

Best model: Logistic Regression with F1-score: 0.9500
```

---

### Step 3: Make Predictions

**Interactive Mode** - Chat with the classifier:

```bash
python predict.py
```

Example conversation:
```
Enter a message: Click here to win a free iPhone
----
PREDICTION RESULT
----
Prediction: SPAM
Confidence: 95.23%

Enter a message: Let's schedule a meeting tomorrow
----
PREDICTION RESULT
----
Prediction: NOT SPAM
Confidence: 92.15%
```

**Command Line Mode** - Test a single message:

```bash
python predict.py "Click here to claim your free prize"
```

---

## 📊 Understanding the Results

### Metrics Explained

| Metric | What it means | Good value |
|--------|---------------|-----------|
| **Accuracy** | % of correct predictions | > 85% |
| **Precision** | Of predicted spam, how many were actually spam? | > 80% |
| **Recall** | Of actual spam, how many did we catch? | > 80% |
| **F1-Score** | Overall balance of precision & recall | > 0.80 |

### Example Results

```
Logistic Regression
Accuracy:  0.95
Precision: 0.94  ← Of emails we flagged as spam, 94% really were
Recall:    0.93  ← We caught 93% of actual spam emails
F1-Score:  0.93  ← Best overall model
```

---

## 📁 Project Files Explained

| File | Purpose |
|------|---------|
| `train.py` | Main training script - trains all models |
| `predict.py` | Prediction interface - classifies new emails |
| `data/spam_emails.csv` | Training dataset (50 emails) |
| `requirements.txt` | Python package dependencies |
| `config.py` | Configuration parameters |
| `README.md` | Complete documentation |
| `setup.sh` / `setup.bat` | Automated setup scripts |

---

## 🎯 What You'll Learn

✅ **Text Preprocessing**
- Tokenization: breaking text into words
- Stopword removal: removing common words
- Stemming: reducing words to root form

✅ **Feature Engineering**
- TF-IDF: converting text to numbers for ML

✅ **Machine Learning**
- Training classification models
- Comparing different algorithms

✅ **Model Evaluation**
- Accuracy, Precision, Recall, F1-Score
- Understanding model performance

---

## 🔧 Common Tasks

### Use Your Own Dataset

1. Create a CSV file with columns: `message` and `label`
   - `label` = 0 for non-spam, 1 for spam
   
2. Save it to `data/your_dataset.csv`

3. Update `train.py`:
   ```python
   classifier = SpamEmailClassifier(data_path='data/your_dataset.csv')
   ```

### Test Different Models

Models are automatically trained and compared. The best one is saved automatically.

To manually select a model after training, in `predict.py` change:
```python
# Default: Logistic Regression
predictor = SpamPredictor(model_path='models/Logistic_Regression_model.pkl')

# Try Naive Bayes instead:
# predictor = SpamPredictor(model_path='models/Naive_Bayes_model.pkl')
```

---

## ❓ FAQ

**Q: Do I need to train the model first?**
A: Yes, run `python train.py` first to generate the model files.

**Q: Can I use a larger dataset?**
A: Yes! The dataset included has 50 emails. Use a CSV file with more emails for better accuracy.

**Q: What if accuracy is low?**
A: Try a larger dataset, adjust hyperparameters in `train.py`, or try different preprocessing.

**Q: How do I integrate this into my email client?**
A: You can modify `predict.py` to create an API or integrate it as a library.

---

## 📚 Next Steps

1. **Understand the code**: Read comments in `train.py` and `predict.py`
2. **Try different datasets**: Find datasets on Kaggle or UCI ML Repository
3. **Experiment**: Modify parameters and see how accuracy changes
4. **Build a web interface**: Create a Flask/Django app using the trained model
5. **Deploy**: Put your model on a server for real-world use

---

## 🐛 Troubleshooting

| Problem | Solution |
|---------|----------|
| "No such file" error | Run `python train.py` first |
| "Model not found" | Train the model using `python train.py` |
| Low accuracy | Use a larger, more representative dataset |
| Slow training | Reduce `max_features` in `train.py` |

---

## 💡 Tips for Better Results

1. **Expand the dataset** - More examples = better model
2. **Balance classes** - Equal spam and non-spam examples
3. **Clean data** - Remove duplicates and incorrect labels
4. **Try all models** - Compare to find the best one
5. **Tune hyperparameters** - Adjust settings in `train.py`

---

**Happy spam filtering!** 📧✨

For detailed information, see [README.md](README.md)
