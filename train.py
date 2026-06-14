"""
Spam Email Classifier using Scikit-learn
This script trains and evaluates multiple machine learning models to classify emails as spam or not spam.
"""

import pandas as pd
import numpy as np
import pickle
import os
from pathlib import Path

# NLP and preprocessing
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer

# ML libraries
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier

# Metrics and evaluation
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')


class SpamEmailClassifier:
    """A class to handle spam email classification."""
    
    def __init__(self, data_path='data/spam_emails.csv'):
        """Initialize the classifier with data path."""
        self.data_path = data_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.vectorizer = None
        self.models = {}
        self.results = {}
        self.stop_words = set(stopwords.words('english'))
        self.stemmer = PorterStemmer()
        
    def load_data(self):
        """Load the dataset from CSV file."""
        print("Loading data...")
        self.df = pd.read_csv(self.data_path)
        print(f"Dataset loaded. Shape: {self.df.shape}")
        print(f"Spam distribution:\n{self.df['label'].value_counts()}\n")
        return self.df
    
    def preprocess_text(self, text):
        """
        Preprocess text by:
        - Converting to lowercase
        - Tokenization
        - Stopword removal
        - Stemming
        """
        # Convert to lowercase
        text = text.lower()
        
        # Tokenization
        tokens = word_tokenize(text)
        
        # Remove stopwords and stem
        tokens = [
            self.stemmer.stem(token) 
            for token in tokens 
            if token.isalnum() and token not in self.stop_words
        ]
        
        return ' '.join(tokens)
    
    def prepare_data(self, test_size=0.2, random_state=42):
        """Preprocess text and split data into train and test sets."""
        print("Preprocessing text...")
        self.df['processed_text'] = self.df['message'].apply(self.preprocess_text)
        
        X = self.df['processed_text']
        y = self.df['label']
        
        print("Splitting data into train and test sets...")
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"Training set size: {len(self.X_train)}")
        print(f"Test set size: {len(self.X_test)}\n")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def vectorize_text(self, max_features=5000):
        """Apply TF-IDF vectorization to the text data."""
        print("Applying TF-IDF vectorization...")
        # Use min_df=1 and unigrams for this small dataset so we don't drop useful tokens.
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            min_df=1,
            max_df=0.95,
            ngram_range=(1, 1),
            sublinear_tf=True
        )
        
        X_train_tfidf = self.vectorizer.fit_transform(self.X_train)
        X_test_tfidf = self.vectorizer.transform(self.X_test)
        
        print(f"TF-IDF matrix shape (train): {X_train_tfidf.shape}")
        print(f"TF-IDF matrix shape (test): {X_test_tfidf.shape}\n")
        
        return X_train_tfidf, X_test_tfidf
    
    def train_models(self, X_train_tfidf, X_test_tfidf):
        """Train multiple machine learning models."""
        print("Training models...\n")
        
        # Define models
        models = {
            'Naive Bayes': MultinomialNB(alpha=1.0),
            'Logistic Regression': LogisticRegression(max_iter=2000, random_state=42, class_weight='balanced'),
            'SVM': LinearSVC(max_iter=2000, random_state=42, dual=False),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
        }
        
        for name, model in models.items():
            print(f"Training {name}...")
            model.fit(X_train_tfidf, self.y_train)
            self.models[name] = model
            print(f"{name} trained.\n")
        
        return self.models
    
    def evaluate_models(self, X_test_tfidf):
        """Evaluate all trained models using multiple metrics."""
        print("=" * 70)
        print("MODEL EVALUATION RESULTS")
        print("=" * 70 + "\n")
        
        for name, model in self.models.items():
            print(f"\n{name}")
            print("-" * 50)
            
            y_pred = model.predict(X_test_tfidf)
            
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred)
            recall = recall_score(self.y_test, y_pred)
            f1 = f1_score(self.y_test, y_pred)
            
            self.results[name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'predictions': y_pred
            }
            
            print(f"Accuracy:  {accuracy:.4f}")
            print(f"Precision: {precision:.4f}")
            print(f"Recall:    {recall:.4f}")
            print(f"F1-Score:  {f1:.4f}\n")
            
            # Classification report
            print("Classification Report:")
            print(classification_report(
                self.y_test, y_pred, 
                target_names=['Non-Spam', 'Spam']
            ))
            
            # Confusion matrix
            cm = confusion_matrix(self.y_test, y_pred)
            print(f"Confusion Matrix:\n{cm}\n")
        
        return self.results
    
    def get_best_model(self):
        """Return the model with the highest F1-score."""
        if not self.results:
            print("No models evaluated yet.")
            return None
        
        best_model_name = max(self.results, key=lambda x: self.results[x]['f1'])
        return best_model_name, self.models[best_model_name]
    
    def save_model(self, model_name=None):
        """Save the best model and vectorizer to disk."""
        if model_name is None:
            model_name, _ = self.get_best_model()
        
        # Create models directory if it doesn't exist
        os.makedirs('models', exist_ok=True)
        
        model_path = f'models/{model_name.replace(" ", "_")}_model.pkl'
        vectorizer_path = 'models/tfidf_vectorizer.pkl'
        
        with open(model_path, 'wb') as f:
            pickle.dump(self.models[model_name], f)
        
        with open(vectorizer_path, 'wb') as f:
            pickle.dump(self.vectorizer, f)
        
        print(f"Model saved: {model_path}")
        print(f"Vectorizer saved: {vectorizer_path}\n")
        
        return model_path, vectorizer_path
    
    def plot_results(self):
        """Create visualization of model results."""
        if not self.results:
            print("No results to plot.")
            return
        
        # Extract metrics
        models_names = list(self.results.keys())
        accuracies = [self.results[m]['accuracy'] for m in models_names]
        precisions = [self.results[m]['precision'] for m in models_names]
        recalls = [self.results[m]['recall'] for m in models_names]
        f1_scores = [self.results[m]['f1'] for m in models_names]
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
        
        # Plot accuracy
        axes[0, 0].bar(models_names, accuracies, color='skyblue')
        axes[0, 0].set_title('Accuracy', fontweight='bold')
        axes[0, 0].set_ylabel('Score')
        axes[0, 0].set_ylim([0, 1])
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Plot precision
        axes[0, 1].bar(models_names, precisions, color='lightcoral')
        axes[0, 1].set_title('Precision', fontweight='bold')
        axes[0, 1].set_ylabel('Score')
        axes[0, 1].set_ylim([0, 1])
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Plot recall
        axes[1, 0].bar(models_names, recalls, color='lightgreen')
        axes[1, 0].set_title('Recall', fontweight='bold')
        axes[1, 0].set_ylabel('Score')
        axes[1, 0].set_ylim([0, 1])
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Plot F1-score
        axes[1, 1].bar(models_names, f1_scores, color='gold')
        axes[1, 1].set_title('F1-Score', fontweight='bold')
        axes[1, 1].set_ylabel('Score')
        axes[1, 1].set_ylim([0, 1])
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('models/model_comparison.png', dpi=300, bbox_inches='tight')
        print("Performance comparison plot saved: models/model_comparison.png\n")
        plt.show()
    
    def run_pipeline(self):
        """Execute the entire training pipeline."""
        print("\n" + "=" * 70)
        print("SPAM EMAIL CLASSIFIER - TRAINING PIPELINE")
        print("=" * 70 + "\n")
        
        # Load data
        self.load_data()
        
        # Prepare data
        self.prepare_data()
        
        # Vectorize text
        X_train_tfidf, X_test_tfidf = self.vectorize_text()
        
        # Train models
        self.train_models(X_train_tfidf, X_test_tfidf)
        
        # Evaluate models
        self.evaluate_models(X_test_tfidf)
        
        # Get and save best model
        best_model_name, _ = self.get_best_model()
        print(f"Best model: {best_model_name} with F1-score: {self.results[best_model_name]['f1']:.4f}\n")
        
        # Save model
        self.save_model(best_model_name)
        
        # Plot results
        self.plot_results()
        
        print("=" * 70)
        print("TRAINING COMPLETE")
        print("=" * 70 + "\n")


if __name__ == "__main__":
    classifier = SpamEmailClassifier(data_path='data/spam_emails.csv')
    classifier.run_pipeline()
