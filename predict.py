"""
Spam Email Classifier - Prediction Interface
This script provides an interface to make predictions on new emails using the trained model.
"""

import pickle
import os
from pathlib import Path
import sys
import re

# NLP preprocessing
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')


class SpamPredictor:
    """Interface for making predictions with a trained spam classifier model."""
    
    def __init__(self, model_path='models/Logistic_Regression_model.pkl', 
                 vectorizer_path='models/tfidf_vectorizer.pkl'):
        """Initialize the predictor with pre-trained model and vectorizer."""
        self.model = None
        self.vectorizer = None
        self.stop_words = set(stopwords.words('english'))
        self.stemmer = PorterStemmer()
        self.model_path = model_path
        self.vectorizer_path = vectorizer_path
        self.load_model()
    
    def load_model(self):
        """Load the trained model and vectorizer from disk."""
        if not os.path.exists(self.model_path):
            print(f"Error: Model file not found at {self.model_path}")
            print("Please run train.py first to train and save the model.")
            sys.exit(1)
        
        if not os.path.exists(self.vectorizer_path):
            print(f"Error: Vectorizer file not found at {self.vectorizer_path}")
            print("Please run train.py first to train and save the vectorizer.")
            sys.exit(1)
        
        print("Loading trained model and vectorizer...")
        with open(self.model_path, 'rb') as f:
            self.model = pickle.load(f)
        
        with open(self.vectorizer_path, 'rb') as f:
            self.vectorizer = pickle.load(f)
        
        print("Model and vectorizer loaded successfully!\n")
    
    def preprocess_text(self, text):
        """
        Preprocess text for prediction.
        Applies same transformations as training: lowercase, tokenization, 
        stopword removal, and stemming.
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
    
    def predict(self, message):
        """
        Predict whether a message is spam or not.
        
        Args:
            message (str): The email message to classify
        
        Returns:
            dict: Contains prediction, confidence, and label
        """
        # Preprocess the message
        processed_message = self.preprocess_text(message)
        
        # Vectorize using the fitted vectorizer
        message_tfidf = self.vectorizer.transform([processed_message])
        
        # Make prediction
        prediction = self.model.predict(message_tfidf)[0]
        
        # Get probability/confidence if available
        try:
            probabilities = self.model.predict_proba(message_tfidf)[0]
            confidence = max(probabilities)
        except AttributeError:
            # Model doesn't have predict_proba (e.g., SVM)
            confidence = None
        
        # Prepare result
        result = {
            'prediction': prediction,
            'is_spam': prediction == 1,
            'label': 'SPAM' if prediction == 1 else 'NOT SPAM',
            'confidence': confidence,
            'processed_text': processed_message
        }
        
        return result
    
    def display_result(self, message, result):
        """Display prediction results in a user-friendly format."""
        print("\n" + "=" * 60)
        print("PREDICTION RESULT")
        print("=" * 60)
        print(f"\nOriginal Message:\n{message}")
        print(f"\nPrediction: {result['label']}")
        if result['confidence'] is not None:
            print(f"Confidence: {result['confidence']:.2%}")
        print("\n" + "=" * 60 + "\n")
    
    def interactive_mode(self):
        """Run the predictor in interactive mode."""
        print("\n" + "=" * 60)
        print("SPAM EMAIL CLASSIFIER - INTERACTIVE PREDICTOR")
        print("=" * 60)
        print("\nEnter email messages to check if they are spam.")
        print("Type 'quit' or 'exit' to exit the program.\n")
        
        while True:
            try:
                print("-" * 60)
                message = input("Enter a message: ").strip()
                
                if message.lower() in ['quit', 'exit', 'q']:
                    print("\nThank you for using the Spam Email Classifier!")
                    break
                
                if not message:
                    print("Please enter a message.")
                    continue
                
                result = self.predict(message)
                self.display_result(message, result)
                
            except KeyboardInterrupt:
                print("\n\nProgram interrupted by user.")
                break
            except Exception as e:
                print(f"Error occurred: {e}")
                continue


def main():
    """Main entry point for the predictor."""
    # Initialize predictor
    predictor = SpamPredictor()
    
    # Check if running with command line arguments
    if len(sys.argv) > 1:
        # Run as command line tool with provided message
        message = ' '.join(sys.argv[1:])
        result = predictor.predict(message)
        predictor.display_result(message, result)
    else:
        # Run in interactive mode
        predictor.interactive_mode()


if __name__ == "__main__":
    main()
