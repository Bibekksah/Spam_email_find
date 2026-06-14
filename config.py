# Configuration file for Spam Email Classifier

# Data paths
DATA_PATH = 'data/spam_emails.csv'
MODEL_DIR = 'models'
VECTORIZER_PATH = 'models/tfidf_vectorizer.pkl'

# Model parameters
TEST_SIZE = 0.2
RANDOM_STATE = 42
MAX_FEATURES = 5000
MIN_DF = 2
MAX_DF = 0.95
NGRAM_RANGE = (1, 2)

# Model names
BEST_MODEL_EXTENSION = '.pkl'
MODEL_COMPARISON_PLOT = 'model_comparison.png'

# Training parameters
LOGISTIC_REGRESSION_PARAMS = {
    'max_iter': 1000,
    'random_state': RANDOM_STATE,
    'C': 1.0
}

SVM_PARAMS = {
    'max_iter': 2000,
    'random_state': RANDOM_STATE
}

NAIVE_BAYES_PARAMS = {
    'alpha': 1.0
}

RANDOM_FOREST_PARAMS = {
    'n_estimators': 100,
    'random_state': RANDOM_STATE
}

# Output formatting
SEPARATOR = "=" * 70
DASH_SEPARATOR = "-" * 50
