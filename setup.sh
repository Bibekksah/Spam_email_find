#!/bin/bash

# Spam Email Classifier - Quick Setup Script
# This script sets up the project environment and runs the training pipeline

echo "================================================"
echo "Spam Email Classifier - Quick Setup"
echo "================================================"
echo ""

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "Error: Python 3 is not installed. Please install Python 3.7 or higher."
    exit 1
fi

echo "✓ Python found: $(python3 --version)"
echo ""

# Create virtual environment
echo "Creating virtual environment..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "✓ Virtual environment created"
else
    echo "✓ Virtual environment already exists"
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip -q

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt -q
echo "✓ Dependencies installed"
echo ""

# Create models directory
echo "Creating models directory..."
mkdir -p models
echo "✓ Models directory ready"
echo ""

# Run training
echo "Starting model training..."
echo "This may take a minute..."
echo ""
python train.py

echo ""
echo "================================================"
echo "Setup complete! ✓"
echo "================================================"
echo ""
echo "Next steps:"
echo "1. Run predictions interactively: python predict.py"
echo "2. Test with a message: python predict.py 'Your message here'"
echo ""
echo "For more information, see README.md"
echo ""
