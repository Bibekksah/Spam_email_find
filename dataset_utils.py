"""
Utility Script - Dataset Analysis and Management
This script provides utilities for analyzing and managing the spam email dataset.
"""

import pandas as pd
import os
from pathlib import Path
import numpy as np


def analyze_dataset(filepath='data/spam_emails.csv'):
    """Analyze and display statistics about the dataset."""
    print("\n" + "=" * 60)
    print("DATASET ANALYSIS")
    print("=" * 60 + "\n")
    
    if not os.path.exists(filepath):
        print(f"Error: Dataset not found at {filepath}")
        return
    
    df = pd.read_csv(filepath)
    
    print(f"File: {filepath}")
    print(f"Total messages: {len(df)}")
    print(f"\nLabel Distribution:")
    print(df['label'].value_counts())
    print(f"\nLabel Percentages:")
    print(df['label'].value_counts(normalize=True) * 100)
    
    print(f"\nMessage Statistics:")
    df['message_length'] = df['message'].str.len()
    df['word_count'] = df['message'].str.split().str.len()
    
    print(f"Average message length: {df['message_length'].mean():.0f} characters")
    print(f"Max message length: {df['message_length'].max()} characters")
    print(f"Min message length: {df['message_length'].min()} characters")
    
    print(f"\nAverage word count: {df['word_count'].mean():.0f} words")
    print(f"Max word count: {df['word_count'].max()} words")
    print(f"Min word count: {df['word_count'].min()} words")
    
    print("\nSpam Message Statistics:")
    spam_df = df[df['label'] == 1]
    print(f"Average length: {spam_df['message_length'].mean():.0f} characters")
    print(f"Average word count: {spam_df['word_count'].mean():.0f} words")
    
    print("\nNon-Spam Message Statistics:")
    ham_df = df[df['label'] == 0]
    print(f"Average length: {ham_df['message_length'].mean():.0f} characters")
    print(f"Average word count: {ham_df['word_count'].mean():.0f} words")
    
    print("\n" + "=" * 60 + "\n")


def view_sample_messages(filepath='data/spam_emails.csv', num_samples=5):
    """Display sample messages from the dataset."""
    print("\n" + "=" * 60)
    print("SAMPLE MESSAGES")
    print("=" * 60 + "\n")
    
    if not os.path.exists(filepath):
        print(f"Error: Dataset not found at {filepath}")
        return
    
    df = pd.read_csv(filepath)
    
    print("Sample SPAM messages:")
    print("-" * 60)
    spam_samples = df[df['label'] == 1].sample(min(num_samples, len(df[df['label'] == 1])))
    for idx, (_, row) in enumerate(spam_samples.iterrows(), 1):
        print(f"{idx}. {row['message']}")
    
    print("\n" + "-" * 60)
    print("Sample NON-SPAM messages:")
    print("-" * 60)
    ham_samples = df[df['label'] == 0].sample(min(num_samples, len(df[df['label'] == 0])))
    for idx, (_, row) in enumerate(ham_samples.iterrows(), 1):
        print(f"{idx}. {row['message']}")
    
    print("\n" + "=" * 60 + "\n")


def add_message_to_dataset(filepath='data/spam_emails.csv', message='', label=None):
    """Add a new message to the dataset."""
    print("\n" + "=" * 60)
    print("ADD MESSAGE TO DATASET")
    print("=" * 60 + "\n")
    
    if not os.path.exists(filepath):
        print(f"Error: Dataset not found at {filepath}")
        return
    
    if not message:
        message = input("Enter the message: ").strip()
    
    if not message:
        print("Error: Message cannot be empty.")
        return
    
    if label is None:
        while True:
            label_input = input("Is this message spam? (yes/no): ").strip().lower()
            if label_input in ['yes', 'y']:
                label = 1
                break
            elif label_input in ['no', 'n']:
                label = 0
                break
            else:
                print("Please enter 'yes' or 'no'")
    
    df = pd.read_csv(filepath)
    new_row = pd.DataFrame({'message': [message], 'label': [label]})
    df = pd.concat([df, new_row], ignore_index=True)
    df.to_csv(filepath, index=False)
    
    label_text = "SPAM" if label == 1 else "NOT SPAM"
    print(f"\n✓ Message added as {label_text}")
    print(f"Total messages in dataset: {len(df)}")
    print("\n" + "=" * 60 + "\n")


def balance_check(filepath='data/spam_emails.csv'):
    """Check if dataset is balanced."""
    print("\n" + "=" * 60)
    print("CLASS BALANCE CHECK")
    print("=" * 60 + "\n")
    
    if not os.path.exists(filepath):
        print(f"Error: Dataset not found at {filepath}")
        return
    
    df = pd.read_csv(filepath)
    
    spam_count = len(df[df['label'] == 1])
    ham_count = len(df[df['label'] == 0])
    total = len(df)
    
    spam_pct = (spam_count / total) * 100
    ham_pct = (ham_count / total) * 100
    
    print(f"Total messages: {total}")
    print(f"Spam messages: {spam_count} ({spam_pct:.1f}%)")
    print(f"Non-spam messages: {ham_count} ({ham_pct:.1f}%)")
    
    # Check balance
    if abs(spam_pct - ham_pct) < 10:
        print("\n✓ Dataset is well-balanced")
    elif abs(spam_pct - ham_pct) < 20:
        print("\n⚠ Dataset is somewhat imbalanced")
    else:
        print("\n✗ Dataset is highly imbalanced")
        print("For better model performance, try to balance the classes.")
    
    print("\n" + "=" * 60 + "\n")


def main():
    """Main menu for dataset utilities."""
    while True:
        print("\n" + "=" * 60)
        print("DATASET UTILITY MENU")
        print("=" * 60)
        print("\n1. Analyze dataset")
        print("2. View sample messages")
        print("3. Add message to dataset")
        print("4. Check class balance")
        print("5. Exit")
        print()
        
        choice = input("Select an option (1-5): ").strip()
        
        if choice == '1':
            analyze_dataset()
        elif choice == '2':
            view_sample_messages()
        elif choice == '3':
            add_message_to_dataset()
        elif choice == '4':
            balance_check()
        elif choice == '5':
            print("\nGoodbye!\n")
            break
        else:
            print("Invalid choice. Please try again.")


if __name__ == "__main__":
    main()
