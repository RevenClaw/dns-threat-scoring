"""Train RandomForestClassifier for DNS threat detection."""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
import joblib


def train_model():
    """Train RandomForestClassifier and evaluate performance."""
    
    # Create directories if they don't exist
    os.makedirs('reports', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    
    # Load dataset
    print("Loading dataset...")
    df = pd.read_csv('data/dataset.csv')
    
    # Separate features and labels
    feature_columns = [
        'total_length',
        'num_digits',
        'num_alpha',
        'digit_ratio',
        'vowel_ratio',
        'shannon_entropy',
        'max_repeated_char_len'
    ]
    
    X = df[feature_columns]
    y = df['label']
    
    print(f"Dataset shape: {df.shape}")
    print(f"Features: {feature_columns}")
    print(f"Label distribution:\n{y.value_counts()}")
    
    # Stratified train-test split
    print("\nPerforming stratified train-test split...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")
    
    # Train RandomForestClassifier
    print("\nTraining RandomForestClassifier...")
    model = RandomForestClassifier(random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    # Predictions
    print("Making predictions...")
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Compute metrics
    print("\nComputing metrics...")
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    # Print metrics
    print("\n" + "="*50)
    print("MODEL PERFORMANCE METRICS")
    print("="*50)
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    print("="*50)
    
    # Classification report
    print("\nCLASSIFICATION REPORT")
    print("="*50)
    print(classification_report(y_test, y_pred, target_names=['Benign', 'Malicious']))
    print("="*50)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Save confusion matrix image
    print("\nSaving confusion matrix to reports/confusion_matrix.png...")
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['Benign', 'Malicious'],
        yticklabels=['Benign', 'Malicious']
    )
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('reports/confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Confusion matrix saved!")
    
    # Save model
    print("\nSaving model to models/model.joblib...")
    joblib.dump(model, 'models/model.joblib')
    print("Model saved!")
    
    print("\nTraining completed successfully!")


if __name__ == '__main__':
    train_model()

