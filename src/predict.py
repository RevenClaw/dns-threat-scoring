"""Predict DNS threat score for a domain."""

import argparse
import numpy as np
import joblib
from features import extract_features


def predict_domain(domain: str):
    """
    Predict threat label and probability for a domain.
    
    Args:
        domain: Domain name string
    """
    # Load model
    print("Loading model...")
    try:
        model = joblib.load('models/model.joblib')
    except FileNotFoundError:
        print("Error: Model file 'models/model.joblib' not found.")
        print("Please train the model first using: python src/train.py")
        return
    
    # Extract features
    print(f"Extracting features for domain: {domain}")
    features_dict = extract_features(domain)
    
    # Convert to array in the correct order (matching training)
    feature_columns = [
        'total_length',
        'num_digits',
        'num_alpha',
        'digit_ratio',
        'vowel_ratio',
        'shannon_entropy',
        'max_repeated_char_len'
    ]
    
    import pandas as pd
    features_df = pd.DataFrame([features_dict], columns=feature_columns)
    
    # Make prediction
    prediction = model.predict(features_df)[0]
    probabilities = model.predict_proba(features_df)[0]
    
    # Output results
    label = "Malicious" if prediction == 1 else "Benign"
    probability = probabilities[1] if prediction == 1 else probabilities[0]
    
    print("\n" + "="*50)
    print("PREDICTION RESULTS")
    print("="*50)
    print(f"Domain:        {domain}")
    print(f"Label:         {label}")
    print(f"Probability:   {probability:.4f}")
    print("="*50)
    
    # Print feature values for reference
    print("\nExtracted Features:")
    for col in feature_columns:
        print(f"  {col:25s}: {features_dict[col]:.4f}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Predict DNS threat score for a domain'
    )
    parser.add_argument(
        '--domain',
        type=str,
        required=True,
        help='Domain name to predict'
    )
    
    args = parser.parse_args()
    predict_domain(args.domain)


if __name__ == '__main__':
    main()

