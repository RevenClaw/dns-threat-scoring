"""Build dataset from benign and malicious domain CSV files."""

import pandas as pd
from features import extract_features


def build_dataset():
    """
    Load benign and malicious domains, extract features, and save to dataset.csv.
    """
    print("Loading benign domains...")
    benign_df = pd.read_csv('data/benign_clean.csv')
    benign_df['label'] = 0
    
    print("Loading malicious domains...")
    malicious_df = pd.read_csv('data/malicious.csv')
    malicious_df['label'] = 1
    
    print("Extracting features from benign domains...")
    benign_features = []
    for domain in benign_df['domain']:
        features = extract_features(domain)
        benign_features.append(features)
    
    benign_features_df = pd.DataFrame(benign_features)
    benign_df = pd.concat([benign_df[['domain', 'label']], benign_features_df], axis=1)
    
    print("Extracting features from malicious domains...")
    malicious_features = []
    for domain in malicious_df['domain']:
        features = extract_features(domain)
        malicious_features.append(features)
    
    malicious_features_df = pd.DataFrame(malicious_features)
    malicious_df = pd.concat([malicious_df[['domain', 'label']], malicious_features_df], axis=1)
    
    print("Combining datasets...")
    dataset = pd.concat([benign_df, malicious_df], ignore_index=True)
    
    print(f"Saving dataset with {len(dataset)} rows to data/dataset.csv...")
    dataset.to_csv('data/dataset.csv', index=False)
    
    print("Dataset built successfully!")
    print(f"Benign samples: {len(benign_df)}")
    print(f"Malicious samples: {len(malicious_df)}")
    print(f"Total samples: {len(dataset)}")


if __name__ == '__main__':
    build_dataset()

