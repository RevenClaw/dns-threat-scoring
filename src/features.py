"""Feature extraction for DNS domain analysis."""

import numpy as np
from collections import Counter


def shannon_entropy(text: str) -> float:
    """
    Calculate Shannon entropy of a string.
    
    Args:
        text: Input string
        
    Returns:
        Shannon entropy value (bits)
    """
    if not text:
        return 0.0
    
    # Count character frequencies
    char_counts = Counter(text)
    length = len(text)
    
    # Calculate entropy: -sum(p * log2(p))
    entropy = 0.0
    for count in char_counts.values():
        probability = count / length
        if probability > 0:
            entropy -= probability * np.log2(probability)
    
    return entropy


def max_repeated_char_len(text: str) -> int:
    """
    Find the maximum length of consecutive repeated characters.
    
    Args:
        text: Input string
        
    Returns:
        Maximum length of consecutive repeated characters
    """
    if not text:
        return 0
    
    max_len = 1
    current_len = 1
    
    for i in range(1, len(text)):
        if text[i] == text[i - 1]:
            current_len += 1
            max_len = max(max_len, current_len)
        else:
            current_len = 1
    
    return max_len


def extract_features(domain: str) -> dict:
    """
    Extract features from a domain string.
    
    Args:
        domain: Domain name string
        
    Returns:
        Dictionary containing feature values (all numeric)
    """
    # Handle NaN, None, or non-string values
    if domain is None or (isinstance(domain, float) and np.isnan(domain)):
        domain = ""
    else:
        domain = str(domain)
    
    # Strip TLD and subdomains (remove everything after the first dot)
    if "." in domain:
        domain = domain.split('.')[0]
        
    if not domain:
        domain = ""
    
    # Basic length features
    total_length = len(domain)
    
    # Count digits and alphabetic characters
    num_digits = sum(1 for char in domain if char.isdigit())
    num_alpha = sum(1 for char in domain if char.isalpha())
    
    # Ratios
    digit_ratio = num_digits / total_length if total_length > 0 else 0.0
    
    # Vowel ratio (case-insensitive)
    vowels = set('aeiou')
    num_vowels = sum(1 for char in domain.lower() if char in vowels)
    vowel_ratio = num_vowels / total_length if total_length > 0 else 0.0
    
    # Shannon entropy
    entropy = shannon_entropy(domain)
    
    # Maximum repeated character length
    max_repeated = max_repeated_char_len(domain)
    
    return {
        'total_length': float(total_length),
        'num_digits': float(num_digits),
        'num_alpha': float(num_alpha),
        'digit_ratio': float(digit_ratio),
        'vowel_ratio': float(vowel_ratio),
        'shannon_entropy': float(entropy),
        'max_repeated_char_len': float(max_repeated)
    }