"""Streamlit app for DNS threat prediction."""

import streamlit as st
import numpy as np
import pandas as pd
import joblib
import sys
import os

# Add src directory to path to import features
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from features import extract_features


@st.cache_resource
def load_model():
    """Load the trained model (cached for performance)."""
    try:
        model = joblib.load('models/model.joblib')
        return model
    except FileNotFoundError:
        st.error("Model file 'models/model.joblib' not found. Please train the model first.")
        st.stop()
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        st.stop()


def main():
    """Main Streamlit app."""
    st.set_page_config(
        page_title="DNS Threat Scorer",
        page_icon="🛡️",
        layout="wide"
    )
    
    st.title("🛡️ DNS Threat Scorer")
    st.markdown("Predict whether a domain is benign or malicious using machine learning.")
    
    # Load model
    model = load_model()
    
    # Feature columns (must match training)
    feature_columns = [
        'total_length',
        'num_digits',
        'num_alpha',
        'digit_ratio',
        'vowel_ratio',
        'shannon_entropy',
        'max_repeated_char_len'
    ]
    
    # Domain input
    st.header("Domain Analysis")
    domain = st.text_input(
        "Enter a domain name:",
        placeholder="example.com",
        help="Enter the domain name you want to analyze"
    )
    
    if st.button("Analyze Domain", type="primary") or domain:
        if not domain:
            st.warning("Please enter a domain name.")
        else:
            # Extract features
            with st.spinner("Extracting features..."):
                features_dict = extract_features(domain)
            
            # Convert to array in correct order
            features_array = np.array([[features_dict[col] for col in feature_columns]])
            
            # Make prediction
            with st.spinner("Making prediction..."):
                prediction = model.predict(features_array)[0]
                probabilities = model.predict_proba(features_array)[0]
            
            # Display results
            st.header("Prediction Results")
            
            col1, col2 = st.columns(2)
            
            with col1:
                label = "Malicious" if prediction == 1 else "Benign"
                probability = probabilities[1] if prediction == 1 else probabilities[0]
                
                # Color-coded result
                if prediction == 1:
                    st.error(f"**Label:** {label}")
                    st.error(f"**Threat Probability:** {probability:.2%}")
                else:
                    st.success(f"**Label:** {label}")
                    st.success(f"**Threat Probability:** {probability:.2%}")
            
            with col2:
                st.metric("Benign Probability", f"{probabilities[0]:.2%}")
                st.metric("Malicious Probability", f"{probabilities[1]:.2%}")
            
            # Feature importances
            if hasattr(model, 'feature_importances_'):
                st.header("Feature Importances")
                importances = model.feature_importances_
                
                # Create DataFrame for better visualization
                importance_df = pd.DataFrame({
                    'Feature': feature_columns,
                    'Importance': importances
                }).sort_values('Importance', ascending=False)
                
                st.bar_chart(importance_df.set_index('Feature'))
                
                # Show top features
                st.subheader("Top Features")
                for idx, row in importance_df.head(5).iterrows():
                    st.write(f"**{row['Feature']}**: {row['Importance']:.4f}")
            
            # Show extracted features
            with st.expander("View Extracted Features"):
                feature_df = pd.DataFrame([features_dict])
                st.dataframe(feature_df, use_container_width=True)


if __name__ == '__main__':
    main()

