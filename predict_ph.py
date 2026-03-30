"""
pH Prediction Script
Use this script to make predictions on new pH data using the trained model.
"""

import numpy as np
import pandas as pd
from train_ph_model import PHLogisticRegression


def predict_ph_class(sample_data, model_path='ph_logistic_model.joblib'):
    """
    Predict pH classification for new samples.
    
    Parameters:
    -----------
    sample_data : dict or pd.DataFrame
        Sample data with features (temperature, dissolved_oxygen, etc.)
    model_path : str
        Path to the saved model
        
    Returns:
    --------
    predictions : array
        0 = Acidic, 1 = Alkaline/Neutral
    probabilities : array
        Probability of each class
    """
    # Load model
    ph_model = PHLogisticRegression()
    ph_model.load_model(model_path)
    
    # Convert to DataFrame if dict
    if isinstance(sample_data, dict):
        sample_data = pd.DataFrame([sample_data])
    
    # Scale the data
    X = sample_data.values
    X_scaled = ph_model.scaler.transform(X)
    
    # Make predictions
    predictions = ph_model.predict(X_scaled)
    probabilities = ph_model.predict_proba(X_scaled)
    
    return predictions, probabilities


def main():
    """
    Example usage of prediction.
    """
    print("="*50)
    print("pH PREDICTION EXAMPLE")
    print("="*50)
    
    # Example samples for prediction
    samples = [
        {
            'temperature': 22.5,
            'dissolved_oxygen': 6.5,
            'conductivity': 350,
            'turbidity': 3.2,
            'total_dissolved_solids': 220,
            'chloride': 45,
            'sulfate': 80,
            'hardness': 150
        },
        {
            'temperature': 25.0,
            'dissolved_oxygen': 9.0,
            'conductivity': 500,
            'turbidity': 2.0,
            'total_dissolved_solids': 350,
            'chloride': 100,
            'sulfate': 150,
            'hardness': 250
        },
        {
            'temperature': 18.0,
            'dissolved_oxygen': 5.0,
            'conductivity': 250,
            'turbidity': 8.0,
            'total_dissolved_solids': 150,
            'chloride': 30,
            'sulfate': 50,
            'hardness': 100
        }
    ]
    
    # Create DataFrame
    df_samples = pd.DataFrame(samples)
    
    print("\nInput samples:")
    print(df_samples)
    
    try:
        predictions, probabilities = predict_ph_class(df_samples)
        
        print("\n" + "-"*50)
        print("PREDICTIONS:")
        print("-"*50)
        
        for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
            class_name = "Alkaline/Neutral (pH >= 7)" if pred == 1 else "Acidic (pH < 7)"
            print(f"\nSample {i+1}:")
            print(f"  Predicted Class: {class_name}")
            print(f"  Probability (Acidic):   {prob[0]:.4f}")
            print(f"  Probability (Alkaline): {prob[1]:.4f}")
            
    except FileNotFoundError:
        print("\nModel not found! Please run 'train_ph_model.py' first to train the model.")


if __name__ == "__main__":
    main()
