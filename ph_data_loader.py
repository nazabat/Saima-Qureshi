"""
pH Data Loader and Generator Module
This module handles loading pH datasets or generating synthetic pH data for training.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
import os


def generate_synthetic_ph_data(n_samples=1000, random_state=42):
    """
    Generate synthetic pH data for classification.
    
    pH Classification:
    - Class 0: Acidic (pH < 7)
    - Class 1: Neutral/Alkaline (pH >= 7)
    
    Features include:
    - Temperature
    - Dissolved Oxygen
    - Conductivity
    - Turbidity
    - Total Dissolved Solids
    """
    np.random.seed(random_state)
    
    # Generate features
    n_samples_acidic = n_samples // 2
    n_samples_alkaline = n_samples - n_samples_acidic
    
    # Acidic samples (pH < 7)
    acidic_data = {
        'temperature': np.random.uniform(15, 30, n_samples_acidic),
        'dissolved_oxygen': np.random.uniform(4, 8, n_samples_acidic),
        'conductivity': np.random.uniform(200, 600, n_samples_acidic),
        'turbidity': np.random.uniform(1, 10, n_samples_acidic),
        'total_dissolved_solids': np.random.uniform(100, 400, n_samples_acidic),
        'ph_value': np.random.uniform(3, 6.9, n_samples_acidic),
        'label': np.zeros(n_samples_acidic)  # 0 = Acidic
    }
    
    # Alkaline/Neutral samples (pH >= 7)
    alkaline_data = {
        'temperature': np.random.uniform(18, 28, n_samples_alkaline),
        'dissolved_oxygen': np.random.uniform(6, 12, n_samples_alkaline),
        'conductivity': np.random.uniform(300, 800, n_samples_alkaline),
        'turbidity': np.random.uniform(0.5, 8, n_samples_alkaline),
        'total_dissolved_solids': np.random.uniform(150, 500, n_samples_alkaline),
        'ph_value': np.random.uniform(7, 11, n_samples_alkaline),
        'label': np.ones(n_samples_alkaline)  # 1 = Alkaline/Neutral
    }
    
    # Combine data
    df_acidic = pd.DataFrame(acidic_data)
    df_alkaline = pd.DataFrame(alkaline_data)
    df = pd.concat([df_acidic, df_alkaline], ignore_index=True)
    
    # Shuffle the data
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    
    return df


def load_ph_data_from_csv(filepath):
    """
    Load pH data from a CSV file.
    
    Expected columns:
    - Features: Any numeric columns except 'label' and 'ph_value'
    - Target: 'label' column (0 or 1)
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Data file not found: {filepath}")
    
    df = pd.read_csv(filepath)
    return df


def create_water_quality_ph_data(n_samples=1500, random_state=42):
    """
    Create a more realistic water quality dataset for pH classification.
    
    This simulates real-world water quality measurements with pH as target.
    """
    np.random.seed(random_state)
    
    # Use sklearn's make_classification for feature generation
    X, y = make_classification(
        n_samples=n_samples,
        n_features=8,
        n_informative=6,
        n_redundant=2,
        n_clusters_per_class=2,
        random_state=random_state
    )
    
    # Create meaningful feature names
    feature_names = [
        'temperature',
        'dissolved_oxygen',
        'conductivity',
        'turbidity',
        'total_dissolved_solids',
        'chloride',
        'sulfate',
        'hardness'
    ]
    
    df = pd.DataFrame(X, columns=feature_names)
    
    # Scale features to realistic ranges
    df['temperature'] = 15 + (df['temperature'] - df['temperature'].min()) / \
                        (df['temperature'].max() - df['temperature'].min()) * 20
    df['dissolved_oxygen'] = 4 + (df['dissolved_oxygen'] - df['dissolved_oxygen'].min()) / \
                              (df['dissolved_oxygen'].max() - df['dissolved_oxygen'].min()) * 10
    df['conductivity'] = 100 + (df['conductivity'] - df['conductivity'].min()) / \
                          (df['conductivity'].max() - df['conductivity'].min()) * 700
    df['turbidity'] = 0.5 + (df['turbidity'] - df['turbidity'].min()) / \
                       (df['turbidity'].max() - df['turbidity'].min()) * 15
    df['total_dissolved_solids'] = 50 + (df['total_dissolved_solids'] - df['total_dissolved_solids'].min()) / \
                                    (df['total_dissolved_solids'].max() - df['total_dissolved_solids'].min()) * 500
    df['chloride'] = 10 + (df['chloride'] - df['chloride'].min()) / \
                      (df['chloride'].max() - df['chloride'].min()) * 200
    df['sulfate'] = 20 + (df['sulfate'] - df['sulfate'].min()) / \
                     (df['sulfate'].max() - df['sulfate'].min()) * 250
    df['hardness'] = 50 + (df['hardness'] - df['hardness'].min()) / \
                      (df['hardness'].max() - df['hardness'].min()) * 350
    
    # Add pH values based on classification
    df['ph_value'] = np.where(y == 0, 
                               np.random.uniform(3.5, 6.8, n_samples),
                               np.random.uniform(7.2, 10.5, n_samples))
    
    # Add label
    df['label'] = y
    
    return df


def prepare_features_target(df, target_col='label', drop_cols=None):
    """
    Prepare features (X) and target (y) from dataframe.
    """
    if drop_cols is None:
        drop_cols = ['label', 'ph_value']  # Don't use pH value as feature for classification
    
    # Get feature columns
    feature_cols = [col for col in df.columns if col not in drop_cols]
    
    X = df[feature_cols].values
    y = df[target_col].values
    
    return X, y, feature_cols


if __name__ == "__main__":
    # Test data generation
    print("Generating synthetic pH data...")
    df = create_water_quality_ph_data(n_samples=1000)
    print(f"Generated {len(df)} samples")
    print(f"Columns: {df.columns.tolist()}")
    print(f"\nClass distribution:")
    print(df['label'].value_counts())
    print(f"\nSample data:")
    print(df.head())
