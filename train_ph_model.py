"""
Logistic Regression Model for pH Data Classification
This script trains a logistic regression model to classify water samples 
based on pH level (Acidic vs Neutral/Alkaline).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score,
    confusion_matrix, 
    classification_report,
    roc_curve, 
    auc,
    roc_auc_score
)
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

from ph_data_loader import (
    generate_synthetic_ph_data, 
    create_water_quality_ph_data,
    prepare_features_target
)


class PHLogisticRegression:
    """
    Logistic Regression classifier for pH data.
    """
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = None
        self.is_fitted = False
        
    def prepare_data(self, X, y, test_size=0.2):
        """
        Split and scale the data.
        """
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def train(self, X_train, y_train, C=1.0, max_iter=1000, solver='lbfgs'):
        """
        Train the logistic regression model.
        """
        self.model = LogisticRegression(
            C=C,
            max_iter=max_iter,
            solver=solver,
            random_state=self.random_state
        )
        
        self.model.fit(X_train, y_train)
        self.is_fitted = True
        
        print("Model training completed!")
        return self
    
    def train_with_grid_search(self, X_train, y_train, cv=5):
        """
        Train with hyperparameter tuning using GridSearchCV.
        """
        param_grid = {
            'C': [0.001, 0.01, 0.1, 1, 10, 100],
            'solver': ['lbfgs', 'liblinear', 'newton-cg'],
            'max_iter': [100, 500, 1000]
        }
        
        grid_search = GridSearchCV(
            LogisticRegression(random_state=self.random_state),
            param_grid,
            cv=cv,
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        self.model = grid_search.best_estimator_
        self.is_fitted = True
        
        print(f"\nBest parameters: {grid_search.best_params_}")
        print(f"Best cross-validation score: {grid_search.best_score_:.4f}")
        
        return self
    
    def predict(self, X):
        """
        Make predictions.
        """
        if not self.is_fitted:
            raise ValueError("Model not trained yet!")
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """
        Get prediction probabilities.
        """
        if not self.is_fitted:
            raise ValueError("Model not trained yet!")
        return self.model.predict_proba(X)
    
    def evaluate(self, X_test, y_test, show_plots=True):
        """
        Evaluate model performance.
        """
        y_pred = self.predict(X_test)
        y_proba = self.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_proba)
        
        print("\n" + "="*50)
        print("MODEL EVALUATION RESULTS")
        print("="*50)
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-Score:  {f1:.4f}")
        print(f"ROC-AUC:   {roc_auc:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, 
                                    target_names=['Acidic (pH<7)', 'Alkaline (pH>=7)']))
        
        if show_plots:
            self.plot_results(y_test, y_pred, y_proba)
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'roc_auc': roc_auc
        }
    
    def plot_results(self, y_test, y_pred, y_proba):
        """
        Create visualization plots.
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # 1. Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0])
        axes[0].set_title('Confusion Matrix')
        axes[0].set_xlabel('Predicted')
        axes[0].set_ylabel('Actual')
        axes[0].set_xticklabels(['Acidic', 'Alkaline'])
        axes[0].set_yticklabels(['Acidic', 'Alkaline'])
        
        # 2. ROC Curve
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        axes[1].plot(fpr, tpr, color='darkorange', lw=2, 
                     label=f'ROC curve (AUC = {roc_auc:.2f})')
        axes[1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        axes[1].set_xlim([0.0, 1.0])
        axes[1].set_ylim([0.0, 1.05])
        axes[1].set_xlabel('False Positive Rate')
        axes[1].set_ylabel('True Positive Rate')
        axes[1].set_title('ROC Curve')
        axes[1].legend(loc='lower right')
        
        # 3. Feature Importance
        if self.feature_names is not None:
            importance = np.abs(self.model.coef_[0])
            indices = np.argsort(importance)[::-1]
            axes[2].barh(range(len(self.feature_names)), 
                        importance[indices], color='steelblue')
            axes[2].set_yticks(range(len(self.feature_names)))
            axes[2].set_yticklabels([self.feature_names[i] for i in indices])
            axes[2].set_xlabel('Absolute Coefficient Value')
            axes[2].set_title('Feature Importance')
        
        plt.tight_layout()
        plt.savefig('ph_model_results.png', dpi=150, bbox_inches='tight')
        plt.show()
        print("\nPlots saved to 'ph_model_results.png'")
    
    def cross_validate(self, X, y, cv=5):
        """
        Perform cross-validation.
        """
        if not self.is_fitted:
            self.train(X, y)
        
        scores = cross_val_score(self.model, X, y, cv=cv, scoring='accuracy')
        print(f"\nCross-validation scores: {scores}")
        print(f"Mean CV accuracy: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
        return scores
    
    def save_model(self, filepath='ph_logistic_model.joblib'):
        """
        Save the trained model.
        """
        if not self.is_fitted:
            raise ValueError("Cannot save untrained model!")
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names
        }
        joblib.dump(model_data, filepath)
        print(f"Model saved to '{filepath}'")
    
    def load_model(self, filepath='ph_logistic_model.joblib'):
        """
        Load a trained model.
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        model_data = joblib.load(filepath)
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_names = model_data['feature_names']
        self.is_fitted = True
        print(f"Model loaded from '{filepath}'")
        return self


def main():
    """
    Main function to train and evaluate the pH logistic regression model.
    """
    print("="*60)
    print("pH LOGISTIC REGRESSION MODEL TRAINING")
    print("="*60)
    
    # Step 1: Generate/Load Data
    print("\n[Step 1] Generating pH data...")
    df = create_water_quality_ph_data(n_samples=2000, random_state=42)
    print(f"Dataset size: {len(df)} samples")
    print(f"Features: {df.columns.tolist()}")
    print(f"Class distribution:\n{df['label'].value_counts()}")
    
    # Save dataset for reference
    df.to_csv('ph_dataset.csv', index=False)
    print("Dataset saved to 'ph_dataset.csv'")
    
    # Step 2: Prepare Features and Target
    print("\n[Step 2] Preparing features and target...")
    X, y, feature_names = prepare_features_target(df)
    print(f"Feature shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    
    # Step 3: Initialize and train model
    print("\n[Step 3] Initializing Logistic Regression model...")
    ph_model = PHLogisticRegression(random_state=42)
    ph_model.feature_names = feature_names
    
    # Prepare data (split and scale)
    X_train, X_test, y_train, y_test = ph_model.prepare_data(X, y, test_size=0.2)
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    
    # Train with grid search for best parameters
    print("\n[Step 4] Training model with hyperparameter tuning...")
    ph_model.train_with_grid_search(X_train, y_train, cv=5)
    
    # Step 5: Evaluate model
    print("\n[Step 5] Evaluating model...")
    metrics = ph_model.evaluate(X_test, y_test, show_plots=True)
    
    # Step 6: Cross-validation
    print("\n[Step 6] Performing cross-validation...")
    X_scaled = ph_model.scaler.fit_transform(X)
    ph_model.cross_validate(X_scaled, y, cv=5)
    
    # Step 7: Save model
    print("\n[Step 7] Saving model...")
    ph_model.save_model('ph_logistic_model.joblib')
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    
    return ph_model, metrics


if __name__ == "__main__":
    model, metrics = main()
