# pH Logistic Regression Model

A machine learning project for classifying water samples based on pH levels using Logistic Regression.

## Project Overview

This project trains a Logistic Regression model to classify water samples as:
- **Acidic** (pH < 7)
- **Alkaline/Neutral** (pH >= 7)

## Features Used

The model uses the following water quality features:
- Temperature (°C)
- Dissolved Oxygen (mg/L)
- Conductivity (µS/cm)
- Turbidity (NTU)
- Total Dissolved Solids (mg/L)
- Chloride (mg/L)
- Sulfate (mg/L)
- Hardness (mg/L)

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 1. Train the Model

```bash
python train_ph_model.py
```

This will:
- Generate synthetic pH data (2000 samples)
- Train a Logistic Regression model with hyperparameter tuning
- Evaluate model performance
- Save the trained model to `ph_logistic_model.joblib`
- Save evaluation plots to `ph_model_results.png`

### 2. Make Predictions

```bash
python predict_ph.py
```

Or use in your own code:

```python
from predict_ph import predict_ph_class

sample = {
    'temperature': 22.5,
    'dissolved_oxygen': 6.5,
    'conductivity': 350,
    'turbidity': 3.2,
    'total_dissolved_solids': 220,
    'chloride': 45,
    'sulfate': 80,
    'hardness': 150
}

predictions, probabilities = predict_ph_class(sample)
```

## Training with Your Own Data

This section provides detailed step-by-step instructions for training the model using your own pH data.

---

### Step 1: Prepare Your CSV Data File

Create a CSV file with your pH data. The file should contain:

**Required Columns:**
| Column Name | Description | Example Values |
|-------------|-------------|----------------|
| `temperature` | Water temperature in °C | 15.0 - 35.0 |
| `dissolved_oxygen` | Dissolved oxygen in mg/L | 4.0 - 12.0 |
| `conductivity` | Electrical conductivity in µS/cm | 100 - 800 |
| `turbidity` | Turbidity in NTU | 0.5 - 15.0 |
| `total_dissolved_solids` | TDS in mg/L | 50 - 500 |
| `chloride` | Chloride concentration in mg/L | 10 - 200 |
| `sulfate` | Sulfate concentration in mg/L | 20 - 250 |
| `hardness` | Water hardness in mg/L | 50 - 400 |
| `label` | **Target variable** (0 or 1) | 0 = Acidic, 1 = Alkaline |

**Example CSV format (`my_ph_data.csv`):**
```csv
temperature,dissolved_oxygen,conductivity,turbidity,total_dissolved_solids,chloride,sulfate,hardness,label
22.5,6.5,350,3.2,220,45,80,150,0
25.0,9.0,500,2.0,350,100,150,250,1
18.0,5.0,250,8.0,150,30,50,100,0
28.0,10.5,600,1.5,400,120,180,300,1
20.0,7.0,300,5.0,180,55,90,180,0
```

**Label Values:**
- `0` = **Acidic** (pH < 7)
- `1` = **Alkaline/Neutral** (pH >= 7)

---

### Step 2: Place Your CSV File in the Project Folder

Copy your CSV file to the project directory:
```
D:\SaimaBhabi Ph Project\
├── my_ph_data.csv          <-- Your data file
├── train_ph_model.py
├── ph_data_loader.py
├── predict_ph.py
└── ...
```

---

### Step 3: Modify the Training Script

Open `train_ph_model.py` and locate the `main()` function. Find this section (around line 188-195):

**Before (using synthetic data):**
```python
# Step 1: Generate/Load Data
print("\n[Step 1] Generating pH data...")
df = create_water_quality_ph_data(n_samples=2000, random_state=42)
```

**After (using your own data):**
```python
# Step 1: Load Your Own Data
print("\n[Step 1] Loading pH data from CSV...")
df = pd.read_csv('my_ph_data.csv')  # <-- Replace with your filename
```

---

### Step 4: Run the Training Script

Execute the training command:

```bash
python train_ph_model.py
```

The script will:
1. Load your CSV data
2. Split it into training (80%) and testing (20%) sets
3. Perform hyperparameter tuning using GridSearchCV
4. Train the best Logistic Regression model
5. Evaluate and display performance metrics
6. Save the model to `ph_logistic_model.joblib`
7. Generate evaluation plots in `ph_model_results.png`

---

### Step 5: View Training Results

After training completes, you will see output like:
```
==================================================
MODEL EVALUATION RESULTS
==================================================
Accuracy:  0.8500
Precision: 0.8600
Recall:    0.8400
F1-Score:  0.8498
ROC-AUC:   0.9200
```

---

### Alternative: Using Different Column Names

If your CSV has different column names, you can customize the training. Create a new script `train_custom.py`:

```python
import pandas as pd
from train_ph_model import PHLogisticRegression

# Load your data with custom column names
df = pd.read_csv('my_custom_data.csv')

# Define which column is the target (label)
target_column = 'ph_class'  # Your target column name

# Define columns to exclude from features
exclude_columns = ['ph_class', 'sample_id', 'date']  # Columns not used as features

# Get feature columns
feature_columns = [col for col in df.columns if col not in exclude_columns]

# Prepare data
X = df[feature_columns].values
y = df[target_column].values

# Initialize and train model
model = PHLogisticRegression(random_state=42)
model.feature_names = feature_columns

# Split and scale data
X_train, X_test, y_train, y_test = model.prepare_data(X, y, test_size=0.2)

# Train with hyperparameter tuning
print("Training model...")
model.train_with_grid_search(X_train, y_train, cv=5)

# Evaluate
print("\nEvaluating model...")
metrics = model.evaluate(X_test, y_test, show_plots=True)

# Save model
model.save_model('my_custom_model.joblib')
print("\nModel saved!")
```

Run it:
```bash
python train_custom.py
```

---

### Step 6: Make Predictions with Your Trained Model

After training, use `predict_ph.py` to predict on new samples:

```python
from predict_ph import predict_ph_class
import pandas as pd

# Single sample prediction
sample = {
    'temperature': 23.0,
    'dissolved_oxygen': 7.5,
    'conductivity': 400,
    'turbidity': 2.5,
    'total_dissolved_solids': 280,
    'chloride': 60,
    'sulfate': 100,
    'hardness': 200
}

predictions, probabilities = predict_ph_class(sample)

if predictions[0] == 1:
    print("Prediction: Alkaline/Neutral (pH >= 7)")
else:
    print("Prediction: Acidic (pH < 7)")

print(f"Confidence: {max(probabilities[0]) * 100:.1f}%")
```

---

### Step 7: Batch Predictions from CSV

To predict on multiple samples from a CSV file:

```python
import pandas as pd
from train_ph_model import PHLogisticRegression

# Load your new samples (without labels)
new_samples = pd.read_csv('new_samples_to_predict.csv')

# Load trained model
model = PHLogisticRegression()
model.load_model('ph_logistic_model.joblib')

# Scale and predict
X_new = new_samples.values
X_new_scaled = model.scaler.transform(X_new)

predictions = model.predict(X_new_scaled)
probabilities = model.predict_proba(X_new_scaled)

# Add predictions to dataframe
new_samples['prediction'] = predictions
new_samples['prediction_label'] = new_samples['prediction'].map({
    0: 'Acidic (pH<7)', 
    1: 'Alkaline (pH>=7)'
})
new_samples['confidence'] = probabilities.max(axis=1)

# Save results
new_samples.to_csv('predictions_output.csv', index=False)
print("Predictions saved to predictions_output.csv")
```

---

### Troubleshooting Common Issues

| Issue | Solution |
|-------|----------|
| `FileNotFoundError` | Make sure your CSV file is in the project directory |
| `KeyError: 'label'` | Ensure your CSV has a `label` column with values 0 or 1 |
| `ValueError: could not convert string to float` | Check that all feature columns contain numeric values only |
| Low accuracy | Try adding more training samples or different features |
| Imbalanced classes | Ensure you have roughly equal samples of acidic and alkaline |

---

### Tips for Better Results

1. **More Data**: Use at least 500+ samples for better accuracy
2. **Balanced Classes**: Try to have similar numbers of acidic and alkaline samples
3. **Clean Data**: Remove missing values and outliers before training
4. **Feature Engineering**: Add relevant features that correlate with pH
5. **Data Normalization**: The model automatically scales features, but ensure values are reasonable

---

## Files

| File | Description |
|------|-------------|
| `requirements.txt` | Python dependencies |
| `ph_data_loader.py` | Data generation and loading utilities |
| `train_ph_model.py` | Main training script |
| `predict_ph.py` | Prediction script for new samples |
| `ph_dataset.csv` | Generated training dataset (after training) |
| `ph_logistic_model.joblib` | Saved trained model (after training) |
| `ph_model_results.png` | Evaluation plots (after training) |

## Model Performance

After training, the model typically achieves:
- Accuracy: ~80-95%
- ROC-AUC: ~0.85-0.98

Performance depends on data quality and the number of samples.

## License

This project is for educational purposes.
