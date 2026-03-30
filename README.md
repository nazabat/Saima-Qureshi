# pH Water Classification — Logistic Regression Model

A machine-learning project that trains a **Logistic Regression** model to classify water samples as either **Acidic** (pH < 7) or **Alkaline/Neutral** (pH ≥ 7).

---

## What It Does

| Label | Class | pH Range |
|-------|-------|----------|
| 0 | Acidic | pH < 7 |
| 1 | Alkaline / Neutral | pH ≥ 7 |

The model uses three water-quality features:

- **pH** — primary classification signal
- **Conductivity** (µS/cm) — electrical conductivity of the water
- **Temperature** (°C) — water sample temperature

---

## Results

| Metric | Score |
|--------|-------|
| Test Accuracy | **97%** |
| Precision (Acidic) | 0.94 |
| Precision (Alkaline/Neutral) | 1.00 |
| F1-Score (both classes) | 0.97 |

![pH Classification Results](ph_classification_results.png)

---

## Project Structure

```
├── data/
│   └── water_ph_data.csv        # 500-sample synthetic dataset
├── ph_logistic_regression.py    # Train, evaluate & predict
├── ph_classification_results.png
├── requirements.txt
└── README.md
```

---

## Getting Started

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train & evaluate the model

```bash
python ph_logistic_regression.py
```

The script will:
1. Load the dataset from `data/water_ph_data.csv`
2. Split it into 80% train / 20% test sets
3. Scale features with `StandardScaler`
4. Train a `LogisticRegression` model
5. Print accuracy and a full classification report
6. Save `ph_classification_results.png` (confusion matrix + pH distribution)
7. Run sample predictions across the pH range

## Sample Predictions

```
pH=2.50 → Acidic (pH < 7)             (confidence: 99.9%)
pH=5.80 → Acidic (pH < 7)             (confidence: 86.0%)
pH=7.40 → Alkaline/Neutral (pH ≥ 7)   (confidence: 64.1%)
pH=9.10 → Alkaline/Neutral (pH ≥ 7)   (confidence: 95.8%)
pH=12.00 → Alkaline/Neutral (pH ≥ 7)  (confidence: 99.9%)
```

---

## Dataset

The dataset (`data/water_ph_data.csv`) contains **500 synthetic water samples** with balanced classes (250 Acidic, 250 Alkaline/Neutral).  
It was generated using `numpy` with realistic distributions for pH, conductivity, and temperature.

---

## Requirements

- Python 3.8+
- scikit-learn ≥ 1.3
- pandas ≥ 2.0
- numpy ≥ 1.24
- matplotlib ≥ 3.7
- seaborn ≥ 0.12
