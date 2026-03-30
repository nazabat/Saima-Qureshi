"""
pH Logistic Regression Model
Classifies water samples as:
  - Acidic       (pH < 7)  → Label 0
  - Alkaline/Neutral (pH >= 7) → Label 1
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

# ── 1. Load dataset ──────────────────────────────────────────────────────────
DATA_PATH = "data/water_ph_data.csv"

df = pd.read_csv(DATA_PATH)

print("=" * 55)
print("  pH Water Classification — Logistic Regression")
print("=" * 55)
print(f"\nDataset shape : {df.shape}")
print("\nFirst 5 rows:")
print(df.head())
print("\nLabel distribution (0=Acidic, 1=Alkaline/Neutral):")
print(df["Label"].value_counts())

# ── 2. Feature / target split ────────────────────────────────────────────────
FEATURES = ["pH", "Conductivity", "Temperature"]
TARGET = "Label"

X = df[FEATURES].values
y = df[TARGET].values

# ── 3. Train / test split ────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── 4. Feature scaling ───────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ── 5. Train Logistic Regression model ──────────────────────────────────────
model = LogisticRegression(random_state=42, max_iter=1000)
model.fit(X_train_scaled, y_train)

# ── 6. Evaluate ──────────────────────────────────────────────────────────────
y_pred = model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)
report = classification_report(
    y_test, y_pred, target_names=["Acidic (pH<7)", "Alkaline/Neutral (pH≥7)"]
)
cm = confusion_matrix(y_test, y_pred)

print("\n" + "─" * 55)
print(f"  Test Accuracy : {accuracy * 100:.2f}%")
print("─" * 55)
print("\nClassification Report:")
print(report)

# ── 7. Confusion matrix plot ─────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("pH Water Classification — Logistic Regression", fontsize=14)

# Confusion matrix heat-map
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Acidic", "Alkaline/Neutral"],
    yticklabels=["Acidic", "Alkaline/Neutral"],
    ax=axes[0],
)
axes[0].set_xlabel("Predicted Label")
axes[0].set_ylabel("True Label")
axes[0].set_title("Confusion Matrix")

# pH value distribution coloured by class
colors = ["#e74c3c", "#2980b9"]
labels_str = ["Acidic (pH < 7)", "Alkaline/Neutral (pH ≥ 7)"]
for label, color, label_str in zip([0, 1], colors, labels_str):
    subset = df[df["Label"] == label]["pH"]
    axes[1].hist(subset, bins=20, alpha=0.7, color=color, label=label_str)

axes[1].axvline(x=7, color="black", linestyle="--", linewidth=1.5, label="pH = 7")
axes[1].set_xlabel("pH Value")
axes[1].set_ylabel("Count")
axes[1].set_title("pH Distribution by Class")
axes[1].legend()

plt.tight_layout()
plt.savefig("ph_classification_results.png", dpi=150, bbox_inches="tight")
plt.show()
print("\nPlot saved to: ph_classification_results.png")

# ── 8. Single-sample prediction helper ───────────────────────────────────────
def predict_sample(ph_value: float, conductivity: float = 300.0, temperature: float = 25.0) -> str:
    """Predict whether a water sample is Acidic or Alkaline/Neutral."""
    sample = np.array([[ph_value, conductivity, temperature]])
    sample_scaled = scaler.transform(sample)
    prediction = model.predict(sample_scaled)[0]
    probability = model.predict_proba(sample_scaled)[0]
    label = "Alkaline/Neutral (pH ≥ 7)" if prediction == 1 else "Acidic (pH < 7)"
    confidence = probability[prediction] * 100
    return f"pH={ph_value:.2f} → {label}  (confidence: {confidence:.1f}%)"


print("\n" + "─" * 55)
print("  Sample Predictions")
print("─" * 55)
for ph in [2.5, 5.8, 6.9, 7.0, 7.4, 9.1, 12.0]:
    print(predict_sample(ph))
