from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

# =====================================
# PATHS
# =====================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "dataset" / "processed" / "typhoid_ready.csv"

MODEL_PATH = BASE_DIR / "ml" / "models" / "typhoid_model.pkl"

OUTPUT_DIR = BASE_DIR / "ml" / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =====================================
# LOAD DATA
# =====================================

df = pd.read_csv(DATA_PATH)

# =====================================
# ENCODE DATA
# =====================================

for column in df.select_dtypes(include=["object", "string"]).columns:
    encoder = LabelEncoder()
    df[column] = encoder.fit_transform(df[column].astype(str))

X = df.drop("Typhoid Status", axis=1)
y = df["Typhoid Status"]

# =====================================
# TRAIN TEST SPLIT
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

# =====================================
# LOAD MODEL
# =====================================

model = joblib.load(MODEL_PATH)

predictions = model.predict(X_test)

# =====================================
# CLASSIFICATION REPORT
# =====================================

report = classification_report(
    y_test,
    predictions,
    zero_division=0
)

print(report)

with open(OUTPUT_DIR / "classification_report.txt", "w") as file:
    file.write(report)

# =====================================
# CONFUSION MATRIX
# =====================================

cm = confusion_matrix(y_test, predictions)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)

disp.plot(cmap="Blues")

plt.title("Confusion Matrix")

plt.savefig(OUTPUT_DIR / "confusion_matrix.png")

plt.close()

print("\nEvaluation Complete!")
print("Results saved inside ml/outputs/")
