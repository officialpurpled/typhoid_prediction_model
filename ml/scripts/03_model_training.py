from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import accuracy_score

# =====================================
# PATHS
# =====================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "dataset" / "processed" / "typhoid_ready.csv"

MODEL_DIR = BASE_DIR / "ml" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# =====================================
# LOAD DATA
# =====================================

df = pd.read_csv(DATA_PATH)

# =====================================
# ENCODE CATEGORICAL COLUMNS
# =====================================

categorical_columns = df.select_dtypes(include=["object", "string"]).columns

print("Categorical Columns:")
print(categorical_columns)

label_encoders = {}

for column in categorical_columns:
    encoder = LabelEncoder()
    df[column] = encoder.fit_transform(df[column].astype(str))
    label_encoders[column] = encoder

# =====================================
# FEATURES & TARGET
# =====================================
print(df.dtypes)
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
    stratify=y
)

# =====================================
# MODELS
# =====================================

models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=1000
    ),

    "Naive Bayes": GaussianNB()
}

best_model = None
best_accuracy = 0

print("\nMODEL RESULTS")
print("=" * 50)

for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print(f"{name:<25} {accuracy:.4f}")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_name = name

#+++++++++++++++++++++++
from sklearn.metrics import classification_report, confusion_matrix

best_predictions = best_model.predict(X_test)

print("\nClassification Report")
print(classification_report(
  y_test,
  best_predictions,
  zero_division=0
))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, best_predictions))

# =====================================
# SAVE MODEL
# =====================================

joblib.dump(best_model, MODEL_DIR / "typhoid_model.pkl")

joblib.dump(label_encoders, MODEL_DIR / "label_encoders.pkl")

joblib.dump(X.columns.tolist(), MODEL_DIR / "features.pkl")

print("\n==============================")
print(f"Best Model : {best_name}")
print(f"Accuracy   : {best_accuracy:.4f}")
print("==============================")
print("\nModel Saved Successfully!")
