from pathlib import Path
import joblib
import pandas as pd

# =====================================
# PATHS
# =====================================

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_DIR = BASE_DIR / "ml" / "models"

model = joblib.load(MODEL_DIR / "typhoid_model.pkl")
encoders = joblib.load(MODEL_DIR / "label_encoders.pkl")
features = joblib.load(MODEL_DIR / "features.pkl")

# =====================================
# ENCODE INPUT
# =====================================

for column, encoder in encoders.items():

    # Skip the target column
    if column == "Typhoid Status":
        continue

    value = str(input_df.at[0, column]).strip()

    if value not in encoder.classes_:
        print(f"Unknown value '{value}' for column '{column}'")
        print("Allowed values:", list(encoder.classes_))
        exit()

    input_df[column] = encoder.transform([value])[0]

print(encoders["Ongoing Infection in Society"].classes_)
# Arrange columns in correct order
input_df = input_df[features]

# =====================================
# PREDICT
# =====================================

prediction = model.predict(input_df)[0]

probability = model.predict_proba(input_df)[0]

print("\nProbability Breakdown")
print("=" * 40)

classes = encoders["Typhoid Status"].inverse_transform(range(len(probability)))

for disease, prob in zip(classes, probability):
    print(f"{disease:<30} {prob*100:.2f}%")

confidence = max(probability) * 100

# Decode prediction
prediction_label = encoders["Typhoid Status"].inverse_transform([prediction])[0]

print("=" * 50)
print("Prediction Result")
print("=" * 50)

print(f"Prediction : {prediction_label}")
print(f"Confidence : {confidence:.2f}%")