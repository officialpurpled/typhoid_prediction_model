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
# SAMPLE PATIENT
# =====================================

patient = {
    "Age": 25,
    "Gender": "Male",
    "Location": "Urban",
    "Socioeconomic Status": "Middle",
    "Water Source Type": "Tap",
    "Sanitation Facilities": "Proper",
    "Hand Hygiene": "Yes",
    "Consumption of Street Food": "No",
    "Fever Duration (Days)": 6,
    "Gastrointestinal Symptoms": "No Symptoms",
    "Neurological Symptoms": "No Symptoms",
    "Skin Manifestations": "No",
    "White Blood Cell Count": 7500,
    "Platelet Count": 250000,
    "Blood Culture Result": "Negative",
    "Widal Test": "Low O & H Antibody",
    "Typhidot Test": "Negative",
    "Typhoid Vaccination Status": "Received",
    "Previous History of Typhoid": "No",
    "Weather Condition": "Moderate",
    "Ongoing Infection in Society": "No Outbreak",
}

# =====================================
# CREATE DATAFRAME
# =====================================

input_df = pd.DataFrame([patient])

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