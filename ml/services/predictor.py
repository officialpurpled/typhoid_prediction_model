from pathlib import Path
import joblib
import pandas as pd

# =====================================
# LOAD EVERYTHING ONCE
# =====================================

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = BASE_DIR / "models"

model = joblib.load(MODEL_DIR / "typhoid_model.pkl")
encoders = joblib.load(MODEL_DIR / "label_encoders.pkl")
features = joblib.load(MODEL_DIR / "features.pkl")


def predict(patient):
    """
    Predict typhoid status from patient data.
    """

    input_df = pd.DataFrame([patient])

    # Encode categorical features
    for column, encoder in encoders.items():

        if column == "Typhoid Status":
            continue

        if column in input_df.columns:
            value = str(input_df.at[0, column]).strip()
            input_df[column] = encoder.transform([value])[0]

    # Arrange feature order
    input_df = input_df[features]

    # Prediction
    prediction = model.predict(input_df)[0]

    probabilities = model.predict_proba(input_df)[0]

    confidence = float(max(probabilities) * 100)

    prediction_label = encoders["Typhoid Status"].inverse_transform(
        [prediction]
    )[0]

    probability_labels = encoders["Typhoid Status"].inverse_transform(
        range(len(probabilities))
    )

    probability_dict = {
        label: round(float(prob) * 100, 2)
        for label, prob in zip(probability_labels, probabilities)
    }

    return {
        "prediction": prediction_label,
        "confidence": round(confidence, 2),
        "probabilities": probability_dict,
    }