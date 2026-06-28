from pathlib import Path
import pandas as pd

# ============================
# Paths
# ============================

BASE_DIR = Path(__file__).resolve().parents[2]

RAW_DATA = BASE_DIR / "dataset" / "processed" / "typhoid_clean.csv"

OUTPUT = BASE_DIR / "dataset" / "processed" / "typhoid_ready.csv"

# ============================
# Load Dataset
# ============================

df = pd.read_csv(RAW_DATA)

# ============================
# Drop Complications Column
# ============================

df.drop(columns=["Complications"], inplace=True)

# ============================
# Fill Missing Values
# ============================

df["Gastrointestinal Symptoms"] = df["Gastrointestinal Symptoms"].fillna("No Symptoms")

df["Neurological Symptoms"] = df["Neurological Symptoms"].fillna("No Symptoms")

df["Ongoing Infection in Society"] = df["Ongoing Infection in Society"].fillna("No Outbreak")

# ============================
# Save Dataset
# ============================

df.to_csv(OUTPUT, index=False)

print("Cleaning Complete ✅")
print(df.shape)