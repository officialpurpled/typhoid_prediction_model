from pathlib import Path
import pandas as pd

# Define the dataset path using pathlib
BASE_DIR = Path(__file__).resolve().parents[2]
DATASET_PATH = BASE_DIR / "dataset" / "raw" / "typhoid_dataset.csv"

print("Loading dataset from:")
print(DATASET_PATH)

# Try to load the dataset
try:
    df = pd.read_csv(DATASET_PATH)
    print("\nDataset loaded successfully!")
    print("=" * 60)
    print("First Five Rows:")
    print("=" * 60)
    print(df.head())

    print("\nDataset Shape:")
    print("=" * 60)
    print(df.shape)

    print("\nColumn Names:")
    print("=" * 60)
    print(df.columns.tolist())

    print("\nData Types:")
    print("=" * 60)
    print(df.dtypes)

    print("\nMissing Values:")
    print("=" * 60)
    print(df.isnull().sum())

    print("\nDuplicate Records:")
    print("=" * 60)
    print(df.duplicated().sum())

    print("\nTarget Distribution:")
    print("=" * 60)
    print(df["Typhoid Status"].value_counts())
except FileNotFoundError as e:
    print("File not found. Check the path again.")
    print(e)
except pd.errors.EmptyDataError:
    print("File is empty. Check the file content.")
except Exception as e:
    print("An error occurred while loading the dataset:")
    print(e)