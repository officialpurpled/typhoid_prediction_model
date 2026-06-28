from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]

DATA = BASE_DIR / "dataset" / "processed" / "typhoid_clean.csv"

df = pd.read_csv(DATA)

print("=" * 80)
print("COLUMN VALUE ANALYSIS")
print("=" * 80)

for column in df.columns:

    print(f"\n{'='*60}")
    print(f"Column: {column}")
    print(f"{'='*60}")

    print(df[column].value_counts(dropna=False))

    print("\n")