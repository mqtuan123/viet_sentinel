import pandas as pd
from pathlib import Path


# Project root directory
ROOT_DIR = Path(__file__).resolve().parents[2]

# Processed dataset directory
DATA_DIR = ROOT_DIR / "data" / "processed"

DATASETS = [
    "preprocessed_train.csv",
    "preprocessed_val.csv",
    "preprocessed_test.csv",
]


def validate_dataset(filename: str) -> bool:
    path = DATA_DIR / filename

    print("\n" + "=" * 60)
    print(f"VALIDATING: {filename}")
    print("=" * 60)

    # Check file existence
    if not path.exists():
        print(f"[ERROR] File not found: {path}")
        return False

    # Load dataset
    df = pd.read_csv(path)

    # Check required columns
    required_columns = ["text", "label", "text_clean"]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        print(f"[ERROR] Missing columns: {missing_columns}")
        return False

    # 1. Dataset information
    print("\n[1] Dataset Information")
    print("Shape:", df.shape)
    print("Number of samples:", len(df))

    # 2. Missing values
    print("\n[2] Missing Values")
    print(df[required_columns].isnull().sum())

    # 3. Empty text
    print("\n[3] Empty Text")

    empty_original = (
        df["text"].fillna("").astype(str).str.strip() == ""
    ).sum()

    empty_clean = (
        df["text_clean"].fillna("").astype(str).str.strip() == ""
    ).sum()

    print("Empty original text:", empty_original)
    print("Empty cleaned text:", empty_clean)

    # 4. Label distribution
    print("\n[4] Label Distribution")
    print(df["label"].value_counts(dropna=False))

    print("\nLabel percentage:")
    print(
        (df["label"].value_counts(normalize=True, dropna=False) * 100)
        .round(2)
    )

    # 5. Duplicate text
    print("\n[5] Duplicate Text")

    duplicate_original = df["text"].duplicated().sum()
    duplicate_clean = df["text_clean"].duplicated().sum()

    print("Duplicate original text:", duplicate_original)
    print("Duplicate cleaned text:", duplicate_clean)

    # 6. Random samples
    print("\n[6] Random Samples")

    print(
        df[["text", "text_clean", "label"]]
        .sample(min(10, len(df)), random_state=42)
        .to_string(index=False)
    )

    # 7. Basic validation status
    has_missing = df[required_columns].isnull().any().any()
    has_empty = empty_clean > 0

    print("\n[7] Validation Result")

    if has_missing or has_empty:
        print("[WARNING] Dataset needs further inspection.")
        return False

    print("[OK] Dataset passed basic validation.")
    return True


def main():
    results = {}

    for filename in DATASETS:
        results[filename] = validate_dataset(filename)

    print("\n" + "=" * 60)
    print("FINAL VALIDATION SUMMARY")
    print("=" * 60)

    for filename, status in results.items():
        result = "PASSED" if status else "FAILED"
        print(f"{filename}: {result}")

    if all(results.values()):
        print("\nAll datasets passed basic validation.")
    else:
        print("\nSome datasets need further inspection.")


if __name__ == "__main__":
    main()
