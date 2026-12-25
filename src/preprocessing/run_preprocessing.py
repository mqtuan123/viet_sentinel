
import pandas as pd
from pathlib import Path
from tqdm import tqdm

from src.preprocessing.pipeline import preprocess_text


# Project root directory
ROOT_DIR = Path(__file__).resolve().parents[2]

# Input and output directories
RAW_DIR = ROOT_DIR / "data" / "processed"
OUTPUT_DIR = ROOT_DIR / "data" / "processed"

# Dataset files
DATASETS = [
    "train.csv",
    "val.csv",
    "test.csv",
]


def preprocess_dataset(filename: str):
    input_path = RAW_DIR / filename

    output_name = f"preprocessed_{filename}"
    output_path = OUTPUT_DIR / output_name

    print(f"\nProcessing: {filename}")

    # Read dataset
    df = pd.read_csv(input_path)

    # Validate required columns
    if "text" not in df.columns:
        raise ValueError(
            f"Dataset {filename} does not contain 'text' column"
        )

    if "label" not in df.columns:
        raise ValueError(
            f"Dataset {filename} does not contain 'label' column"
        )

    # Preprocess text
    tqdm.pandas(desc="Preprocessing")

    df["text_clean"] = df["text"].progress_apply(
        preprocess_text
    )

    # Create output directory
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save processed dataset
    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"Saved: {output_path}")
    print(f"Shape: {df.shape}")

    return df


def main():
    for filename in DATASETS:
        preprocess_dataset(filename)

    print("\nAll datasets processed successfully!")


if __name__ == "__main__":
    main()
