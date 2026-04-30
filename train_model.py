from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import joblib
import matplotlib
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from matplotlib import pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# Use a non-interactive backend so plots can be saved on any machine.
matplotlib.use("Agg")

RANDOM_STATE = 42
DEFAULT_SAMPLE_SIZE = 150_000
DATASET_FILENAME = "onlinefraud.csv"


def resolve_dataset_path(project_root: Path, cli_dataset_path: str | None) -> Path:
    """Find the dataset without hardcoding a machine-specific path."""
    candidate_paths: list[Path] = []

    if cli_dataset_path:
        candidate_paths.append(Path(cli_dataset_path).expanduser())

    env_dataset_path = os.getenv("FRAUD_DATASET_PATH")
    if env_dataset_path:
        candidate_paths.append(Path(env_dataset_path).expanduser())

    candidate_paths.extend(
        [
            project_root / "dataset" / DATASET_FILENAME,
            project_root / DATASET_FILENAME,
            Path.cwd() / DATASET_FILENAME,
            Path.cwd() / "dataset" / DATASET_FILENAME,
        ]
    )

    # Search the project folder and current working directory as a fallback.
    for base_dir in [project_root, Path.cwd()]:
        if base_dir.exists():
            for discovered_path in base_dir.rglob(DATASET_FILENAME):
                candidate_paths.append(discovered_path)

    checked_paths: list[Path] = []
    seen: set[Path] = set()
    for candidate_path in candidate_paths:
        try:
            resolved_path = candidate_path.resolve()
        except FileNotFoundError:
            resolved_path = candidate_path
        if resolved_path in seen:
            continue
        seen.add(resolved_path)
        checked_paths.append(resolved_path)
        if resolved_path.is_file():
            return resolved_path

    searched_locations = "\n".join(f"- {path}" for path in checked_paths)
    raise FileNotFoundError(
        "Could not find onlinefraud.csv.\n"
        "Place the file inside the project's dataset folder, run the script from the dataset directory, "
        "or set FRAUD_DATASET_PATH.\n"
        f"Searched locations:\n{searched_locations}"
    )


def count_rows(csv_path: Path) -> int:
    """Count data rows while ignoring the header row."""
    with csv_path.open("r", encoding="utf-8", newline="") as file_handle:
        next(file_handle, None)
        return sum(1 for _ in file_handle)


def load_dataset(csv_path: Path, sample_size: int, chunksize: int = 100_000) -> pd.DataFrame:
    """Load the dataset efficiently and sample large files down to a practical size."""
    total_rows = count_rows(csv_path)
    print(f"Dataset path: {csv_path}")
    print(f"Total rows available: {total_rows:,}")

    if total_rows <= sample_size:
        print("Dataset is within the sample limit, so the full file will be loaded.")
        return pd.read_csv(csv_path)

    print(f"Dataset is large, so a sampled training set of about {sample_size:,} rows will be used.")
    sample_ratio = sample_size / total_rows
    sampled_chunks: list[pd.DataFrame] = []

    for chunk_index, chunk in enumerate(pd.read_csv(csv_path, chunksize=chunksize), start=1):
        chunk_sample_size = max(1, int(len(chunk) * sample_ratio))
        sampled_chunk = chunk.sample(
            n=min(chunk_sample_size, len(chunk)),
            random_state=RANDOM_STATE + chunk_index,
        )
        sampled_chunks.append(sampled_chunk)
        print(f"Processed chunk {chunk_index}: kept {len(sampled_chunk):,} of {len(chunk):,} rows")

    sampled_df = pd.concat(sampled_chunks, ignore_index=True)

    if len(sampled_df) > sample_size:
        sampled_df = sampled_df.sample(n=sample_size, random_state=RANDOM_STATE).reset_index(drop=True)

    print(f"Final sampled dataset size: {len(sampled_df):,}")
    return sampled_df


def run_basic_eda(df: pd.DataFrame, output_dir: Path) -> None:
    """Print helpful summaries and save beginner-friendly EDA plots."""
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n===== BASIC EDA =====")
    print("\nFirst 5 rows:")
    print(df.head())

    print("\nDataset shape:")
    print(df.shape)

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nFraud class distribution:")
    print(df["isFraud"].value_counts())

    print("\nTransaction type distribution:")
    print(df["type"].value_counts())

    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x="isFraud", palette="Set2", hue="isFraud", legend=False)
    plt.title("Fraud vs Legit Transactions")
    plt.xlabel("isFraud")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(output_dir / "fraud_distribution.png", dpi=200)
    plt.close()

    plt.figure(figsize=(10, 5))
    sns.countplot(data=df, x="type", hue="isFraud", palette="coolwarm")
    plt.title("Transaction Type by Fraud Label")
    plt.xlabel("Transaction Type")
    plt.ylabel("Count")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(output_dir / "transaction_type_vs_fraud.png", dpi=200)
    plt.close()

    numeric_columns = df.select_dtypes(include=["number"]).columns
    correlation_matrix = df[numeric_columns].corr(numeric_only=True)

    plt.figure(figsize=(10, 8))
    sns.heatmap(correlation_matrix, cmap="Blues", linewidths=0.4)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(output_dir / "correlation_heatmap.png", dpi=200)
    plt.close()

    print(f"\nEDA plots saved in: {output_dir}")


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Clean the dataset and align features with the web form fields."""
    working_df = df.copy()

    drop_columns = ["nameOrig", "nameDest", "isFlaggedFraud", "step"]
    columns_to_drop = [column for column in drop_columns if column in working_df.columns]
    working_df = working_df.drop(columns=columns_to_drop)

    target = working_df["isFraud"]
    features = working_df.drop(columns=["isFraud"])

    # One-hot encode the transaction type for model training.
    features = pd.get_dummies(features, columns=["type"], prefix="type")

    # Ensure all values are numeric for SMOTE and the Random Forest model.
    features = features.astype(float)
    return features, target


def train_and_evaluate(
    features: pd.DataFrame,
    target: pd.Series,
    model_dir: Path,
) -> None:
    """Split the data, balance the training set with SMOTE, train, and save outputs."""
    model_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=target,
    )

    print("\n===== BEFORE SMOTE =====")
    print(y_train.value_counts())

    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

    print("\n===== AFTER SMOTE =====")
    print(pd.Series(y_train_balanced).value_counts())

    model = RandomForestClassifier(
        n_estimators=50,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train_balanced, y_train_balanced)

    predictions = model.predict(X_test)

    print("\n===== CONFUSION MATRIX =====")
    cm = confusion_matrix(y_test, predictions)
    print(cm)

    print("\n===== CLASSIFICATION REPORT =====")
    report = classification_report(y_test, predictions)
    print(report)

    joblib.dump(model, model_dir / "fraud_model.pkl")
    with (model_dir / "features.json").open("w", encoding="utf-8") as file_handle:
        json.dump(features.columns.tolist(), file_handle, indent=2)

    with (model_dir / "classification_report.txt").open("w", encoding="utf-8") as file_handle:
        file_handle.write(report)

    display = ConfusionMatrixDisplay(confusion_matrix=cm)
    display.plot(cmap="Reds")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(model_dir / "confusion_matrix.png", dpi=200)
    plt.close()

    print("\nSaved files:")
    print(f"- {model_dir / 'fraud_model.pkl'}")
    print(f"- {model_dir / 'features.json'}")
    print(f"- {model_dir / 'classification_report.txt'}")
    print(f"- {model_dir / 'confusion_matrix.png'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the online payment fraud detection model.")
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Optional custom path to onlinefraud.csv",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=DEFAULT_SAMPLE_SIZE,
        help="Maximum number of rows to use for training",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    model_dir = project_root / "model"
    eda_output_dir = project_root / "ml" / "outputs"

    dataset_path = resolve_dataset_path(project_root, args.dataset)
    dataset_df = load_dataset(dataset_path, sample_size=args.sample_size)
    run_basic_eda(dataset_df, eda_output_dir)

    features, target = prepare_features(dataset_df)
    print("\nFinal feature columns:")
    print(features.columns.tolist())

    train_and_evaluate(features, target, model_dir)
    print("\nTraining complete.")


if __name__ == "__main__":
    main()
