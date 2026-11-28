
import json
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


SEED = 42

ROOT = Path(__file__).resolve().parent
RAW_DATA = ROOT / "data/raw/fuel_consumption.csv"
PROCESSED = ROOT / "data/processed"
RESULTS = ROOT / "results"

PROCESSED.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

TARGET = "Combined (L/100 km)"

NUMERIC_FEATURES = [
    "Model year",
    "Engine size (L)",
    "Cylinders",
    "Engine size per cylinder"
]

CATEGORICAL_FEATURES = [
    "Make",
    "Model",
    "Vehicle class",
    "Transmission",
    "Fuel type"
]

EXCLUDED_FEATURES = [
    "City (L/100 km)",
    "Highway (L/100 km)",
    "Combined (mpg)",
    "CO2 emissions (g/km)",
    "CO2 rating",
    "Smog rating"
]


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def main():

    print("Starting individual project data pipeline...")

    df = pd.read_csv(
        RAW_DATA,
        encoding="latin1"
    )

    df.columns = df.columns.str.strip()

    original_shape = df.shape

    missing_before = {
        column: int(value)
        for column, value in df.isna().sum().items()
    }

    duplicate_count = int(
        df.duplicated().sum()
    )

    print(f"Original dataset shape: {original_shape}")
    print(f"Duplicate rows: {duplicate_count}")

    required_columns = [
        feature for feature in NUMERIC_FEATURES
        if feature != "Engine size per cylinder"
    ] + CATEGORICAL_FEATURES + [TARGET]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df = df.drop_duplicates().copy()

    df = df.dropna(
        subset=[TARGET]
    )

    # Validate numerical values.
    for column in [
        "Model year",
        "Engine size (L)",
        "Cylinders",
        TARGET
    ]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.dropna(subset=[TARGET])

    if (df[TARGET] <= 0).any():
        raise ValueError(
            "Invalid fuel consumption target."
        )

    # Feature engineering.
    valid_cylinders = df["Cylinders"].replace(
        0,
        np.nan
    )

    df["Engine size per cylinder"] = (
        df["Engine size (L)"] /
        valid_cylinders
    )

    # Use only explicitly selected features.
    features = (
        NUMERIC_FEATURES +
        CATEGORICAL_FEATURES
    )

    X = df[features].copy()
    y = df[TARGET].astype("float32")

    # Remove identical feature-target records
    # before splitting.
    selected = X.copy()
    selected[TARGET] = y

    before_deduplication = len(selected)

    selected = selected.drop_duplicates()

    removed_selected_duplicates = (
        before_deduplication - len(selected)
    )

    X = selected[features]
    y = selected[TARGET]

    # Reproducible train, validation and test splits.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=SEED
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=SEED
    )

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
                dtype=np.float32
            )
        )
    ])

    preprocessor = ColumnTransformer([
        (
            "numeric",
            numeric_pipeline,
            NUMERIC_FEATURES
        ),
        (
            "categorical",
            categorical_pipeline,
            CATEGORICAL_FEATURES
        )
    ])

    # Fit exclusively on the training split.
    X_train_processed = preprocessor.fit_transform(
        X_train
    ).astype(np.float32)

    X_val_processed = preprocessor.transform(
        X_val
    ).astype(np.float32)

    X_test_processed = preprocessor.transform(
        X_test
    ).astype(np.float32)

    splits = {
        "train": (X_train_processed, y_train),
        "validation": (X_val_processed, y_val),
        "test": (X_test_processed, y_test)
    }

    split_sizes = {}

    for name, (inputs, targets) in splits.items():

        targets = targets.to_numpy(
            dtype=np.float32
        )

        assert np.isfinite(inputs).all()
        assert np.isfinite(targets).all()
        assert len(inputs) == len(targets)

        np.savez_compressed(
            PROCESSED / f"{name}.npz",
            X=inputs,
            y=targets
        )

        split_sizes[name] = len(targets)

        print(
            f"{name}: "
            f"X={inputs.shape}, "
            f"y={targets.shape}"
        )

    # Save original split indices.
    split_indices = pd.concat([
        pd.DataFrame({
            "row_index": X_train.index,
            "split": "train"
        }),
        pd.DataFrame({
            "row_index": X_val.index,
            "split": "validation"
        }),
        pd.DataFrame({
            "row_index": X_test.index,
            "split": "test"
        })
    ], ignore_index=True)

    assert split_indices["row_index"].is_unique

    split_indices.to_csv(
        PROCESSED / "split_indices.csv",
        index=False
    )

    joblib.dump(
        preprocessor,
        PROCESSED / "preprocessor.joblib"
    )

    feature_names = (
        preprocessor.get_feature_names_out()
        .tolist()
    )

    with open(
        PROCESSED / "feature_names.json",
        "w"
    ) as file:

        json.dump(
            feature_names,
            file,
            indent=4
        )

    validation_report = {
        "project": "AI-Based Vehicle Fuel Consumption Prediction",
        "seed": SEED,
        "source_file": RAW_DATA.name,
        "source_sha256": file_hash(RAW_DATA),
        "original_rows": int(original_shape[0]),
        "original_columns": int(original_shape[1]),
        "missing_values_before": missing_before,
        "original_duplicate_rows": duplicate_count,
        "selected_duplicate_rows_removed": (
            removed_selected_duplicates
        ),
        "final_rows": len(selected),
        "target": TARGET,
        "target_unit": "L/100 km",
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "excluded_features": EXCLUDED_FEATURES,
        "processed_feature_count": (
            X_train_processed.shape[1]
        ),
        "split_sizes": split_sizes,
        "preprocessor_fitted_on": "training split only",
        "split_overlap": False,
        "all_processed_values_finite": True
    }

    with open(
        RESULTS / "data_validation.json",
        "w"
    ) as file:

        json.dump(
            validation_report,
            file,
            indent=4
        )

    print("\nData validation report:")

    print(
        json.dumps(
            validation_report,
            indent=4
        )
    )

    print("\nData pipeline completed successfully.")


if __name__ == "__main__":
    main()
