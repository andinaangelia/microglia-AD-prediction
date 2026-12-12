from pathlib import Path
import pandas as pd
import numpy as np
import json


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

APP_DIR = Path(__file__).resolve().parent
METADATA_DIR = APP_DIR / "metadata"

MANIFEST_PATH = METADATA_DIR / "feature_manifest.csv"
CONFIG_PATH = METADATA_DIR / "model_config.json"


# --------------------------------------------------
# LOAD FEATURE MANIFEST
# --------------------------------------------------

feature_manifest = pd.read_csv(MANIFEST_PATH)

EXPECTED_FEATURES = feature_manifest["feature_id"].astype(str).tolist()

with open(CONFIG_PATH, "r") as f:
    MODEL_CONFIG = json.load(f)

ID_COLUMN = MODEL_CONFIG["input"]["identifier_column"]

OPTIONAL_METADATA = MODEL_CONFIG["input"]["optional_metadata"]


# --------------------------------------------------
# VALIDATE UPLOADED EXPRESSION DATA
# --------------------------------------------------

def validate_expression_data(df):

    errors = []
    warnings = []

    if not isinstance(df, pd.DataFrame):
        return False, ["Input must be a pandas DataFrame."], warnings, None

    # Check duplicate column names
    if df.columns.duplicated().any():
        duplicates = df.columns[df.columns.duplicated()].tolist()
        errors.append(f"Duplicate column names: {duplicates[:10]}")

    # Check donor identifier
    if ID_COLUMN not in df.columns:
        errors.append(f"Missing required identifier column: {ID_COLUMN}")

    # Check expected genes
    available_features = set(df.columns)
    expected_features = set(EXPECTED_FEATURES)

    missing_features = expected_features - available_features

    if missing_features:
        errors.append(
            f"Missing {len(missing_features)} required genes. "
            f"Examples: {list(missing_features)[:10]}"
        )

    # Stop if structural errors exist
    if errors:
        return False, errors, warnings, None

    # Check donor IDs
    if df[ID_COLUMN].isna().any():
        errors.append("Missing donor IDs.")

    if df[ID_COLUMN].duplicated().any():
        errors.append("Duplicate donor IDs detected.")

    # Extract features in exact training order
    X = df.loc[:, EXPECTED_FEATURES].copy()

    # Check numeric values
    X = X.apply(pd.to_numeric, errors="coerce")

    if X.isna().any().any():
        errors.append("Expression matrix contains missing or non-numeric values.")

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        errors.append("Expression matrix contains infinite values.")

    # Check metadata
    for column in OPTIONAL_METADATA:
        if column not in df.columns:
            warnings.append(f"Optional metadata column '{column}' not provided.")

    if errors:
        return False, errors, warnings, None

    return True, errors, warnings, X
