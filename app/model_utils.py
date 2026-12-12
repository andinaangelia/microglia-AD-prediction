import numpy as np
import pandas as pd
import joblib
import __main__

from pathlib import Path
from sklearn.base import BaseEstimator, TransformerMixin


class AdjustedGeneSelector(BaseEstimator, TransformerMixin):

    def __init__(self, k=100, chunk_size=2048):
        self.k = k
        self.chunk_size = chunk_size

    def fit(self, X, y, covariates):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=float)

        covariates = pd.DataFrame(covariates).reset_index(drop=True)

        if len(X) != len(y) or len(X) != len(covariates):
            raise ValueError(
                "X, y, and covariates must have matching rows."
            )

        if covariates[["dataset_id", "sex"]].isna().any().any():
            raise ValueError("Missing dataset or sex covariates.")

        nuisance = pd.get_dummies(
            covariates[["dataset_id", "sex"]].astype("category"),
            drop_first=True,
            dtype=float
        ).to_numpy(dtype=float)

        design = np.column_stack([np.ones(len(y)), y, nuisance])

        if np.linalg.matrix_rank(design) < design.shape[1]:
            raise ValueError(
                "Design matrix is rank-deficient. "
                "Check disease, dataset, and sex."
            )

        if len(y) <= design.shape[1]:
            raise ValueError(
                "Insufficient donors for adjusted gene selection."
            )

        design_pinv = np.linalg.pinv(design)
        coefficients = design_pinv @ X

        disease_effect = coefficients[1, :]

        variance_multiplier = (
            design_pinv @ design_pinv.T
        )[1, 1]

        residual_sum_squares = np.empty(
            X.shape[1], dtype=float
        )

        for start in range(0, X.shape[1], self.chunk_size):

            stop = min(start + self.chunk_size, X.shape[1])

            residuals = (
                X[:, start:stop]
                - design @ coefficients[:, start:stop]
            )

            residual_sum_squares[start:stop] = np.sum(
                residuals ** 2, axis=0
            )

        degrees_freedom = len(y) - design.shape[1]

        residual_variance = (
            residual_sum_squares / degrees_freedom
        )

        standard_errors = np.sqrt(
            np.maximum(
                residual_variance * variance_multiplier,
                1e-20
            )
        )

        self.scores_ = np.abs(
            disease_effect / standard_errors
        )

        self.disease_effects_ = disease_effect

        self.selected_indices_ = np.argsort(
            self.scores_
        )[-min(self.k, X.shape[1]):]

        self.n_features_in_ = X.shape[1]

        return self

    def transform(self, X):
        X = np.asarray(X)
        return X[:, self.selected_indices_]

    def get_support(self, indices=False):

        if indices:
            return self.selected_indices_

        support = np.zeros(
            self.n_features_in_, dtype=bool
        )

        support[self.selected_indices_] = True

        return support

# ==================================================
# MODEL LOADING
# ==================================================

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "models"

RF_MODEL_PATH = MODEL_DIR / "random_forest.joblib"
EN_MODEL_PATH = MODEL_DIR / "elastic_net.joblib"


def load_models():

    import __main__

    # Register the custom transformer class before unpickling
    __main__.AdjustedGeneSelector = AdjustedGeneSelector

    rf_model = joblib.load(RF_MODEL_PATH)
    en_model = joblib.load(EN_MODEL_PATH)

    return {
        "Random Forest": rf_model,
        "Elastic Net": en_model
    }


# ==================================================
# DONOR-LEVEL PREDICTION
# ==================================================

def predict_donors(X, donor_ids, models):

    results = pd.DataFrame({
        "donor_id": donor_ids
    })

    for model_name, model in models.items():

        predictions = model.predict(X)
        probabilities = model.predict_proba(X)

        classes = model.classes_
        ad_index = np.where(classes == 1)[0][0]

        results[f"{model_name}_prediction"] = np.where(
            predictions == 1,
            "AD",
            "Control"
        )

        results[f"{model_name}_AD_score"] = (
            probabilities[:, ad_index]
        )

    return results


# ==================================================
# PREDICTION OUTPUT VALIDATION
# ==================================================

def validate_predictions(results, expected_donors):

    required_columns = [
        "donor_id",
        "Random Forest_prediction",
        "Random Forest_AD_score",
        "Elastic Net_prediction",
        "Elastic Net_AD_score"
    ]

    errors = []

    # Check required columns
    missing_columns = [
        col for col in required_columns
        if col not in results.columns
    ]

    if missing_columns:
        errors.append(f"Missing output columns: {missing_columns}")

    if errors:
        return False, errors

    # Check number of predictions
    if len(results) != expected_donors:
        errors.append("Unexpected number of prediction rows.")

    # Check donor IDs
    if results["donor_id"].isna().any():
        errors.append("Missing donor IDs in prediction output.")

    if results["donor_id"].duplicated().any():
        errors.append("Duplicate donor IDs in prediction output.")

    # Check predicted classes
    valid_classes = {"AD", "Control"}

    for column in [
        "Random Forest_prediction",
        "Elastic Net_prediction"
    ]:
        if not results[column].isin(valid_classes).all():
            errors.append(f"Invalid predicted classes in {column}.")

    # Check AD scores
    for column in [
        "Random Forest_AD_score",
        "Elastic Net_AD_score"
    ]:
        scores = pd.to_numeric(results[column], errors="coerce")

        if not np.isfinite(scores).all():
            errors.append(f"Non-finite values in {column}.")

        elif not scores.between(0, 1).all():
            errors.append(f"Scores outside [0, 1] in {column}.")

    return len(errors) == 0, errors
