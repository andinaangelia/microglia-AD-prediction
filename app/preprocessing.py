import numpy as np
import pandas as pd

from validation import EXPECTED_FEATURES


def prepare_model_input(df):

    donor_ids = df["donor_id"].astype(str).reset_index(drop=True)

    X = df.loc[:, EXPECTED_FEATURES].copy()

    X = X.to_numpy(dtype=np.float64)

    if X.shape[1] != len(EXPECTED_FEATURES):
        raise ValueError("Unexpected number of expression features.")

    if not np.isfinite(X).all():
        raise ValueError("Expression matrix contains non-finite values.")

    return donor_ids, X
