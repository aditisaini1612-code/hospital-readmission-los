"""Baseline ML training and patient-separated evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix,
    mean_absolute_error, mean_squared_error, precision_score, r2_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import LOS_FEATURES, READMISSION_FEATURES, available_features

CATEGORICAL_COLUMNS = {
    "age", "admission_type_id", "admission_source_id", "discharge_disposition_id",
    "diag_1", "diag_2", "diag_3", "max_glu_serum", "A1Cresult", "insulin", "diabetesMed",
}


def _make_preprocessor(frame: pd.DataFrame, features: list[str], scale_numeric: bool) -> ColumnTransformer:
    # Numeric-looking codes such as admission_type_id are labels, not quantities.
    categorical = [name for name in features if name in CATEGORICAL_COLUMNS or not pd.api.types.is_numeric_dtype(frame[name])]
    numeric = [name for name in features if name not in categorical]
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    numeric_pipeline = Pipeline(numeric_steps)
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric),
        ("categorical", categorical_pipeline, categorical),
    ], remainder="drop")


def train_models(frame: pd.DataFrame) -> dict:
    """Fit readmission and LOS models; split by patient to reduce leakage."""
    readmit_features = available_features(frame, READMISSION_FEATURES)
    los_features = available_features(frame, LOS_FEATURES)
    if len(readmit_features) < 3 or len(los_features) < 3:
        raise ValueError("The uploaded file is missing too many model input columns.")

    groups = frame["patient_nbr"].astype(str)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(frame, groups=groups))
    train = frame.iloc[train_idx].copy()
    test = frame.iloc[test_idx].copy()

    if train["readmit_30d"].nunique() != 2 or test["readmit_30d"].nunique() != 2:
        raise ValueError("The patient-separated split did not contain both readmission classes. Try a larger dataset.")

    readmit_model = Pipeline([
        ("prep", _make_preprocessor(train, readmit_features, scale_numeric=True)),
        ("model", LogisticRegression(max_iter=700, class_weight="balanced", solver="liblinear")),
    ])
    readmit_model.fit(train[readmit_features], train["readmit_30d"])
    probabilities = readmit_model.predict_proba(test[readmit_features])[:, 1]
    predicted_labels = (probabilities >= 0.5).astype(int)
    baseline_classifier = DummyClassifier(strategy="prior")
    baseline_classifier.fit(np.zeros((len(train), 1)), train["readmit_30d"])
    baseline_probabilities = baseline_classifier.predict_proba(np.zeros((len(test), 1)))[:, 1]

    readmission_metrics = {
        "pr_auc": float(average_precision_score(test["readmit_30d"], probabilities)),
        "roc_auc": float(roc_auc_score(test["readmit_30d"], probabilities)),
        "precision": float(precision_score(test["readmit_30d"], predicted_labels, zero_division=0)),
        "recall": float(recall_score(test["readmit_30d"], predicted_labels, zero_division=0)),
        "brier": float(brier_score_loss(test["readmit_30d"], probabilities)),
        "baseline_pr_auc": float(average_precision_score(test["readmit_30d"], baseline_probabilities)),
        "confusion_matrix": confusion_matrix(test["readmit_30d"], predicted_labels).tolist(),
        "positive_rate_test": float(test["readmit_30d"].mean()),
        "features": readmit_features,
    }

    los_model = Pipeline([
        ("prep", _make_preprocessor(train, los_features, scale_numeric=False)),
        ("model", RandomForestRegressor(
            n_estimators=100, min_samples_leaf=4, max_features=0.8,
            n_jobs=-1, random_state=42,
        )),
    ])
    los_model.fit(train[los_features], train["los_days"])
    los_predictions = los_model.predict(test[los_features])
    baseline_regressor = DummyRegressor(strategy="median")
    baseline_regressor.fit(np.zeros((len(train), 1)), train["los_days"])
    los_baseline_predictions = baseline_regressor.predict(np.zeros((len(test), 1)))
    los_metrics = {
        "mae_days": float(mean_absolute_error(test["los_days"], los_predictions)),
        "rmse_days": float(np.sqrt(mean_squared_error(test["los_days"], los_predictions))),
        "r2": float(r2_score(test["los_days"], los_predictions)),
        "baseline_mae_days": float(mean_absolute_error(test["los_days"], los_baseline_predictions)),
        "features": los_features,
    }

    scored_test = test[["patient_nbr", "encounter_id", "age", "readmitted", "readmit_30d", "los_days"]].copy()
    scored_test["readmission_probability"] = probabilities
    scored_test["readmission_flag_50pct"] = predicted_labels
    scored_test["predicted_los_days"] = los_predictions
    return {
        "readmission_model": readmit_model,
        "los_model": los_model,
        "readmission_features": readmit_features,
        "los_features": los_features,
        "metrics": {"readmission": readmission_metrics, "los": los_metrics},
        "scored_test": scored_test.reset_index(drop=True),
        "test_indices": test_idx,
        "train_patients": int(groups.iloc[train_idx].nunique()),
        "test_patients": int(groups.iloc[test_idx].nunique()),
    }
