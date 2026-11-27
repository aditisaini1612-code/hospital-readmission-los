"""Dataset loading, validation, and target preparation."""

from __future__ import annotations

from io import BytesIO
import pandas as pd

REQUIRED_COLUMNS = {"patient_nbr", "encounter_id", "readmitted", "time_in_hospital"}

# Readmission is scored at discharge, when the stay information is known.
READMISSION_FEATURES = [
    "age", "admission_type_id", "admission_source_id", "discharge_disposition_id",
    "time_in_hospital", "number_outpatient", "number_emergency", "number_inpatient",
    "num_lab_procedures", "num_procedures", "num_medications", "number_diagnoses",
    "max_glu_serum", "A1Cresult", "insulin", "diabetesMed",
]

# LOS is scored at admission, so use only basic admission and prior-history fields.
LOS_FEATURES = [
    "age", "admission_type_id", "admission_source_id", "diag_1",
    "number_outpatient", "number_emergency", "number_inpatient",
]


class DatasetError(ValueError):
    """Raised when an uploaded file is not the expected encounter dataset."""


def load_csv(uploaded_file) -> pd.DataFrame:
    """Read an uploaded CSV, including Streamlit UploadedFile or bytes."""
    if isinstance(uploaded_file, bytes):
        source = BytesIO(uploaded_file)
    else:
        source = uploaded_file
        if hasattr(source, "seek"):
            source.seek(0)
    try:
        frame = pd.read_csv(source, low_memory=False)
    except Exception as exc:
        raise DatasetError(f"I could not read this as a CSV file: {exc}") from exc
    return prepare_frame(frame)


def prepare_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize missing markers, check required fields, and create targets."""
    data = frame.copy()
    data.columns = [str(column).strip() for column in data.columns]
    missing = REQUIRED_COLUMNS - set(data.columns)
    if missing:
        names = ", ".join(sorted(missing))
        raise DatasetError(f"Required columns are missing: {names}. Use the UCI diabetic_data.csv file.")

    data = data.replace({"?": pd.NA, "Unknown/Invalid": pd.NA, "": pd.NA})
    data = data.drop_duplicates(subset=["encounter_id"], keep="first")
    data["time_in_hospital"] = pd.to_numeric(data["time_in_hospital"], errors="coerce")
    data["patient_nbr"] = data["patient_nbr"].astype("string")
    data["encounter_id"] = data["encounter_id"].astype("string")
    data["readmitted"] = data["readmitted"].astype("string").str.strip()
    data = data.dropna(subset=["patient_nbr", "encounter_id", "time_in_hospital", "readmitted"])
    data = data[data["time_in_hospital"].between(1, 365)]
    data["readmit_30d"] = (data["readmitted"] == "<30").astype("int8")
    data["los_days"] = data["time_in_hospital"].astype(float)
    if data.empty:
        raise DatasetError("The file had no usable encounter rows after basic cleaning.")
    if data["readmit_30d"].nunique() < 2:
        raise DatasetError("The file must contain both readmitted and not-readmitted examples.")
    return data.reset_index(drop=True)


def available_features(frame: pd.DataFrame, feature_names: list[str]) -> list[str]:
    """Use only features that exist in the uploaded file."""
    return [name for name in feature_names if name in frame.columns]


def data_summary(frame: pd.DataFrame) -> dict:
    return {
        "encounters": int(len(frame)),
        "patients": int(frame["patient_nbr"].nunique()),
        "readmission_rate": float(frame["readmit_30d"].mean()),
        "median_los": float(frame["los_days"].median()),
        "missing_cells": int(frame.isna().sum().sum()),
        "duplicates_removed": int(frame["encounter_id"].duplicated().sum()),
    }
