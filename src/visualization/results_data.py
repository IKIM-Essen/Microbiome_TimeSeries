"""Load and align saved results for visualization without loading model frameworks."""

import ast
import logging
import pickle
from numbers import Integral

import numpy as np
import pandas as pd
from joblib import load

from src.evaluation.outlier import ANOMALY_COLUMNS, align_prediction_intervals
from src.preprocessing.scaling import inverse_scale_data

logger = logging.getLogger(__name__)


def load_taxa_mapping(path):
    with open(path, "rb") as handle:
        return pickle.load(handle)


def read_prediction_interval(tsv_path):
    frame = pd.read_csv(tsv_path, sep="\t", dtype={"Time": str})
    required = {"species", "lower", "upper", "mean"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Interval table requires columns: {sorted(required)}")
    if "Time" not in frame and "timepoint" not in frame:
        raise ValueError("Interval table requires Time or timepoint labels")

    def normalize_label(value):
        label = str(value)
        # Older interval files serialized singleton numpy labels as ['taxon'].
        if label.startswith("[") and label.endswith("]"):
            try:
                legacy = ast.literal_eval(label)
            except (ValueError, SyntaxError):
                return label
            if isinstance(legacy, list) and len(legacy) == 1:
                return str(legacy[0])
        return label

    frame["species"] = frame["species"].map(normalize_label)
    return frame


def read_anomalies(path):
    if path is None:
        return pd.DataFrame(columns=ANOMALY_COLUMNS)
    try:
        frame = pd.read_csv(path, sep="\t", dtype={"Time": str})
    except pd.errors.EmptyDataError:
        logger.warning("Legacy empty anomaly file %s has no headers", path)
        return pd.DataFrame(columns=ANOMALY_COLUMNS)
    required = {"Time", "Target", "Actual", "Lower", "Upper", "Violation"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Anomaly table requires columns: {sorted(required)}")
    return frame


def flatten_prediction(pred):
    pred = np.asarray(pred)
    if pred.ndim == 3 and pred.shape[1] == 1:
        return pred[:, 0, :]
    if pred.ndim == 2:
        return pred
    raise ValueError(
        f"Expected single-step predictions shaped (samples, targets) or "
        f"(samples, 1, targets), got {pred.shape}"
    )


def load_predictions(predictions_npz, scaler_path):
    if scaler_path is None:
        raise ValueError(
            "A scaler file is required to plot predictions in abundance units"
        )
    with np.load(predictions_npz) as data:
        predictions = [
            flatten_prediction(data[key])
            for key in ("pred_train", "pred_val", "pred_test")
        ]
    if len({array.shape[1] for array in predictions}) != 1:
        raise ValueError("Prediction splits must have matching target columns")
    return tuple(
        inverse_scale_data(array, scaler_path) if len(array) else array
        for array in predictions
    )


def load_split_sizes(split_sizes_path):
    """Return training end and test start; legacy val_size is a cumulative boundary."""
    sizes = load(split_sizes_path)
    train_end, test_start = sizes.get("train_size"), sizes.get("val_size")
    if any(
        not isinstance(value, Integral) or isinstance(value, bool)
        for value in (train_end, test_start)
    ):
        raise ValueError(
            "Split sizes require integer train_size and val_size boundaries"
        )
    return train_end, test_start


def parse_target_index(target_col):
    if target_col.startswith("Target"):
        index = int(target_col[len("Target") :]) - 1
        if index >= 0:
            return index
    raise ValueError(f"Unrecognized target column {target_col!r}")


def interval_values(frame, complete, test_start):
    """Align interval rows using explicit labels, or validated legacy split offsets."""
    if "Time" in frame:
        labels = frame["Time"]
        if labels.isna().any() or labels.duplicated().any():
            raise ValueError(
                "Interval Time labels must be nonempty and unique per taxon"
            )
        expected = (
            complete["Time"].iloc[test_start:] if test_start is not None else None
        )
        label_set = set(labels)
        if expected is not None and label_set != set(expected):
            raise ValueError("Interval dates do not match the saved test period")
        if not label_set.issubset(set(complete["Time"])):
            raise ValueError("Interval dates are absent from the prepared observations")
        times = [time for time in complete["Time"] if time in label_set]
        ordered = frame.set_index("Time").loc[times]
        return times, ordered["upper"], ordered["lower"], ordered["mean"]
    if test_start is None:
        raise ValueError(
            "Legacy intervals require predictions or a saved split-size file"
        )
    ordered = frame.assign(timepoint=pd.to_numeric(frame["timepoint"], errors="raise"))
    ordered = ordered.sort_values("timepoint")
    if ordered["timepoint"].tolist() != list(range(len(ordered))):
        raise ValueError(
            "Legacy interval timepoints must be consecutive starting at zero"
        )
    times = complete["Time"].iloc[test_start:].tolist()
    upper, lower, mean = align_prediction_intervals(
        [[ordered["upper"], ordered["lower"], ordered["mean"]]], len(times)
    )[0]
    return times, upper, lower, mean
