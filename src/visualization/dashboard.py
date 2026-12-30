"""Build a standalone experiment dashboard from raw inputs and saved results."""

import csv
import json
import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import load

from src.visualization.results_data import (
    interval_values,
    load_predictions,
    load_split_sizes,
    load_taxa_mapping,
    read_prediction_interval,
)

ASSETS = Path(__file__).with_name("dashboard_assets")
MISSING = {"", "na", "n/a", "nan", "null", "none"}
ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}(?:[T ][0-9:.+-]+Z?)?\Z")


def _sample_header(path):
    with open(path, newline="", encoding="utf-8-sig") as handle:
        header = next(csv.reader(handle, delimiter="\t"), [])
    labels = [value.strip() for value in header[1:]]
    if (
        not labels
        or any(not value for value in labels)
        or len(set(labels)) != len(labels)
    ):
        raise ValueError(f"Sample identifiers must be nonempty and unique in {path}")
    return labels


def _sample_dates(labels):
    if any(not ISO_DATE.fullmatch(label) for label in labels):
        raise ValueError(
            "Dashboard sample identifiers must be ISO dates or ISO timestamps"
        )
    # Keep each identifier's local calendar date rather than shifting it to UTC.
    dates = [date.fromisoformat(label[:10]).isoformat() for label in labels]
    timestamps = pd.to_datetime(labels, utc=True, errors="raise")
    return dates, timestamps


def _metadata(path, labels, options):
    if path is None or not path.is_file():
        return [], [{} for _ in labels]
    header = _sample_header(path)
    if set(header) != set(labels):
        raise ValueError(
            "Raw metadata sample identifiers must match the abundance samples"
        )
    frame = pd.read_csv(path, sep="\t", index_col=0, dtype=str, keep_default_na=False)
    frame.columns = header
    frame.index = frame.index.astype(str).str.strip()
    if not frame.index.is_unique or any(not name for name in frame.index):
        raise ValueError("Metadata field names must be nonempty and unique")
    frame = frame.reindex(columns=labels)
    overrides = options.get("metadata_fields", {})
    if not isinstance(overrides, dict) or set(overrides) - set(frame.index):
        raise ValueError("dashboard.metadata_fields must name existing metadata fields")
    fields, records = [], [{} for _ in labels]
    for key, row in frame.iterrows():
        settings = overrides.get(key, {})
        if not isinstance(settings, dict):
            raise ValueError(f"Metadata display settings for {key} must be a mapping")
        values = [
            None if value.strip().lower() in MISSING else value.strip() for value in row
        ]
        present = [value for value in values if value is not None]
        numeric = pd.to_numeric(pd.Series(present, dtype=object), errors="coerce")
        all_numeric = bool(present) and np.isfinite(numeric.to_numpy(dtype=float)).all()
        all_dates = bool(present) and all(
            ISO_DATE.fullmatch(value) for value in present
        )
        if all_dates:
            pd.to_datetime(present, errors="raise", utc=True)
        inferred = "numeric" if all_numeric else "date" if all_dates else "categorical"
        kind = settings.get("type", inferred)
        if kind not in {"numeric", "date", "categorical"}:
            raise ValueError(f"Unsupported metadata type for {key}: {kind}")
        if kind == "numeric":
            if present and not all_numeric:
                raise ValueError(
                    f"Numeric metadata field {key} contains nonfinite or nonnumeric values"
                )
            values = [float(value) if value is not None else None for value in values]
        if kind == "date" and present:
            if not all_dates:
                raise ValueError(f"Date metadata field {key} must contain ISO dates")
        fields.append(
            {
                "key": key,
                "label": str(settings.get("label", key)),
                "type": kind,
                "unit": str(settings.get("unit", "")),
            }
        )
        for record, value in zip(records, values):
            record[key] = value
    return fields, records


def _float_values(values, *, missing=False):
    array = np.asarray(values, dtype=float)
    if np.isinf(array).any() or (not missing and np.isnan(array).any()):
        raise ValueError(
            "Observed values and predictions must be finite; interval gaps may be missing"
        )
    return [None if np.isnan(value) else float(value) for value in array]


def _results(tables, intermediate, models, labels):
    complete = pd.read_csv(tables / "complete_df.csv", dtype={"Time": str})
    if "Time" not in complete or complete.empty:
        raise ValueError("Prepared observations require a nonempty Time column")
    complete["Time"] = complete["Time"].str.strip()
    ordered = complete["Time"].tolist()
    if len(set(ordered)) != len(ordered) or set(ordered) != set(labels):
        raise ValueError(
            "Prepared observations must contain exactly the raw abundance sample identifiers"
        )
    _, timestamps = _sample_dates(ordered)
    if not timestamps.is_monotonic_increasing:
        raise ValueError("Saved observations must be in chronological order")
    mapping = load_taxa_mapping(intermediate / "dic_TargTax.pkl")
    if (
        not isinstance(mapping, dict)
        or not mapping
        or list(mapping) != [f"Target{i+1}" for i in range(len(mapping))]
    ):
        raise ValueError("Taxa mapping must contain ordered Target1, Target2, ... keys")
    scaler = load(models / "scaler.pkl")
    if hasattr(scaler, "feature_names_in_") and list(
        scaler.feature_names_in_[: len(mapping)]
    ) != list(mapping):
        raise ValueError("Scaler target order must match the microbial taxa mapping")
    predictions = load_predictions(
        intermediate / "predictions.npz", models / "scaler.pkl"
    )
    if any(values.shape[1] != len(mapping) for values in predictions):
        raise ValueError("Prediction columns must match the microbial taxa mapping")
    lengths = [len(values) for values in predictions]
    if sum(lengths) != len(complete):
        raise ValueError("Prediction rows must cover the prepared observations exactly")
    boundaries = (lengths[0], lengths[0] + lengths[1])
    sizes_path = intermediate / "split_sizes.pkl"
    if sizes_path.is_file() and load_split_sizes(sizes_path) != boundaries:
        raise ValueError("Saved split boundaries do not match prediction lengths")
    interval_path = tables / "prediction_interval.tsv"
    intervals = (
        read_prediction_interval(interval_path) if interval_path.is_file() else None
    )
    if intervals is not None and "Time" in intervals:
        intervals["Time"] = intervals["Time"].str.strip()
    if intervals is not None and not set(intervals["species"]).issubset(
        set(mapping.values())
    ):
        raise ValueError("Interval taxa are absent from the saved taxa mapping")
    combined = np.concatenate(predictions, axis=0)
    taxa = []
    for index, (key, name) in enumerate(mapping.items()):
        if key not in complete:
            raise ValueError(f"Prepared observations do not contain {key}")
        observed = _float_values(complete[key])
        predicted = _float_values(combined[:, index])
        lower = [None] * len(complete)
        upper = [None] * len(complete)
        mean = [None] * len(complete)
        if intervals is not None:
            subset = intervals[intervals["species"] == name]
            if not subset.empty:
                _, high, low, center = interval_values(subset, complete, boundaries[1])
                low, high, center = (
                    _float_values(value, missing=True) for value in (low, high, center)
                )
                for lo, hi in zip(low, high):
                    if (lo is None) != (hi is None) or (lo is not None and lo > hi):
                        raise ValueError(
                            "Interval bounds must be paired and lower must not exceed upper"
                        )
                lower[boundaries[1] :] = low
                upper[boundaries[1] :] = high
                mean[boundaries[1] :] = center
        violations = [
            i
            for i in range(boundaries[1], len(complete))
            if lower[i] is not None
            and (observed[i] < lower[i] or observed[i] > upper[i])
        ]
        test_observed = np.asarray(observed[boundaries[1] :])
        test_predicted = np.asarray(predicted[boundaries[1] :])
        residual = test_observed - test_predicted
        taxa.append(
            {
                "key": key,
                "name": str(name),
                "label": str(name).split("g__")[-1].split(";")[0]
                if "g__" in str(name)
                else str(name),
                "observed": observed,
                "predicted": predicted,
                "lower": lower,
                "upper": upper,
                "mean": mean,
                "violations": violations,
                "test_mae": float(np.mean(np.abs(residual))) if len(residual) else None,
                "test_rmse": float(np.sqrt(np.mean(residual**2)))
                if len(residual)
                else None,
                "interval_count": sum(value is not None for value in lower),
            }
        )
    return ordered, taxa, boundaries


def build_dashboard_data(profile, *, input_only=False):
    """Prepare date-aligned inputs and results; never load or run a trained model."""
    project = profile.get("project", {})
    inputs = profile.get("input_files", {})
    paths = profile.get("paths", {})
    options = profile.get("dashboard", {})
    parameters = profile.get("parameters", {})
    if any(
        not isinstance(value, dict)
        for value in (project, inputs, paths, options, parameters)
    ):
        raise ValueError(
            "project, input_files, paths, dashboard, and parameters must be mappings"
        )
    minimum = options.get("min_dates_per_month", 4)
    gap = options.get("max_gap_days", 21)
    if any(
        not isinstance(value, int) or isinstance(value, bool) or value < 1
        for value in (minimum, gap)
    ):
        raise ValueError(
            "Dashboard sampling threshold and max_gap_days must be positive integers"
        )
    input_only = input_only or options.get("input_only", False)
    if not isinstance(input_only, bool):
        raise ValueError("dashboard.input_only must be a Boolean")
    base = Path(project.get("base_dir", "results"))
    if project.get("name"):
        base /= project["name"]
    input_dir = Path(project.get("input_dir", "data"))
    raw_path = input_dir / inputs.get("timeseries", "timeseries.tsv")
    labels = _sample_header(raw_path)
    _, timestamps = _sample_dates(labels)
    labels = [labels[index] for index in np.argsort(timestamps.asi8, kind="stable")]
    taxa, boundaries = [], None
    if not input_only:
        labels, taxa, boundaries = _results(
            base / paths.get("tables", "tables"),
            base / paths.get("intermediate", "intermediate"),
            base / paths.get("models", "models"),
            labels,
        )
    dates, timestamps = _sample_dates(labels)
    metadata_file = inputs.get("metadata", "metadata.tsv")
    metadata_path = input_dir / metadata_file if metadata_file else None
    if (
        metadata_path is not None
        and not metadata_path.is_file()
        and parameters.get("include_metadata", False)
    ):
        raise FileNotFoundError(
            f"Configured metadata file does not exist: {metadata_path}"
        )
    fields, metadata = _metadata(metadata_path, labels, options)
    default_field = options.get("default_metadata_field")
    if default_field is not None and default_field not in {
        field["key"] for field in fields
    }:
        raise ValueError(
            "dashboard.default_metadata_field must name an existing metadata field"
        )
    start = date.fromisoformat(str(options.get("sampling_start", min(dates))))
    end = date.fromisoformat(str(options.get("sampling_end", max(dates))))
    if start.isoformat() > min(dates) or end.isoformat() < max(dates) or start > end:
        raise ValueError("Dashboard sampling period must contain every sampling date")
    initial_view = options.get("initial_view", "results" if taxa else "input")
    if initial_view not in {"input", "results"}:
        raise ValueError("dashboard.initial_view must be input or results")
    return {
        "site": str(options.get("site_name", project.get("name") or "Experiment")),
        "architecture": str(profile.get("model_architecture", "")),
        "unit": str(options.get("abundance_unit", "Abundance (input units)")),
        "minimum": minimum,
        "maxGapDays": gap,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "initialView": initial_view if taxa else "input",
        "defaultField": default_field,
        "fields": fields,
        "taxa": taxa,
        "boundaries": boundaries,
        "samples": [
            {"id": label, "date": day, "time": stamp.isoformat(), "metadata": values}
            for label, day, stamp, values in zip(labels, dates, timestamps, metadata)
        ],
    }


def create_dashboard(profile_path, output_path=None, *, input_only=False):
    """Write one portable HTML file containing its data, plots, and controls."""
    try:
        with open(profile_path, encoding="utf-8") as handle:
            profile = yaml.safe_load(handle)
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML experiment profile: {error}") from error
    if not isinstance(profile, dict):
        raise ValueError("The experiment profile must be a YAML mapping")
    data = build_dashboard_data(profile, input_only=input_only)
    if output_path is None:
        project = profile.get("project", {})
        base = Path(project.get("base_dir", "results"))
        if project.get("name"):
            base /= project["name"]
        output_path = (
            base / profile.get("paths", {}).get("figures", "figures") / "dashboard.html"
        )
    output = Path(output_path)
    # Protect inputs even when a caller chooses a custom output filename.
    source_files = {Path(profile_path).resolve()}
    project = profile.get("project", {})
    input_dir = Path(project.get("input_dir", "data"))
    source_files.update(
        (input_dir / value).resolve()
        for value in profile.get("input_files", {}).values()
        if isinstance(value, str)
    )
    if output.resolve() in source_files or output.suffix.lower() != ".html":
        raise ValueError("Dashboard output must be a separate .html file")
    payload = (
        json.dumps(data, ensure_ascii=True, allow_nan=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    from plotly.offline import get_plotlyjs

    document = (ASSETS / "dashboard.html").read_text(encoding="utf-8")
    replacements = {
        "DASHBOARD_CSS": (ASSETS / "dashboard.css").read_text(encoding="utf-8"),
        "PLOTLY_JS": get_plotlyjs(),
        "DASHBOARD_DATA": payload,
        "DASHBOARD_JS": (ASSETS / "dashboard.js").read_text(encoding="utf-8"),
    }
    # Substitute only original template markers, never marker-like user values.
    document = re.sub(
        r"/\* (DASHBOARD_CSS|PLOTLY_JS|DASHBOARD_DATA|DASHBOARD_JS) \*/",
        lambda match: replacements[match[1]],
        document,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(document, encoding="utf-8")
    return output
