"""Expected-gradient SHAP explanations for the standard single-input models.

Adapted from the supplied shap_tcn_lstm.py analysis. Standard preprocessing
reshapes a padded feature vector into three positions, not three time lags.
Flattening those positions restores the scaler's named feature order.
"""

import json
import logging
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import tensorflow as tf
from joblib import load

# Register the repository's custom loss, including for older saved models.
from src.utils.config import zero_aware_loss

logger = logging.getLogger(__name__)
SUPPORTED_MODELS = ("tcn_lstm", "lstm", "tcn")


def normalize_shap_values(values, input_shape, num_outputs):
    """Normalize old per-output lists and newer arrays to input_shape + outputs."""
    if isinstance(values, (list, tuple)):
        if len(values) != num_outputs or any(
            np.asarray(value).shape != input_shape for value in values
        ):
            raise ValueError(
                "SHAP output list does not match the model inputs and targets"
            )
        result = np.stack(values, axis=-1)
    else:
        result = np.asarray(values)
        if num_outputs == 1 and result.shape == input_shape:
            result = result[..., None]
    if result.shape != (*input_shape, num_outputs) or not np.isfinite(result).all():
        raise ValueError(
            "SHAP values must be finite and match all input positions and targets"
        )
    return result


def _load_inputs(splits_input, complete_input, mapping_input, scaler_path):
    """Verify feature identity and row alignment before assigning SHAP labels."""
    with open(mapping_input, "rb") as handle:
        mapping = pickle.load(handle)
    if (
        not isinstance(mapping, dict)
        or not mapping
        or list(mapping) != [f"Target{i + 1}" for i in range(len(mapping))]
    ):
        raise ValueError("Taxa mapping must contain ordered Target1, Target2, ... keys")
    complete = pd.read_csv(complete_input, dtype={"Time": str})
    if "Unnamed: 0" in complete:
        complete = complete.drop(columns="Unnamed: 0")
    if (
        "Time" not in complete
        or complete["Time"].isna().any()
        or complete["Time"].str.strip().eq("").any()
        or complete["Time"].duplicated().any()
    ):
        raise ValueError("Prepared observations require unique, nonempty Time labels")
    features = complete.drop(columns="Time")
    scaler = load(scaler_path)
    if not hasattr(scaler, "feature_names_in_") or list(
        scaler.feature_names_in_
    ) != list(features):
        raise ValueError(
            "Prepared feature names and order must match the named source scaler"
        )
    if list(features)[: len(mapping)] != list(mapping):
        raise ValueError(
            "Prepared observations must start with the mapped microbial targets"
        )
    scaled = scaler.transform(features)
    if not np.isfinite(scaled).all():
        raise ValueError("Prepared features must be finite")
    expected = np.pad(scaled, ((0, 0), (0, (-scaled.shape[1]) % 3)))
    expected = expected.reshape(len(expected), 3, -1)
    with np.load(splits_input) as archive:
        if any(
            f"X_{part}" not in archive or f"y_{part}" not in archive
            for part in ("train", "val", "test")
        ):
            raise ValueError(
                "SHAP requires standard X_train/X_val/X_test splits; metadata-branch architectures are unsupported"
            )
        inputs = {part: archive[f"X_{part}"] for part in ("train", "val", "test")}
        offset = 0
        for part, values in inputs.items():
            end = offset + len(values)
            if values.shape != expected[offset:end].shape or not np.allclose(
                values, expected[offset:end], rtol=1e-5, atol=1e-7
            ):
                raise ValueError(
                    "Saved splits do not match the prepared observations and scaler"
                )
            targets = archive[f"y_{part}"]
            expected_targets = scaled[offset:end, : len(mapping)]
            if targets.shape != expected_targets.shape or not np.allclose(
                targets, expected_targets, rtol=1e-5, atol=1e-7
            ):
                raise ValueError(
                    "Saved split targets do not match the mapped microbial abundances"
                )
            offset = end
    if offset != len(complete):
        raise ValueError("Saved splits must cover all prepared observations")
    return complete, features, mapping, inputs


def build_explainable_model(model_paths, input_shape, num_targets, target_indices):
    """Explain inference outputs, summing the TCN and residual LSTM when present."""
    inputs = tf.keras.Input(shape=input_shape)
    outputs = []
    for index, path in enumerate(model_paths):
        model = tf.keras.models.load_model(
            path, compile=False, custom_objects={"zero_aware_loss": zero_aware_loss}
        )
        if (
            isinstance(model.input_shape, list)
            or tuple(model.input_shape[1:]) != input_shape
        ):
            raise ValueError(
                "Saved model input shape does not match the standard splits"
            )
        if isinstance(model.output_shape, list) or tuple(
            model.output_shape[1:]
        ) not in ((num_targets,), (1, num_targets)):
            raise ValueError(
                "Saved models must predict one step for all mapped microbial targets"
            )
        # Separately saved models can share a name; give each nested model a
        # unique graph name without cloning weights or changing its output.
        model = tf.keras.Model(
            model.input, model.output, name=f"shap_component_{index}"
        )
        outputs.append(tf.keras.layers.Flatten()(model(inputs, training=False)))
    prediction = tf.keras.layers.Add()(outputs) if len(outputs) > 1 else outputs[0]
    prediction = tf.gather(prediction, target_indices, axis=1)
    return tf.keras.Model(inputs, prediction)


def _save_plots(
    values,
    samples,
    feature_table,
    target_keys,
    model_architecture,
    figures_dir,
    max_display,
):
    for target_index, target in enumerate(target_keys):
        for group in ("taxa", "metadata"):
            mask = feature_table["input_group"].eq(group).to_numpy()
            if not mask.any():
                continue
            plt.figure()
            try:
                shap.summary_plot(
                    values[:, mask, target_index],
                    samples[:, mask],
                    feature_names=feature_table.loc[mask, "feature_name"].tolist(),
                    show=False,
                    max_display=max_display,
                )
                plt.title(f"{model_architecture}: {group} contributions to {target}")
                plt.xlabel("SHAP value (scaled model-output units)")
                plt.tight_layout()
                plt.savefig(
                    figures_dir / f"shap_{group}_{target}.png",
                    dpi=200,
                    bbox_inches="tight",
                )
            finally:
                plt.close()


def run_shap_analysis(
    *,
    splits_input,
    complete_input,
    mapping_input,
    scaler_path,
    tcn_path,
    lstm_path,
    model_architecture,
    tables_dir,
    figures_dir,
    values_dir,
    split="test",
    background_size=100,
    explain_size=100,
    nsamples=200,
    seed=42,
    max_display=20,
    targets=None,
):
    """Save signed values, per-target rankings, beeswarms, and sampling details.

    Attributions use scaled output units and a training-only reference sample.
    They describe saved model behavior, not causal effects or validated forecasts.
    Source artifacts are read only. Output subdirectories distinguish full models
    from the TCN component so those analyses do not overwrite each other.
    """
    if model_architecture not in SUPPORTED_MODELS:
        raise ValueError(f"SHAP supports only {', '.join(SUPPORTED_MODELS)}")
    if split not in {"train", "val", "test"}:
        raise ValueError("Explanation split must be train, val, or test")
    if any(
        not isinstance(value, int) or isinstance(value, bool) or value < 1
        for value in (background_size, explain_size, nsamples, max_display)
    ):
        raise ValueError("SHAP sample counts and max_display must be positive integers")
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**32:
        raise ValueError("SHAP seed must be an integer between 0 and 2**32 - 1")
    model_paths = (
        [tcn_path, lstm_path]
        if model_architecture == "tcn_lstm"
        else [tcn_path if model_architecture == "tcn" else lstm_path]
    )
    source_paths = [
        splits_input,
        complete_input,
        mapping_input,
        scaler_path,
        *model_paths,
    ]
    for path in source_paths:
        if path is None or not Path(path).is_file():
            raise FileNotFoundError(f"Required SHAP input does not exist: {path}")
    complete, features, mapping, inputs = _load_inputs(
        splits_input, complete_input, mapping_input, scaler_path
    )
    if len(inputs["train"]) == 0 or len(inputs[split]) == 0:
        raise ValueError("SHAP requires nonempty training and explanation splits")
    target_keys = list(mapping) if targets is None else list(targets)
    if (
        not target_keys
        or len(set(target_keys)) != len(target_keys)
        or any(key not in mapping for key in target_keys)
    ):
        raise ValueError("SHAP targets must be unique keys from the taxa mapping")
    target_indices = [list(mapping).index(key) for key in target_keys]
    destinations = [
        Path(folder) / model_architecture
        for folder in (tables_dir, figures_dir, values_dir)
    ]
    for directory in destinations:
        if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
            raise ValueError(f"SHAP output directory must be new or empty: {directory}")
    tables, figures, arrays = destinations
    paths = {
        "importance": tables / "importance.csv",
        "run": tables / "run.json",
        "values": arrays / "shap_values.npz",
    }
    model = build_explainable_model(
        model_paths, tuple(inputs["train"].shape[1:]), len(mapping), target_indices
    )

    rng = np.random.default_rng(seed)
    background_indices = rng.choice(
        len(inputs["train"]), min(background_size, len(inputs["train"])), replace=False
    )
    explain_indices = np.arange(min(explain_size, len(inputs[split])))
    background = inputs["train"][background_indices].astype(np.float32)
    samples = inputs[split][explain_indices].astype(np.float32)
    offset = {
        "train": 0,
        "val": len(inputs["train"]),
        "test": len(inputs["train"]) + len(inputs["val"]),
    }[split]
    sample_indices = explain_indices + offset
    logger.info(
        "Explaining %s %s observations and %s targets using %s training background rows",
        len(samples),
        split,
        len(target_keys),
        len(background),
    )
    explainer = shap.GradientExplainer(model, background)
    raw_values = normalize_shap_values(
        explainer.shap_values(samples, nsamples=nsamples, rseed=seed),
        samples.shape,
        len(target_keys),
    )
    # Undo feature reshaping, retaining every real feature and excluding only padding.
    values = raw_values.reshape(len(samples), -1, len(target_keys))[
        :, : features.shape[1], :
    ]
    sample_values = samples.reshape(len(samples), -1)[:, : features.shape[1]]
    predictions = model(samples, training=False).numpy()
    background_mean = model(background, training=False).numpy().mean(axis=0)
    residual = predictions - background_mean - values.sum(axis=1)
    if not np.isfinite(predictions).all() or not np.isfinite(background_mean).all():
        raise ValueError("SHAP model predictions must be finite")

    feature_table = pd.DataFrame(
        {
            "feature": list(features),
            "feature_name": [mapping.get(key, key) for key in features],
            "input_group": [
                "taxa" if key in mapping else "metadata" for key in features
            ],
        }
    )
    importance = []
    for index, key in enumerate(target_keys):
        frame = feature_table.assign(
            output_target=key,
            target_name=mapping[key],
            mean_abs_shap=np.abs(values[:, :, index]).mean(axis=0),
        )
        importance.append(frame.sort_values("mean_abs_shap", ascending=False))
    importance = pd.concat(importance, ignore_index=True)
    for directory in destinations:
        directory.mkdir(parents=True, exist_ok=True)
    importance.to_csv(paths["importance"], index=False)
    for (target, group), frame in importance.groupby(
        ["output_target", "input_group"], sort=False
    ):
        frame.to_csv(tables / f"shap_{group}_{target}.csv", index=False)
    np.savez_compressed(
        paths["values"],
        shap_values=values,
        raw_shap_values=raw_values,
        feature_values=sample_values,
        feature_keys=feature_table["feature"].to_numpy(dtype=str),
        feature_names=feature_table["feature_name"].to_numpy(dtype=str),
        input_groups=feature_table["input_group"].to_numpy(dtype=str),
        target_keys=np.asarray(target_keys),
        target_names=np.asarray([mapping[key] for key in target_keys]),
        sample_indices=sample_indices,
        sample_times=complete["Time"].iloc[sample_indices].to_numpy(dtype=str),
        background_indices=background_indices,
        background_times=complete["Time"].iloc[background_indices].to_numpy(dtype=str),
        predictions=predictions,
        background_mean=background_mean,
        additivity_residual=residual,
    )
    _save_plots(
        values,
        sample_values,
        feature_table,
        target_keys,
        model_architecture,
        figures,
        max_display,
    )
    summary = {
        "method": "shap.GradientExplainer",
        "model_architecture": model_architecture,
        "output_units": "scaled model-output units",
        "split": split,
        "background_size": len(background),
        "explain_size": len(samples),
        "nsamples": nsamples,
        "seed": seed,
        "max_display": max_display,
        "sample_selection": "first chronological rows of the selected split",
        "targets": target_keys,
        "input_shape": list(samples.shape[1:]),
        "feature_layout": "padded features reshaped into three positions; not time lags",
        "shap_version": shap.__version__,
        "tensorflow_version": tf.__version__,
        "max_abs_additivity_residual": float(np.abs(residual).max()),
        "source_files": [str(Path(path).resolve()) for path in source_paths],
    }
    paths["run"].write_text(json.dumps(summary, indent=2) + "\n")
    logger.info(
        "SHAP sampling residual: max |prediction - background mean - sum(SHAP)| = %.6g scaled units",
        np.abs(residual).max(),
    )
    return paths
