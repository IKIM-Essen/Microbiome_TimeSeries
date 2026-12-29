import logging
import os
import numpy as np

from keras.models import Sequential
from keras.layers import LSTM, Dropout, Dense, Conv1D, MaxPooling1D, Embedding
import matplotlib.pyplot as plt
from keras.callbacks import EarlyStopping
import keras
import tensorflow as tf
from tensorflow.keras import layers, models

from src.utils.config import load_model_if_path, load_config, zero_aware_loss

# Setup logging for model-building and training operations
ROOT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)
)
LOG_DIR = os.path.join(ROOT_DIR, "logs", "training")
os.makedirs(LOG_DIR, exist_ok=True)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    file_handler = logging.FileHandler(os.path.join(LOG_DIR, "model_building.log"))
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    logger.addHandler(file_handler)


# --- Build TCN model ---
# This model uses causal 1D convolution to predict the next step for each target.
def build_tcn(input_shape, output_dim, horizon=1):
    inp = layers.Input(shape=input_shape)
    x = inp
    for i in range(4):  # 4 layers of dilated causal convs
        x = layers.Conv1D(
            filters=16,
            kernel_size=3,
            dilation_rate=4**i,
            padding="causal",
            activation="relu",
        )(x)
        x = layers.Dropout(0.2)(x)
    x = layers.GlobalAveragePooling1D()(x)
    out = layers.Dense(output_dim * horizon)(x)
    out = layers.Reshape((horizon, output_dim))(out)
    return models.Model(inputs=inp, outputs=out)


# Build a standard regression LSTM model for the same output shape
def build_lstm(input_shape, output_dim, horizon=1):
    inp = layers.Input(shape=input_shape)
    x = layers.LSTM(1024, return_sequences=False)(inp)
    out = layers.Dense(output_dim * horizon)(x)
    out = layers.Reshape((horizon, output_dim))(out)
    return models.Model(inputs=inp, outputs=out)


def ensemble_predict(tcn, lstm, X):
    y_tcn = tcn.predict(X)
    y_lstm_residual = lstm.predict(X)
    return y_tcn + y_lstm_residual


# Build a standard regression LSTM model as standalone model
def build_standalone_lstm(input_shape, output_dim, horizon=1):
    inp = layers.Input(shape=input_shape)
    x = layers.LSTM(2048, activation="relu", return_sequences=False)(inp)
    out = layers.Dense(output_dim * horizon)(x)
    out = layers.Reshape((horizon, output_dim))(out)
    return models.Model(inputs=inp, outputs=out)


def TCNBlock(input_layer, filters=64, kernel_size=3, num_layers=4, dropout=0.2):
    x = input_layer
    for i in range(num_layers):
        dilation = 2**i
        x = layers.Conv1D(
            filters,
            kernel_size,
            dilation_rate=dilation,
            padding="causal",
            activation="relu",
        )(x)
        x = layers.Dropout(dropout)(x)
    return x


def build_attention(bact_shape, meta_shape, output_dim, horizon=3):

    # ----- Inputs -----
    bact_input = layers.Input(shape=bact_shape, name="bacterial_input")
    meta_input = layers.Input(shape=meta_shape, name="metadata_input")

    # ===============================
    # Bacterial TCN branch
    # ===============================
    tcn = TCNBlock(bact_input, filters=128, kernel_size=3, num_layers=4, dropout=0.2)

    tcn = layers.GlobalAveragePooling1D()(tcn)

    # ===============================
    # Bacterial LSTM + attention
    # ===============================
    lstm_seq = layers.LSTM(128, return_sequences=True, name="bact_lstm")(bact_input)

    attn = layers.MultiHeadAttention(
        num_heads=4, key_dim=32, name="temporal_attention"
    )(lstm_seq, lstm_seq)

    attn = layers.GlobalAveragePooling1D()(attn)

    # combine bacterial representations
    bact_embed = layers.Concatenate(name="bact_concat")([tcn, attn])

    # ===============================
    # Metadata LSTM branch
    # ===============================
    meta_seq = layers.LSTM(64, return_sequences=True, name="meta_lstm")(meta_input)

    meta_embed = layers.GlobalAveragePooling1D()(meta_seq)

    # ===============================
    # Branch gating
    # ===============================
    gate_input = layers.Concatenate()([bact_embed, meta_embed])

    gate = layers.Dense(2, activation="softmax", name="branch_gate")(gate_input)

    gate_bact = layers.Lambda(lambda x: x[:, 0:1])(gate)
    gate_meta = layers.Lambda(lambda x: x[:, 1:2])(gate)

    bact_weighted = layers.Multiply()([bact_embed, gate_bact])
    meta_weighted = layers.Multiply()([meta_embed, gate_meta])

    combined = layers.Concatenate(name="final_concat")([bact_weighted, meta_weighted])

    # ===============================
    # Prediction head
    # ===============================
    x = layers.Dense(256, activation="relu")(combined)
    x = layers.Dropout(0.3)(x)

    x = layers.Dense(128, activation="relu")(x)

    out = layers.Dense(output_dim * horizon)(x)
    out = layers.Reshape((horizon, output_dim))(out)

    model = models.Model(
        inputs=[bact_input, meta_input],
        outputs=out,
        name="Microbiome_TCN_LSTM_Attention_Gated",
    )

    model.compile(optimizer="adam", loss="mse", metrics=["mae"])

    # bact_input.save_weights("BigTimeseriesMetadata/bacterial_input_pretrained.h5")

    return model


# Fit the TCN model first, then train the LSTM on the TCN residuals.
def fit_model(
    X_train,
    y_train,
    X_val,
    y_val,
    n_features,
    model_path,
    model_architecture=None,
    save_model=True,
    X_meta_train=None,
    X_meta_val=None,
):
    # model_architecture can be passed directly; if not provided, read from config
    if model_architecture is None:
        CONFIG_PATH = os.path.join(ROOT_DIR, "config", "profile.yaml")
        config = load_config(CONFIG_PATH)
        model_type = config.get("model_architecture")
    else:
        model_type = model_architecture
    # Ensure model path exists only if saving trained models
    if save_model:
        os.makedirs(model_path, exist_ok=True)
    try:
        logger.info(
            "Starting model fitting with X_train shape %s, y_train shape %s",
            X_train.shape,
            y_train.shape,
        )

        # Example setup
        time_steps = X_train.shape[1]  # input window length
        num_features = X_train.shape[2]  # number of input features
        num_targets = y_train.shape[1]  # number of target variables
        horizon = 1  # prediction horizon
        logger.info(
            "Model configuration: time_steps=%s, num_features=%s, num_targets=%s, horizon=%s",
            time_steps,
            num_features,
            num_targets,
            horizon,
        )
        if model_type == "tcn_lstm":
            # Build models and compile them for regression
            tcn_model = build_tcn((time_steps, num_features), num_targets, horizon)
            tcn_model.compile(optimizer="adam", loss=zero_aware_loss, metrics=["mae"])
            lstm_model = build_lstm((time_steps, num_features), num_targets, horizon)
            lstm_model.compile(optimizer="adam", loss=zero_aware_loss, metrics=["mae"])
            logger.info("Models built and compiled successfully")

            # --- Train TCN first ---
            logger.info("Starting TCN model training")
            tcn_model.fit(
                X_train,
                _targets_for_model(tcn_model, y_train),
                epochs=100,
                batch_size=32,
                validation_data=(X_val, _targets_for_model(tcn_model, y_val)),
            )
            logger.info("TCN model training completed")

            # --- Compute residuals ---
            # Residuals are the difference between the true target and the TCN prediction.
            logger.info("Computing residuals for LSTM training")
            y_tcn_pred = tcn_model.predict(X_train)
            residuals = _prediction_residuals(y_train, y_tcn_pred)

            y_pred_tcn_val = tcn_model.predict(X_val)
            residuals_val = _prediction_residuals(y_val, y_pred_tcn_val)
            logger.info("Residuals computed successfully")

            # --- Train LSTM on residuals ---
            logger.info("Starting LSTM model training on residuals")
            es = EarlyStopping(monitor="loss", mode="min", verbose=1, patience=10)
            lstm_model.fit(
                X_train,
                _targets_for_model(lstm_model, residuals),
                epochs=100,
                batch_size=32,
                validation_data=(X_val, _targets_for_model(lstm_model, residuals_val)),
                callbacks=[es],
            )
            logger.info("LSTM model training completed")

            if save_model:
                tcn_path = os.path.join(model_path, "tcn_model.h5")
                lstm_path = os.path.join(model_path, "lstm_model.h5")
                logger.info("Saving TCN model to %s", tcn_path)
                tcn_model.save(tcn_path)
                logger.info("Saving LSTM model to %s", lstm_path)
                lstm_model.save(lstm_path)
            logger.info("Model fitting completed successfully")

            return tcn_model, lstm_model
        elif model_type == "lstm":
            lstm = build_standalone_lstm(
                (time_steps, num_features), num_targets, horizon
            )
            lstm.compile(optimizer="adam", loss=zero_aware_loss, metrics=["mae"])
            logger.info("Models built and compiled successfully")
            es = EarlyStopping(monitor="loss", mode="min", verbose=1, patience=10)
            lstm.fit(
                X_train,
                _targets_for_model(lstm, y_train),
                validation_data=(X_val, _targets_for_model(lstm, y_val)),
                epochs=100,
                batch_size=5,
                verbose=0,
                callbacks=[es],
            )
            logger.info("LSTM model training completed")
            if save_model:
                lstm_path = os.path.join(model_path, "lstm_model.h5")
                logger.info("Saving LSTM model to %s", lstm_path)
                lstm.save(lstm_path)
            logger.info("Model fitting completed successfully")

            return lstm

        elif model_type == "attention":
            attention = build_attention(
                bact_shape=(X_train.shape[1], X_train.shape[2]),
                meta_shape=(X_meta_train.shape[1], X_meta_train.shape[2]),
                output_dim=y_train.shape[1],
                horizon=horizon,
            )
            attention.summary()
            es = EarlyStopping(monitor="loss", mode="min", verbose=1, patience=10)
            attention.fit(
                [X_train, X_meta_train],
                _targets_for_model(attention, y_train),
                validation_data=(
                    [X_val, X_meta_val],
                    _targets_for_model(attention, y_val),
                ),
                epochs=100,
                batch_size=32,
                callbacks=[es],
            )
            if save_model:
                attention_path = os.path.join(model_path, "attention_model.h5")
                logger.info("Saving attention model to %s", attention_path)
                attention.save(attention_path)
            logger.info("Model fitting completed successfully")

            return attention

        elif model_type == "metadata_parallel":
            # Build models and compile them for regression
            tcn_model = build_tcn((time_steps, num_features), num_targets, horizon)
            tcn_model.compile(optimizer="adam", loss=zero_aware_loss, metrics=["mae"])
            lstm_model = build_lstm((time_steps, num_features), num_targets, horizon)
            lstm_model.compile(optimizer="adam", loss=zero_aware_loss, metrics=["mae"])
            logger.info("Models built and compiled successfully")
            # --- Train TCN first ---
            logger.info("Starting TCN model training")
            tcn_model.fit(
                X_train,
                _targets_for_model(tcn_model, y_train),
                epochs=100,
                batch_size=32,
                validation_data=(X_val, _targets_for_model(tcn_model, y_val)),
            )
            logger.info("TCN model training completed")
            # --- Compute residuals ---
            # Residuals are the difference between the true target and the TCN prediction.
            logger.info("Computing residuals for LSTM training")
            y_tcn_pred = tcn_model.predict(X_train)
            residuals = _prediction_residuals(y_train, y_tcn_pred)

            y_pred_tcn_val = tcn_model.predict(X_val)
            residuals_val = _prediction_residuals(y_val, y_pred_tcn_val)
            logger.info("Residuals computed successfully")

            # --- Train LSTM on residuals ---
            logger.info("Starting LSTM model training on residuals")
            es = EarlyStopping(monitor="loss", mode="min", verbose=1, patience=10)
            lstm_model.fit(
                X_train,
                _targets_for_model(lstm_model, residuals),
                epochs=100,
                batch_size=32,
                validation_data=(X_val, _targets_for_model(lstm_model, residuals_val)),
                callbacks=[es],
            )
            logger.info("LSTM model training completed")
            # --- Train LSTM on metadata ---
            metadata_model = build_lstm(
                (time_steps, X_meta_train.shape[2]), num_targets, horizon
            )
            metadata_model.compile(
                optimizer="adam", loss=zero_aware_loss, metrics=["mae"]
            )
            logger.info("Training separate LSTM on metadata")
            es = EarlyStopping(monitor="loss", mode="min", verbose=1, patience=10)
            metadata_model.fit(
                X_meta_train,
                _targets_for_model(metadata_model, y_train),
                epochs=100,
                batch_size=32,
                validation_data=(X_meta_val, _targets_for_model(metadata_model, y_val)),
                callbacks=[es],
            )
            logger.info("LSTM model training completed")
            if save_model:
                tcn_path = os.path.join(model_path, "tcn_model.h5")
                lstm_path = os.path.join(model_path, "lstm_model.h5")
                meta_path = os.path.join(model_path, "meta_lstm.h5")
                logger.info("Saving TCN model to %s", tcn_path)
                tcn_model.save(tcn_path)
                logger.info("Saving LSTM model to %s", lstm_path)
                lstm_model.save(lstm_path)
                logger.info("Saving meta LSTM model to %s", meta_path)
                metadata_model.save(meta_path)
            logger.info("Model fitting completed successfully")

            return tcn_model, lstm_model, metadata_model

    except Exception as e:
        logger.error("Error during model fitting: %s", str(e), exc_info=True)
        raise


def _targets_for_model(model, targets):
    """Align flat saved targets with a flat or single-step model output."""
    targets = np.asarray(targets)
    if targets.ndim != 2:
        raise ValueError("Training targets must have shape (samples, microbial taxa)")
    if isinstance(model.output_shape, list):
        raise ValueError("Training requires a single microbial prediction output")
    shape = tuple(model.output_shape[1:])
    if shape == (targets.shape[1],):
        return targets
    if shape == (1, targets.shape[1]):
        return targets[:, None, :]
    raise ValueError("Models must predict one step for the microbial targets")


def _prediction_residuals(targets, predictions):
    """Subtract matching observations, never broadcasting across samples."""
    targets = np.asarray(targets)
    predictions = np.asarray(predictions)
    if predictions.ndim == 3 and predictions.shape[1] == 1:
        predictions = predictions[:, 0, :]
    if targets.ndim != 2 or predictions.shape != targets.shape:
        raise ValueError(
            "Targets and single-step predictions must have matching (samples, taxa) shapes"
        )
    return targets - predictions


def fit_model_retraining(
    X_train, y_train, X_val, y_val, tcn, lstm, epochs=100, batch_size=32
):

    tcn = load_model_if_path(tcn)
    lstm = load_model_if_path(lstm)

    residuals, residuals_val = y_train, y_val
    if tcn is not None:
        tcn.fit(
            X_train,
            _targets_for_model(tcn, y_train),
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(X_val, _targets_for_model(tcn, y_val)),
            verbose=0,
        )
        residuals = _prediction_residuals(y_train, tcn.predict(X_train, verbose=0))
        residuals_val = _prediction_residuals(y_val, tcn.predict(X_val, verbose=0))

    lstm.fit(
        X_train,
        _targets_for_model(lstm, residuals),
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_val, _targets_for_model(lstm, residuals_val)),
        verbose=0,
    )
    return tcn, lstm
