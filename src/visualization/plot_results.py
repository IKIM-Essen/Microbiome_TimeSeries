import logging
import os

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots


from src.visualization.results_data import (
    flatten_prediction,
    interval_values,
    load_predictions,
    load_split_sizes,
    load_taxa_mapping,
    parse_target_index,
    read_anomalies,
    read_prediction_interval,
)

ROOT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)
)
LOG_DIR = os.path.join(ROOT_DIR, "logs", "visualization")
os.makedirs(LOG_DIR, exist_ok=True)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    file_handler = logging.FileHandler(
        os.path.join(LOG_DIR, "plot_visualize_results.log")
    )
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    logger.addHandler(file_handler)


def plot_taxa_dropdown(
    complete_csv,
    dic_taxa_path,
    anomalies_tsv,
    prediction_interval_tsv,
    predictions_npz,
    output_html="results/tables/plot_taxa_anomalies.html",
    split_sizes_path=None,
    scaler_path=None,
):
    complete = pd.read_csv(complete_csv, dtype={"Time": str})
    if "Time" not in complete or complete.empty:
        raise ValueError("Prepared observations require a nonempty Time column")
    if complete["Time"].isna().any() or complete["Time"].duplicated().any():
        raise ValueError("Prepared Time labels must be nonempty and unique")
    dic_taxa = load_taxa_mapping(dic_taxa_path)
    anomalies = read_anomalies(anomalies_tsv)
    if not set(anomalies["Target"]).issubset(set(dic_taxa)):
        raise ValueError("Anomaly targets are absent from the saved taxa mapping")
    if not set(anomalies["Time"]).issubset(set(complete["Time"])):
        raise ValueError("Anomaly dates are absent from the prepared observations")
    interval_df = (
        read_prediction_interval(prediction_interval_tsv)
        if prediction_interval_tsv is not None
        else None
    )
    if interval_df is not None and not set(interval_df["species"]).issubset(
        set(dic_taxa.values())
    ):
        raise ValueError("Interval taxa are absent from the saved taxa mapping")

    predictions = None
    train_end = test_start = None
    if predictions_npz is not None:
        predictions = load_predictions(predictions_npz, scaler_path)
        lengths = [len(array) for array in predictions]
        if sum(lengths) != len(complete):
            raise ValueError("Prediction rows do not match the prepared observations")
        train_end, test_start = lengths[0], lengths[0] + lengths[1]
    if split_sizes_path is not None:
        saved = load_split_sizes(split_sizes_path)
        if predictions is not None and saved != (train_end, test_start):
            raise ValueError(
                "Saved split boundaries do not match the prediction arrays"
            )
        train_end, test_start = saved
    if test_start is not None and not 0 <= train_end <= test_start <= len(complete):
        raise ValueError("Saved split boundaries are outside the prepared observations")
    if test_start is not None and not set(anomalies["Time"]).issubset(
        set(complete["Time"].iloc[test_start:])
    ):
        raise ValueError("Anomaly dates do not match the saved test period")

    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.60, 0.40],
        horizontal_spacing=0.02,
        specs=[[{"type": "xy"}, {"type": "table"}]],
    )
    included_taxa = []
    trace_groups = []
    for target_col, taxa_name in dic_taxa.items():
        if target_col not in complete.columns:
            raise ValueError(
                f"Mapped target {target_col!r} is absent from the prepared table"
            )
        start = len(fig.data)
        visible = not included_taxa
        included_taxa.append(taxa_name)

        def add_scatter(**kwargs):
            fig.add_trace(go.Scatter(visible=visible, **kwargs), row=1, col=1)

        add_scatter(
            x=complete["Time"],
            y=complete[target_col],
            mode="lines+markers",
            name="Actual values",
            line=dict(width=2),
            hovertemplate="<b>Time:</b> %{x}<br><b>Abundance:</b> %{y:.4g}<extra></extra>",
        )
        target_anomalies = anomalies[anomalies["Target"] == target_col]
        add_scatter(
            x=target_anomalies["Time"],
            y=target_anomalies["Actual"],
            mode="markers",
            marker=dict(symbol="x", color="black", size=10),
            name="Anomalies",
            hovertemplate="<b>Time:</b> %{x}<br><b>Actual:</b> %{y:.4g}<extra></extra>",
        )
        if interval_df is not None:
            subset = interval_df[interval_df["species"] == taxa_name]
            if not subset.empty:
                times, upper, lower, mean = interval_values(
                    subset, complete, test_start
                )
                for values, name, color, dash in (
                    (mean, "Mean", "green", "dash"),
                    (upper, "Upper", "red", "dot"),
                    (lower, "Lower", "red", "dot"),
                ):
                    add_scatter(
                        x=times,
                        y=values,
                        mode="lines",
                        name=name,
                        line=dict(color=color, dash=dash),
                    )
                add_scatter(
                    x=times,
                    y=upper,
                    mode="lines",
                    showlegend=False,
                    line=dict(width=0),
                    hoverinfo="skip",
                )
                add_scatter(
                    x=times,
                    y=lower,
                    mode="lines",
                    fill="tonexty",
                    fillcolor="rgba(255,0,0,0.1)",
                    showlegend=False,
                    line=dict(width=0),
                    hoverinfo="skip",
                )
        if predictions is not None:
            index = parse_target_index(target_col)
            if index >= predictions[0].shape[1]:
                raise ValueError(f"Prediction arrays have no column for {target_col}")
            for values, first, last, name, color in (
                (predictions[0], 0, train_end, "Train prediction", "orange"),
                (
                    predictions[1],
                    train_end,
                    test_start,
                    "Validation prediction",
                    "purple",
                ),
                (predictions[2], test_start, len(complete), "Test prediction", "blue"),
            ):
                add_scatter(
                    x=complete["Time"].iloc[first:last],
                    y=values[:, index],
                    mode="lines",
                    name=name,
                    line=dict(color=color, dash="dot"),
                )
        if target_anomalies.empty:
            table = go.Table(
                header=dict(values=["No anomalies for selected taxon"]),
                cells=dict(values=[[]]),
                visible=visible,
            )
        else:
            display_cols = ["Time", "Actual", "Lower", "Upper", "Violation"]
            table = go.Table(
                header=dict(values=display_cols),
                cells=dict(
                    values=[target_anomalies[col].tolist() for col in display_cols],
                    align="left",
                ),
                visible=visible,
            )
        fig.add_trace(table, row=1, col=2)
        trace_groups.append(range(start, len(fig.data)))
    if not included_taxa:
        raise ValueError("No matching taxa columns were found in the prepared table")

    buttons = []
    for taxon, group in zip(included_taxa, trace_groups):
        visibility = [index in group for index in range(len(fig.data))]
        buttons.append(
            dict(
                label=taxon,
                method="update",
                args=[
                    {"visible": visibility},
                    {"title": f"Time series and anomalies for {taxon}"},
                ],
            )
        )
    fig.update_layout(
        title=f"Time series and anomalies for {included_taxa[0]}",
        xaxis_title="Time",
        yaxis_title="Abundance",
        template="plotly_white",
        margin=dict(l=60, r=20, t=100, b=120),
        legend=dict(orientation="h", y=-0.12, x=0.0, xanchor="left", yanchor="top"),
        updatemenus=[
            dict(
                active=0,
                buttons=buttons,
                direction="down",
                pad={"r": 10, "t": 10},
                showactive=True,
                x=0.0,
                xanchor="left",
                y=1.15,
                yanchor="top",
            )
        ],
    )
    os.makedirs(os.path.dirname(os.path.abspath(output_html)), exist_ok=True)
    pio.write_html(fig, output_html, auto_open=False)
    logger.info("Wrote interactive plot to %s", output_html)
    return fig
