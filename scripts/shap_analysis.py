"""Explain saved standard models without training or changing source artifacts."""

import argparse
import logging
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)


def _positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits-input", default="results/intermediate/splits.npz")
    parser.add_argument("--complete-input", default="results/tables/complete_df.csv")
    parser.add_argument("--dic-taxa", default="results/intermediate/dic_TargTax.pkl")
    parser.add_argument("--scaler-path", default="results/models/scaler.pkl")
    parser.add_argument("--tcn-path", default="results/models/tcn_model.h5")
    parser.add_argument("--lstm-path", default="results/models/lstm_model.h5")
    parser.add_argument(
        "--model-architecture",
        choices=("tcn_lstm", "lstm", "tcn"),
        default=None,
        help="Model to explain; defaults to config/profile.yaml. tcn explains one component.",
    )
    parser.add_argument("--tables-dir", default="results/tables/shap")
    parser.add_argument("--figures-dir", default="results/figures/shap")
    parser.add_argument("--values-dir", default="results/intermediate/shap")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--background-size", type=_positive_int, default=100)
    parser.add_argument("--explain-size", type=_positive_int, default=100)
    parser.add_argument("--nsamples", type=_positive_int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-display", type=_positive_int, default=20)
    parser.add_argument(
        "--targets",
        nargs="+",
        help="Target keys to explain, e.g. Target1 Target2; default: all",
    )
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 2**32 - 1")

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )
    try:
        from src.evaluation.shap_analysis import run_shap_analysis
        from src.utils.config import load_config

        architecture = args.model_architecture
        if architecture is None:
            architecture = load_config(
                os.path.join(ROOT_DIR, "config", "profile.yaml")
            )["model_architecture"]
        paths = run_shap_analysis(
            splits_input=args.splits_input,
            complete_input=args.complete_input,
            mapping_input=args.dic_taxa,
            scaler_path=args.scaler_path,
            tcn_path=args.tcn_path,
            lstm_path=args.lstm_path,
            model_architecture=architecture,
            tables_dir=args.tables_dir,
            figures_dir=args.figures_dir,
            values_dir=args.values_dir,
            split=args.split,
            background_size=args.background_size,
            explain_size=args.explain_size,
            nsamples=args.nsamples,
            seed=args.seed,
            max_display=args.max_display,
            targets=args.targets,
        )
    except ImportError as error:
        parser.exit(
            2,
            f"SHAP dependencies are unavailable: {error}. Use the environment.yaml environment.\n",
        )
    except (ValueError, FileNotFoundError, KeyError) as error:
        parser.error(str(error))
    logging.info("SHAP analysis complete; importance table: %s", paths["importance"])


if __name__ == "__main__":
    main()
