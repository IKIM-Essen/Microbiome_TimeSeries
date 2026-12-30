"""Create the input overview and model-results dashboard for an experiment."""

import argparse
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile", default=os.path.join(ROOT_DIR, "config", "profile.yaml")
    )
    parser.add_argument(
        "--output",
        help="Separate HTML output; defaults to the experiment's figures/dashboard.html",
    )
    parser.add_argument(
        "--input-only",
        action="store_true",
        help="Show raw sampling dates and metadata without requiring model outputs",
    )
    args = parser.parse_args()
    try:
        from src.visualization.dashboard import create_dashboard

        output = create_dashboard(args.profile, args.output, input_only=args.input_only)
    except (ValueError, FileNotFoundError, KeyError) as error:
        parser.error(str(error))
    print(f"Dashboard written to {output}")


if __name__ == "__main__":
    main()
