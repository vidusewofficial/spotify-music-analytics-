"""End-to-end data pipeline.

    python -m src.pipeline            # download (if needed), clean, build DB
    python -m src.pipeline --figures  # ...and export static report figures

Steps: acquire -> validate -> clean -> save processed CSVs -> build SQLite.
"""

from __future__ import annotations

import argparse
import json
import logging

from src import config
from src.data_cleaning import clean_dataset, save_processed
from src.data_loader import load_raw_data, validate_raw_data
from src.database import create_database, table_counts

logger = logging.getLogger(__name__)


def run_pipeline(export_figures: bool = False) -> dict:
    """Run the full pipeline and return a summary dictionary."""
    raw = load_raw_data(download_if_missing=True)
    validation = validate_raw_data(raw, strict=True)
    logger.info("Raw data: %s rows x %s columns", validation.n_rows, validation.n_columns)

    tracks, memberships, report = clean_dataset(raw)
    report["validation"] = validation.to_dict()
    save_processed(tracks, memberships, report)
    create_database(tracks, memberships)

    summary = {
        "tracks": len(tracks),
        "memberships": len(memberships),
        "database": table_counts(),
    }
    if export_figures:
        from src.visualizations import save_static_figures

        summary["figures"] = [p.name for p in save_static_figures(tracks, memberships)]
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--figures", action="store_true", help="export static PNG figures")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    summary = run_pipeline(export_figures=args.figures)
    print(json.dumps(summary, indent=2))
    print(f"Processed data written to {config.PROCESSED_DIR.relative_to(config.PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
