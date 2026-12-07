#!/usr/bin/env python3
"""Command-line entry point for the chip-r-us pipeline."""

import argparse
import logging
import math
from pathlib import Path

from src.config import DEMO_INPUT, PIXEL_SIZE_UM, RESULTS, ROOT


def main() -> int:
    """Parse paths and run the requested pipeline stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, help="Flat JPEG folder or a root containing CRU experiment folders.")
    parser.add_argument("--force_grid_search", action="store_true", help="Recompute cached parameters.")
    parser.add_argument("--output_dir", type=Path, help="Output directory. Defaults to results/ or results/demo/ with --demo.")
    parser.add_argument("--stats_dir", type=Path, help="Directory of existing statistics JSONs to analyze.")
    parser.add_argument(
        "--pixel_size", type=float, default=PIXEL_SIZE_UM, metavar="UM_PER_PX",
        help=f"Convert plot areas using this calibration. Manuscript calibration is {PIXEL_SIZE_UM:.2f} µm/px.",
    )
    parser.add_argument("--stage", choices=("all", "segment", "analyze"), default="all")
    parser.add_argument("--demo", action="store_true", help="Use the included growth series and results/demo.")
    args = parser.parse_args()
    if args.pixel_size is not None and (not math.isfinite(args.pixel_size) or args.pixel_size <= 0):
        parser.error("--pixel_size must be finite and positive")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    input_dir = args.input_dir or (DEMO_INPUT if args.demo else ROOT)
    output_dir = args.output_dir or (RESULTS / "demo" if args.demo else RESULTS)
    stats_dir = args.stats_dir or output_dir / "segmentation_stats"

    import matplotlib

    matplotlib.use("Agg")

    try:
        if args.stage in {"all", "segment"}:
            from src.preprocessing_segmentation import run_segmentation

            run_segmentation(input_dir, stats_dir, output_dir / "segmentation_overlay",
                             force_grid_search=args.force_grid_search)
        if args.stage in {"all", "analyze"}:
            from src.stats_and_plots import run_analysis

            run_analysis(stats_dir, output_dir / "plots", pixel_size_um=args.pixel_size,
                         sample_only=args.demo and args.input_dir is None)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
