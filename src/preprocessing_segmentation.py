"""Adaptive CLAHE and Cellpose-SAM segmentation of brightfield series."""

import hashlib
import json
import logging
import os
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from skimage import exposure, img_as_ubyte, measure
from skimage.segmentation import clear_border

from . import config
from .feature_extraction import compute_mask_stats, get_valid_window_mask, maximal_rectangle
from .overlays import save_metric_colormap_overlay, save_segmentation_overlay
from .stats_and_plots import natural_sort

if TYPE_CHECKING:
    from cellpose.models import CellposeModel

LOGGER = logging.getLogger(__name__)
METRIC_OVERLAYS = (
    ("area", "area", 200, 2000, "turbo"),
    ("eccentricity", "eccentricity", 0.0, 1.0, "plasma"),
    ("solidity", "solidity", 0.8, 1.0, "viridis"),
    ("orientation", "orientation", 0.0, 180.0, "hsv"),
    ("junction_fraction", "junction", 0.0, 1.0, "magma"),
)


def image_names(folder: Path) -> list[str]:
    """Return naturally ordered JPEG names for a single series."""
    return natural_sort([path.name for path in folder.iterdir()
                         if path.is_file() and path.suffix.lower() == ".jpg"])


def discover_series(root: Path) -> list[tuple[Path, str]]:
    """Find a flat series or experiment/subfolder series with legacy output names."""
    if image_names(root):
        return [(root, root.name)]
    if root.name.startswith("CRU"):
        subfolders = [(folder, f"{root.name}/{folder.name}")
                      for folder in sorted(root.iterdir(), reverse=True)
                      if folder.is_dir() and image_names(folder)]
        if subfolders:
            return subfolders
    series = []
    for experiment in sorted(root.iterdir()):
        if not experiment.is_dir():
            continue
        if root.resolve() == config.ROOT:
            selected = experiment.name in config.DEFAULT_EXPERIMENT_FOLDERS
        else:
            selected = experiment.name.startswith("CRU")
        if selected:
            series.extend(discover_series(experiment))
    return series


def write_json(path: Path, payload: dict) -> None:
    """Replace a JSON artifact only after serialization succeeds."""
    stream = NamedTemporaryFile(mode="w", dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            json.dump(payload, stream, indent=2, allow_nan=False)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def valid_labels(mask: NDArray) -> NDArray:
    """Return IDs within the inclusive projected area range."""
    areas = np.bincount(mask.ravel())
    areas[0] = 0
    return np.flatnonzero((areas >= config.MIN_AREA_PX) & (areas <= config.MAX_AREA_PX))


def segment_series(
    model: "CellposeModel", folder: Path, name: str, stats_dir: Path, overlays_dir: Path,
    force_grid_search: bool,
) -> int:
    """Run the original per-frame search and emit the series artifacts."""
    frames = image_names(folder)
    series_id = name.replace("/", "_")
    cache_path = stats_dir / f"{series_id}_opt_params.json"
    cache = json.loads(cache_path.read_text()) if cache_path.is_file() else {}
    overlay_dir = overlays_dir / series_id
    colormaps = overlay_dir / "colormaps"
    colormaps.mkdir(parents=True, exist_ok=True)

    grid = tuple(product(config.CLAHE_KERNEL_SIZES, config.CELLPOSE_DIAMETERS))
    settings = hashlib.sha256(repr((
        grid, config.CLAHE_CLIP_LIMIT, config.CELLPROB_THRESHOLD, config.FLOW_THRESHOLD,
        config.MIN_AREA_PX, config.MAX_AREA_PX, config.EXCLUDE_BORDER_CELLS,
        config.CELLPOSE_MIN_SIZE, config.CELLPOSE_ITERATIONS, config.NORMALIZATION_PERCENTILES,
    )).encode()).hexdigest()

    timepoints = {}
    global_valid = None
    roi_shape_matches = True
    metric_fields: dict[Path, tuple[float, float, float, float]] = {}
    for index, frame in enumerate(frames, start=1):
        path = folder / frame
        image_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        with Image.open(path) as image:
            grayscale = np.array(image.convert("L"))
        previous = cache.get(frame, {})
        cached = (not force_grid_search and previous.get("settings_sha256") == settings
                  and previous.get("image_sha256") == image_hash)
        candidates = ((tuple(previous["kernel_size"]), previous["diameter"]),) if cached else grid
        LOGGER.info("%s frame %d/%d (%s), %d parameter candidate(s)",
                    name, index, len(frames), frame, len(candidates))

        best_count = -1
        best_masks = best_image = None
        best_params = {}
        last_kernel = None
        for kernel, diameter in candidates:
            if kernel != last_kernel:
                processed = img_as_ubyte(exposure.equalize_adapthist(
                    grayscale, clip_limit=config.CLAHE_CLIP_LIMIT, kernel_size=kernel,
                ))
                last_kernel = kernel
            masks, _, _ = model.eval(
                processed, diameter=diameter, flow_threshold=config.FLOW_THRESHOLD,
                cellprob_threshold=config.CELLPROB_THRESHOLD, min_size=config.CELLPOSE_MIN_SIZE,
                niter=config.CELLPOSE_ITERATIONS,
                normalize={"percentile": config.NORMALIZATION_PERCENTILES, "normalize": True},
            )
            # The source scores candidates by the number of area-valid labels.
            # Border removal is applied to the winning mask before measurement.
            count = len(valid_labels(masks))
            if count > best_count:
                best_count, best_masks, best_image = count, masks.copy(), processed
                best_params = {
                    "clip_limit": config.CLAHE_CLIP_LIMIT, "kernel_size": list(kernel),
                    "cellprob_threshold": config.CELLPROB_THRESHOLD,
                    "flow_threshold": config.FLOW_THRESHOLD, "diameter": diameter,
                    "valid_cells_found": count, "settings_sha256": settings,
                    "image_sha256": image_hash,
                }
        cache[frame] = best_params
        write_json(cache_path, cache)
        LOGGER.info("%s winner: kernel %s, diameter %s, %d area-valid masks",
                    frame, best_params["kernel_size"], best_params["diameter"], best_count)
        if config.EXCLUDE_BORDER_CELLS:
            best_masks = clear_border(best_masks)
        kept = np.isin(best_masks, valid_labels(best_masks)) * best_masks
        labels = measure.label(kept).astype(np.int32)
        # Relabeling can split a valid original mask into undersized fragments.
        labels[~np.isin(labels, valid_labels(labels))] = 0
        cells = compute_mask_stats(labels)
        if not cells:
            LOGGER.warning("No valid cells in %s", path)
            continue

        window_valid = get_valid_window_mask(
            labels, cells, config.JUNCTION_WINDOW_SIZE, config.JUNCTION_THRESHOLD_RATIO,
        )
        if global_valid is None:
            global_valid = window_valid.copy()
        elif global_valid.shape == window_valid.shape:
            global_valid &= window_valid
        else:
            roi_shape_matches = False

        save_segmentation_overlay(best_image, labels, overlay_dir / frame)
        for metric, prefix, vmin, vmax, cmap in METRIC_OVERLAYS:
            metric_path = colormaps / f"{prefix}_{frame}"
            metric_fields[metric_path] = save_metric_colormap_overlay(
                best_image, labels, cells, metric, metric_path,
                vmin=vmin, vmax=vmax, cmap_name=cmap,
                filter_mask=window_valid if metric == "junction_fraction" else None,
            )
        metrics = ("area", "solidity", "eccentricity", "orientation", "junction_fraction")
        means = np.array([[cell[metric] for metric in metrics] for cell in cells]).mean(axis=0)
        timepoints[frame] = {
            "num_cells": len(cells),
            **{f"mean_{metric}": float(mean) for metric, mean in zip(metrics, means)},
            "all_values": {f"mean_{metric}": [cell[metric] for cell in cells] for metric in metrics},
        }

    if config.EXTRACT_GLOBAL_ROI and global_valid is not None and roi_shape_matches:
        x, y, width, height = maximal_rectangle(global_valid)
        if width and height:
            roi_dir = overlays_dir / f"{series_id}_roi"
            source_h, source_w = global_valid.shape
            for frame in timepoints:
                paths = [overlay_dir / frame]
                paths.extend(colormaps / f"{prefix}_{frame}" for _, prefix, *_ in METRIC_OVERLAYS)
                for path in paths:
                    target = roi_dir / path.relative_to(overlay_dir)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    bounds = (x, y, x + width, y + height)
                    if path in metric_fields:
                        left, top, right, bottom = metric_fields[path]
                        scale_x = (right - left) / source_w
                        scale_y = (bottom - top) / source_h
                        bounds = (
                            round(left + x * scale_x),
                            round(top + y * scale_y),
                            round(left + (x + width) * scale_x),
                            round(top + (y + height) * scale_y),
                        )
                    with Image.open(path) as image:
                        image.crop(bounds).save(target)

    if not timepoints:
        LOGGER.warning("No valid timepoints in %s", folder)
        return 0
    try:
        timestamps = [int(frame.split("_")[0]) for frame in frames]
        intervals = np.diff(timestamps) / 60000
        interval = max(1, int(np.round(intervals[0]))) if len(set(intervals)) == 1 else 1
    except ValueError:
        interval = 1
    write_json(stats_dir / f"{series_id}.json", {
        "folder": name, "interval": interval, "timepoints": timepoints,
    })
    return len(timepoints)


def run_segmentation(input_dir: Path, stats_dir: Path, overlays_dir: Path,
                     force_grid_search: bool = False) -> None:
    """Segment every discovered series using one Cellpose-SAM model."""
    series = discover_series(input_dir)
    if not series:
        raise ValueError(f"No JPEG series found under {input_dir}")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    from cellpose import models

    model = models.CellposeModel(gpu=True, pretrained_model="cpsam")
    stats_dir.mkdir(parents=True, exist_ok=True)
    total = sum(segment_series(model, folder, name, stats_dir, overlays_dir, force_grid_search)
                for folder, name in series)
    if not total:
        raise ValueError("Segmentation produced no valid timepoints")
