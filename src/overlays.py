"""Render segmentation boundaries and cell-level colormaps."""

from collections.abc import Iterator
from pathlib import Path

import cv2
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy.ndimage import find_objects

from .feature_extraction import CellStats


def label_contours(mask: NDArray) -> Iterator[NDArray]:
    """Trace external contours within label bounds using full-frame coordinates."""
    for label, bounds in enumerate(find_objects(mask), start=1):
        if bounds is None:
            continue
        rows, cols = bounds
        binary = (mask[bounds] == label).astype(np.uint8)
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE,
            offset=(cols.start, rows.start),
        )
        yield from contours


def save_segmentation_overlay(img_gray: NDArray, mask: NDArray, save_path: str | Path, thickness: int = 2) -> None:
    """Save external cell contours on the grayscale image."""
    img_rgb = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)
    for contour in label_contours(mask):
        cv2.drawContours(img_rgb, [contour], -1, (0, 0, 0), thickness)
    Image.fromarray(img_rgb).save(save_path)


def save_metric_colormap_overlay(
    img_gray: NDArray, label_mask: NDArray, stats: list[CellStats],
    metric_name: str, save_path: str | Path,
    vmin: float | None = None, vmax: float | None = None,
    cmap_name: str = "viridis", alpha: float = 0.7, filter_mask: NDArray | None = None,
) -> tuple[float, float, float, float]:
    """Save a metric overlay and return the field bounds in JPEG pixels."""
    fig, ax = plt.subplots(figsize=(10, 10), dpi=200)
    ax.imshow(img_gray, cmap='gray')
    max_label = np.max(label_mask)
    val_array = np.full(max_label + 1, np.nan)
    for s in stats:
        label_id = s.get("label")
        if label_id is not None and label_id <= max_label:
            val_array[label_id] = s[metric_name]

    metric_img = val_array[label_mask]
    valid_mask = ~np.isnan(metric_img) & (label_mask > 0)
    if filter_mask is not None: valid_mask = valid_mask & filter_mask

    colored_mask = np.zeros((*label_mask.shape, 4))
    cmap = plt.get_cmap(cmap_name)
    if vmin is None: vmin = np.nanmin(val_array)
    if vmax is None: vmax = np.nanmax(val_array)
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    colored_mask[valid_mask] = cmap(norm(metric_img[valid_mask]))
    colored_mask[valid_mask, 3] = alpha
    ax.imshow(colored_mask)

    draw_mask = label_mask.copy()
    if filter_mask is not None: draw_mask[~filter_mask] = 0
    for contour in label_contours(draw_mask):
        points = contour.squeeze()
        if points.ndim > 1:
            ax.plot(points[:, 0], points[:, 1], color="black", linewidth=0.5)

    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(metric_name.replace("_", " ").title(), fontsize=14, fontweight='bold')
    cbar.ax.tick_params(labelsize=10)
    ax.axis('off')
    pad_inches = 0.1
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    field = ax.get_window_extent(renderer)
    figure_bounds = fig.get_tightbbox(renderer).padded(pad_inches)
    origin_x = figure_bounds.x0 * fig.dpi
    origin_y = figure_bounds.y1 * fig.dpi
    fig.savefig(save_path, bbox_inches="tight", pad_inches=pad_inches, facecolor="white")
    plt.close(fig)
    return (field.x0 - origin_x, origin_y - field.y1,
            field.x1 - origin_x, origin_y - field.y0)
