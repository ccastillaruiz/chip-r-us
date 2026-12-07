"""Cell morphology and junction-fraction measurements."""

from typing import TypedDict

import numpy as np
from numpy.typing import NDArray
from skimage.measure import regionprops


class CellStats(TypedDict):
    label: int
    area: float
    solidity: float
    eccentricity: float
    orientation: float
    junction_fraction: float


def maximal_rectangle(matrix: NDArray[np.bool_]) -> tuple[int, int, int, int]:
    """Return x, y, width, and height of the largest true rectangle."""
    rows, cols = matrix.shape
    heights = np.zeros(cols, dtype=int)
    max_area = 0
    best_rect = (0, 0, 0, 0)

    for i in range(rows):
        heights = np.where(matrix[i], heights + 1, 0)
        stack = []
        for j in range(cols + 1):
            h = heights[j] if j < cols else 0
            while stack and h < heights[stack[-1]]:
                h_idx = stack.pop()
                height = heights[h_idx]
                width = j if not stack else j - stack[-1] - 1
                area = height * width
                if area > max_area:
                    max_area = area
                    x = stack[-1] + 1 if stack else 0
                    y = i - height + 1
                    best_rect = (x, y, width, height)
            stack.append(j)
    return best_rect

def get_valid_window_mask(
    label_mask: NDArray, stats: list[CellStats], window_size: int, threshold_ratio: float,
) -> NDArray[np.bool_]:
    """Mark blocks whose mean junction fraction meets the global threshold."""
    H, W = label_mask.shape
    valid_mask = np.ones((H, W), dtype=bool)
    if not stats: return valid_mask
    mean_jf_global = np.mean([s["junction_fraction"] for s in stats])
    threshold = mean_jf_global * threshold_ratio
    max_label = np.max(label_mask)
    jf_map = np.full(max_label + 1, np.nan)

    for s in stats:
        jf_map[s["label"]] = s["junction_fraction"]

    for y in range(0, H, window_size):
        for x in range(0, W, window_size):
            y_end = min(y + window_size, H)
            x_end = min(x + window_size, W)
            block = label_mask[y:y_end, x:x_end]
            unique_labels = np.unique(block)
            unique_labels = unique_labels[unique_labels > 0]
            if len(unique_labels) > 0:
                block_vals = jf_map[unique_labels]
                block_vals = block_vals[~np.isnan(block_vals)]
                if len(block_vals) > 0:
                    block_mean_jf = np.mean(block_vals)
                    if block_mean_jf < threshold:
                        valid_mask[y:y_end, x:x_end] = False
    return valid_mask

def compute_mask_stats(label_mask: NDArray, search_radius: int = 1) -> list[CellStats]:
    """Measure labeled regions and their contact with neighboring labels."""
    stats = []
    is_perim = np.zeros_like(label_mask, dtype=bool)
    for dx in [-1, 0, 1]:
        for dy in [-1, 0, 1]:
            if dx == 0 and dy == 0: continue
            shifted = np.roll(np.roll(label_mask, dx, axis=0), dy, axis=1)
            if dx > 0: shifted[:dx, :] = 0
            if dx < 0: shifted[dx:, :] = 0
            if dy > 0: shifted[:, :dy] = 0
            if dy < 0: shifted[:, dy:] = 0
            is_perim |= (label_mask > 0) & (label_mask != shifted)

    is_junct = np.zeros_like(label_mask, dtype=bool)
    for dx in range(-search_radius, search_radius + 1):
        for dy in range(-search_radius, search_radius + 1):
            if dx == 0 and dy == 0: continue
            shifted = np.roll(np.roll(label_mask, dx, axis=0), dy, axis=1)
            if dx > 0: shifted[:dx, :] = 0
            if dx < 0: shifted[dx:, :] = 0
            if dy > 0: shifted[:, :dy] = 0
            if dy < 0: shifted[:, dy:] = 0
            is_junct |= (label_mask > 0) & (shifted > 0) & (label_mask != shifted)

    is_junct = is_junct & is_perim
    max_id = label_mask.max() + 1
    perim_counts = np.bincount(label_mask[is_perim], minlength=max_id)
    junct_counts = np.bincount(label_mask[is_junct], minlength=max_id)

    for prop in regionprops(label_mask):
        if prop.area < 10: continue
        lbl = prop.label
        p_count = perim_counts[lbl]
        j_count = junct_counts[lbl]
        junction_fraction = j_count / p_count if p_count > 0 else 0.0
        junction_fraction = min(1.0, max(0.0, junction_fraction))
        stats.append({
            "label": lbl,
            "area": float(prop.area),
            "solidity": float(prop.solidity),
            "eccentricity": float(prop.eccentricity),
            "orientation": float(np.degrees(prop.orientation) % 180),
            "junction_fraction": float(junction_fraction)
        })
    return stats
