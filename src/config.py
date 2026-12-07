"""Manuscript settings and default pipeline paths."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO_INPUT = ROOT / "data" / "sample_growth"
RESULTS = ROOT / "results"
PIXEL_SIZE_UM = 0.70
DEFAULT_INTERVAL_MINUTES = 5.0
JUNCTION_WINDOW_SIZE = 100
JUNCTION_THRESHOLD_RATIO = 0.5
EXTRACT_GLOBAL_ROI = True
EROSION_RADIUS = 0
BASELINE_FRAMES = 5
TEST_FRAMES = 1000
AGGREGATE_BY_FRAME = True

GROWTH_96H = "CRU000_timepoints_0_4_24_48_72_96_CRU000.json"
SAMPLE_STATS = "sample_growth.json"

CLAHE_CLIP_LIMIT = 0.05
CLAHE_KERNEL_SIZES = [(8, 8), (16, 16), (32, 32), (64, 64), (128, 128), (256, 256)]
CELLPOSE_DIAMETERS = [60, 70, 80, 90]
CELLPROB_THRESHOLD = -1e6
FLOW_THRESHOLD = 0.99
MIN_AREA_PX = 100
MAX_AREA_PX = 3000
EXCLUDE_BORDER_CELLS = True
CELLPOSE_MIN_SIZE = 15
CELLPOSE_ITERATIONS = 200
NORMALIZATION_PERCENTILES = [1, 99]
AFTER_MAX_AREA_PX = 450
DEFAULT_EXPERIMENT_FOLDERS = (
    "CRU000_timepoints_0_4_24_48_72_96",
    "CRU000_growth_cell_seeding_and_day_1",
    "CRU002", "CRU003", "CRU004", "CRU006", "CRU008", "CRU010", "CRU012",
)

EDTA_GROWTH = "CRU006_2025-07-17_15-04_CRU006 (OFFLINE).json"
EDTA_CONDITIONS = {
    "CRU006_2025-07-21_14-34_CRU006 - EDTA - 01Mm - EVERY5min (OFFLINE).json": "EDTA 0.1 mM",
    "CRU006_2025-07-22_14-33_CRU006 - EDTA - 5Mm - EVERY5min (OFFLINE).json": "EDTA 5 mM",
    "CRU006_2025-07-23_9-03_CRU006 - EDTA - 10Mm - EVERY5min (OFFLINE).json": "EDTA 10 mM",
}
GROWTH_CONDITIONS = {
    "CRU002_CRU002 - CH1 - 0.json": "HC Rep 1",
    "CRU003_CRU003 - CH1 - 0.json": "RSV-BR Rep 1",
    "CRU004_CRU004 - CH1 - 0.json": "RSV-BR Rep 2",
}
# v1 selected indices (0, 1, 4, 5) for Before, Trigger, and After.
SELECTED_REPLICATES = {
    "CRU002_CRU002 - CH1": ("HC Rep 1", "HLT", "HC (Control)"),
    "CRU008_CRU008 - CH1": ("HC Rep 2", "HLT", "HC (Control)"),
    "CRU003_CRU003 - CH2": ("RSV-BR Rep 1", "BQL", "RSV-BR (Infected)"),
    "CRU004_CRU004 - CH1": ("RSV-BR Rep 2", "BQL", "RSV-BR (Infected)"),
}
BEFORE_CONDITIONS = {
    f"{key} - 1 - BEFORE.json": label
    for key, (label, _, _) in SELECTED_REPLICATES.items()
}
TRIGGER_CONDITIONS = {
    f"{key} - 2 - TRIGGER - {trigger}.json": label
    for key, (label, trigger, _) in SELECTED_REPLICATES.items()
}
AFTER_CONDITIONS = {
    f"{key} - 3 - AFTER.json": label
    for key, (label, _, _) in SELECTED_REPLICATES.items()
}
GROUPS = {label: group for label, _, group in SELECTED_REPLICATES.values()}
UNSELECTED_CONDITIONS = {
    f"{key} - {phase}.json"
    for key in ("CRU010_CRU010 - CH1", "CRU012_CRU012 - CH2")
    for phase in ("1 - BEFORE", "2 - TRIGGER - HLT", "3 - AFTER")
}
ECCENTRICITY_CUTOFF = 0.85
TRIGGER_BASELINE_FRAMES = 1
