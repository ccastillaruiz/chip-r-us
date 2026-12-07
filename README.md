# chip-r-us

chip-r-us segments cells in time-lapse brightfield microscopy of cellular barriers and measures changes in cell morphology, orientation, and junction fraction. This repository includes six growth images at 0, 4, 24, 48, 72, and 96 hours.

**Paper version.** The manuscript used Cellpose-SAM with `cellpose==4.1.1` and the original `cpsam` checkpoint. Use the pinned environment below to reproduce the manuscript workflow. [Cellpose 4.1.1 release](https://github.com/MouseLand/cellpose/releases/tag/v4.1.1)

Cellpose 4.2 and later offer additional models and the updated `cpsam_v2` checkpoint. The Cellpose authors report fewer spurious masks in low-contrast regions with this updated checkpoint. [Upstream Cellpose 4.2 update](https://github.com/MouseLand/cellpose/blob/v4.2.1.1/README.md)

## Example results

The 4-hour brightfield frame is shown alongside the Cellpose-SAM segmentation. Each outlined cell is colored by its projected area in pixels squared.

| Brightfield input | Segmentation colored by cell area |
| :---: | :---: |
| <img src="data/sample_growth/4_h.jpg" alt="Bundled brightfield image at 4 hours" width="360"> | <img src="docs/images/4h-segmentation-area.jpg" alt="Cellpose-SAM segmentation at 4 hours, with cell contours and colors indicating projected cell area" width="439"> |

The temporal plot shows mean projected cell area in µm² across the six growth frames. Points are frame means and the line is smoothed.

<img src="docs/images/growth-cell-area.jpg" alt="Mean projected cell area in square micrometers from 0 to 96 hours" width="580">

## Install and run the demo

You need Git and either [Micromamba](https://mamba.readthedocs.io/en/stable/installation/micromamba-installation.html) or Conda. The demo was verified on Linux with Python 3.10, Cellpose 4.1.1, and PyTorch 2.9.0 with CUDA 12.8. An NVIDIA GPU is recommended for the 144 inference evaluations on the first run. The CUDA PyTorch installation needs several gigabytes of free disk space, and the Cellpose-SAM checkpoint is about 1.2 GB.

### 1. Clone the repository and create the environment

```bash
git clone https://github.com/ccastillaruiz/chip-r-us.git
cd chip-r-us
git switch refactor/github-release
micromamba create -y -n cellpose-sam -c conda-forge python=3.10 pip
```

The commands below use `micromamba run`, which works without shell activation. With Conda, create the environment with `conda create -y -n cellpose-sam -c conda-forge python=3.10 pip` and replace `micromamba run -n cellpose-sam` with `conda run --no-capture-output -n cellpose-sam` in the remaining commands.

### 2. Install PyTorch and the project dependencies

For an NVIDIA GPU with a driver that supports CUDA 12.8, use these commands.

```bash
nvidia-smi
micromamba run -n cellpose-sam python -m pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128
```

For CPU-only Linux or Windows, use this PyTorch command instead. Cellpose-SAM segmentation is considerably slower on the CPU.

```bash
micromamba run -n cellpose-sam python -m pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cpu
```

For other platforms or CUDA builds, use the matching Torch and Torchvision wheels listed for PyTorch 2.9.0. [Official PyTorch wheel commands](https://pytorch.org/get-started/previous-versions/#v290)

Install the rest of the dependencies and check the environment.

```bash
micromamba run -n cellpose-sam python -m pip install -r requirements.txt
micromamba run -n cellpose-sam python -m pip check
micromamba run -n cellpose-sam python -c "from importlib.metadata import version; from cellpose import models; import torch; print('Cellpose:', version('cellpose'), '| PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available())"
```

The final command should report Cellpose `4.1.1` and PyTorch `2.9.0` with an optional build suffix. If you installed an NVIDIA build, check that it reports `CUDA available: True` before starting the demo. If CUDA is unavailable, check the NVIDIA driver and the PyTorch wheel installed in this environment.

### 3. Run the six-image demo

```bash
micromamba run -n cellpose-sam python run_pipeline.py --demo
```

The first run downloads the `cpsam` checkpoint if it is absent from the local Cellpose model cache (normally `~/.cellpose/models/`). Internet access is needed for this download. The pipeline then tests 24 parameter combinations on each of the six images and logs the winning settings. On Linux, set `CUDA_VISIBLE_DEVICES=1` before the command to select the second GPU. The pipeline defaults to GPU index 0. [Cellpose 4.1.1 source and setup](https://github.com/MouseLand/cellpose/tree/v4.1.1)

The verified `cpsam` checkpoint has SHA-256 `e1440429eb384f95afe32bcba6510f90d518eaedc917ede549bed6804004abe2`.

Look for `results/demo/segmentation_stats/sample_growth.json`, the overlays in `results/demo/segmentation_overlay/`, and five temporal plots plus one polar plot in `results/demo/plots/`. The demo uses literal timepoints of 0, 4, 24, 48, 72, and 96 hours. It skips pairwise tests and Excel export because the sample contains one condition. Figures are saved with Matplotlib's non-interactive Agg backend.

On reruns, each frame with a matching image and search settings runs one inference with the cached winning parameters. The updated scoring rule invalidates caches created before border exclusion was applied during candidate scoring. Add `--force_grid_search` to repeat the full search for every frame.

To regenerate the demo plots, first run the demo to produce its statistics JSON, then run the analysis stage.

```bash
micromamba run -n cellpose-sam python run_pipeline.py --demo --stage analyze
```

## Custom datasets

Provide either a flat folder of `.jpg` files or a dataset root with `CRU*/<series>/*.jpg`. For regularly sampled time-lapse series, start each filename with an integer timestamp in milliseconds, for example `1748427553858_frame.jpg`. Plots start at zero and use the inferred interval rounded to whole minutes. Analysis defaults to five minutes when the stored interval is missing or is one minute or less. Include `EVERY<n>min` in the series name to set the interval explicitly. When the statistics filename contains `timepoints` or `sample_growth`, or the analysis label contains `96h`, the plot reads the filename prefix as elapsed hours, as in `24_h.jpg`.

```bash
micromamba run -n cellpose-sam python run_pipeline.py --input_dir /path/to/data --output_dir results/study
micromamba run -n cellpose-sam python run_pipeline.py --stage analyze --output_dir results/study
```

Use `--stage segment` to write segmentation artifacts only, `--stage analyze` to reuse existing JSONs, or `--stage all` for both. The default `--pixel_size 0.70` converts area values for plots using 0.70 µm/px. Segmentation area thresholds and JSON area values use px². `--stats_dir` sets the directory used to write and read statistics and defaults to `segmentation_stats/` under the selected output directory.

Nested series use a flattened JSON name. For example, `CRU002/CRU002 - CH1 - 0/` becomes `CRU002_CRU002 - CH1 - 0.json`. These legacy names activate the available v1 manuscript comparisons and replicate labels. Missing conditions are logged and skipped. Other series receive individual plots.

## Methods

1. Convert each JPEG to grayscale, apply contrast-limited adaptive histogram equalization (CLAHE), and use Cellpose-SAM's 1st–99th percentile intensity normalization. The per-frame search evaluates six square CLAHE kernels (8, 16, 32, 64, 128, and 256 px per side) with a 0.05 clip limit and four Cellpose-SAM diameters (60, 70, 80, and 90 px at 0.70 µm/px). The cell probability threshold is −10⁶ and the flow error threshold is 0.99.
2. Remove border-touching masks from each candidate, then count masks with projected areas of 100–3000 px² inclusive (49–1470 µm² at 0.70 µm/px). Choose the candidate with the highest count, keeping the first candidate in grid order on ties. Relabel connected components in the winning mask and reapply the area cutoff before measuring area, solidity, eccentricity, axial orientation modulo 180°, and the fraction of eight-neighbor perimeter pixels that contact another cell. Frames without retained cells are skipped.
3. For junction overlays, mark 100 × 100 px windows whose mean junction fraction is below half the frame-wide cell mean. For series with matching frame dimensions, crop the overlays to the largest rectangle in the intersection of valid windows across frames with retained cells, when such a rectangle exists. The crop follows the same field of view in the contour and color overlays. Frame summary statistics use all retained cells.
4. Calculate temporal curves from per-frame means. The v1 EDTA and After presets use the first five frames for percent normalization, and Trigger uses the first frame. The After temporal comparison applies a 450 px² upper area cutoff. Temporal comparisons use two-sided Mann–Whitney U with the absolute magnitude of Cliff's delta. Polar plots show symmetric axial orientation histograms, and Kuiper comparisons use the circular mean orientation of each frame in the manuscript presets.

## Repository layout

```text
chip-r-us/
├── run_pipeline.py
├── src/
│   ├── config.py
│   ├── preprocessing_segmentation.py
│   ├── feature_extraction.py
│   ├── overlays.py
│   └── stats_and_plots.py
├── data/
│   └── sample_growth/
│       ├── 0_h.jpg
│       ├── 4_h.jpg
│       ├── 24_h.jpg
│       ├── 48_h.jpg
│       ├── 72_h.jpg
│       └── 96_h.jpg
├── docs/
│   └── images/                # Selected demo outputs shown above
├── requirements.txt
└── README.md
```

## Outputs

| Path under the output directory | Contents |
| --- | --- |
| `segmentation_stats/<series>.json` | Series name, frame interval, cell counts, frame means, and per-cell values under `all_values`. |
| `segmentation_stats/<series>_opt_params.json` | Winning CLAHE and Cellpose parameters for each frame and identifiers for cache validation. |
| `segmentation_overlay/<series>/` | JPEGs with black cell contours, plus area, eccentricity, solidity, orientation, and junction-fraction overlays under `colormaps/`. |
| `segmentation_overlay/<series>_roi/` | Additional overlay crops when a shared valid rectangle is available. |
| `plots/<metric>/` and `plots/polar_lines/` | Temporal JPEGs for five metrics and polar orientation JPEGs. |
| `statistical_results_table.xlsx` | Filterable workbook of eligible comparisons with supplementary figure labels, significance formatting, and effect sizes where applicable. |

## Citation

When using chip-r-us, cite the accompanying manuscript and identify the repository revision used in your analysis.
