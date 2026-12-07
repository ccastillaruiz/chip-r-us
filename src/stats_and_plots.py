"""Temporal and polar plots, pairwise tests, and workbook export."""

import json
import logging
import os
import re
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import seaborn as sns
from astropy.stats import kuiper_two
from scipy.ndimage import gaussian_filter1d
from scipy.stats import circmean, mannwhitneyu

from .config import (
    AFTER_CONDITIONS, AFTER_MAX_AREA_PX, AGGREGATE_BY_FRAME, BASELINE_FRAMES,
    BEFORE_CONDITIONS, DEFAULT_INTERVAL_MINUTES, ECCENTRICITY_CUTOFF,
    EDTA_CONDITIONS, EDTA_GROWTH, GROUPS, GROWTH_96H, GROWTH_CONDITIONS,
    SAMPLE_STATS, TEST_FRAMES, TRIGGER_BASELINE_FRAMES, TRIGGER_CONDITIONS,
    UNSELECTED_CONDITIONS,
)

LOGGER = logging.getLogger(__name__)
global_stats_list: list[dict[str, str | float]] = []


def apply_plot_style() -> None:
    """Apply the original manuscript figure style."""
    sns.set_style("ticks")
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
    plt.rcParams['axes.linewidth'] = 1.5
    plt.rcParams['xtick.major.width'] = 1.5
    plt.rcParams['ytick.major.width'] = 1.5
    plt.rcParams['xtick.major.size'] = 5
    plt.rcParams['ytick.major.size'] = 5
    plt.rcParams['xtick.direction'] = 'out'
    plt.rcParams['ytick.direction'] = 'out'
    plt.rcParams['legend.frameon'] = False


def natural_sort(l: list[str]) -> list[str]:
    """Sort filenames by numeric components where present."""
    convert = lambda text: int(text) if text.isdigit() else text.lower()
    alphanum_key = lambda key: [convert(c) for c in re.split('([0-9]+)', key)]
    return sorted(l, key=alphanum_key)


def save_statistics_to_excel(filepath: str | Path = "statistical_results_table.xlsx") -> None:
    """Export comparison rows as a formatted, filterable Excel table."""
    if not global_stats_list:
        return

    import pandas as pd
    from openpyxl import load_workbook
    from openpyxl.worksheet.table import Table, TableStyleInfo
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter

    df_stats = pd.DataFrame(global_stats_list)

    # 1. Diccionario de mapeo para las figuras del Supplementary Information
    figure_map = {
        ("after_vs_trigger", "Junction Fraction"): "SI Figure 7",
        ("after_vs_trigger", "Solidity"): "SI Figure 8",
        ("after_vs_trigger", "Orientation"): "SI Figure 9",
        ("after_vs_trigger", "Area"): "SI Figure 10",
        ("after_vs_trigger", "Eccentricity"): "SI Figure 11",
        ("edta_vs_growth", "Junction Fraction"): "SI Figure 12",
        ("edta_vs_growth", "Eccentricity"): "SI Figure 13",
        ("edta_vs_growth", "Area"): "SI Figure 14",
        ("edta_vs_growth", "Solidity"): "SI Figure 15"
    }

    # Insertar la columna de la figura suplementaria
    df_stats.insert(0, "Supplementary Figure", df_stats.apply(
        lambda row: figure_map.get((row["Experiment"], row["Metric"]), "N/A"), axis=1
    ))

    # 2. Asignar el orden numérico exacto
    order_map = {
        "SI Figure 7": 1, "SI Figure 8": 2, "SI Figure 9": 3,
        "SI Figure 10": 4, "SI Figure 11": 5, "SI Figure 12": 6,
        "SI Figure 13": 7, "SI Figure 14": 8, "SI Figure 15": 9
    }

    df_stats.insert(0, "Order", df_stats["Supplementary Figure"].apply(
        lambda x: order_map.get(x, 0)
    ))

    # 3. Limpieza de nombres de los experimentos
    exp_name_map = {
        "after_vs_trigger": "After vs Trigger",
        "edta_vs_growth": "EDTA vs Growth",
        "crecimiento": "Growth",
        "before": "Before",
        "trigger": "Trigger",
        "edta": "EDTA",
        "edta_growth": "EDTA Growth",
        "cru000_96h": "Growth (96h)"
    }

    df_stats["Experiment"] = df_stats["Experiment"].apply(
        lambda x: exp_name_map.get(x, str(x).replace("_", " ").title())
    )

    # 4. Crear la nueva columna de Significancia (Asteriscos) junto al p-value
    def get_significance_label(p):
        try:
            val = float(p)
            if val < 0.001: return "*** (p < 0.001)"
            elif val < 0.01: return "** (p < 0.01)"
            elif val < 0.05: return "* (p < 0.05)"
            else: return "ns (p ≥ 0.05)"
        except:
            return "N/A"

    p_val_idx = df_stats.columns.get_loc("p-value")
    df_stats.insert(p_val_idx + 1, "Significance", df_stats["p-value"].apply(get_significance_label))

    # 5. Ordenar el DataFrame para que las figuras aparezcan secuencialmente
    df_stats = df_stats.sort_values(
        by=["Order", "Experiment", "Metric"],
        key=lambda col: col.replace({0: 999}) if col.name == "Order" else col
    )

    # Guardar temporalmente con Pandas
    df_stats.to_excel(filepath, index=False, engine='openpyxl')

    # 6. Aplicar formato avanzado con Openpyxl
    wb = load_workbook(filepath)
    ws = wb.active

    max_row = ws.max_row
    max_col = ws.max_column

    # Crear la tabla formal (Añade filtros a la primera fila automáticamente)
    ref = f"A1:{get_column_letter(max_col)}{max_row}"
    tab = Table(displayName="StatisticalResults", ref=ref)
    style = TableStyleInfo(name="TableStyleMedium9", showFirstColumn=False,
                           showLastColumn=False, showRowStripes=True, showColumnStripes=False)
    tab.tableStyleInfo = style
    ws.add_table(tab)

    # Marcar en negrita toda la fila si el p-valor es significativo (< 0.05)
    p_val_col_idx = df_stats.columns.get_loc("p-value") + 1 # openpyxl usa índices base 1
    bold_font = Font(bold=True)

    for row in range(2, max_row + 1): # Empieza en la fila 2 saltando la cabecera
        cell_p_val = ws.cell(row=row, column=p_val_col_idx).value
        try:
            if float(cell_p_val) < 0.05:
                for col in range(1, max_col + 1):
                    ws.cell(row=row, column=col).font = bold_font
        except:
            pass # Para ignorar valores no numéricos en caso de que existan

    # Ensanchar las columnas para asegurar la legibilidad del texto
    for col in range(1, max_col + 1):
        ws.column_dimensions[get_column_letter(col)].width = 20

    # Guardar sobrescribiendo el archivo final
    wb.save(filepath)
    print(f"\n[INFO] Todas las estadísticas exportadas y formateadas en Excel nativo: {filepath}")




def plot_temporal_metrics_with_ks(
    stats_dir: str | Path, json_files: list[str] | None = None,
    save_dir: str | Path | None = None, save_name: str | None = None,
    min_ecc: float | None = None, max_ecc: float | None = None,
    min_area: float | None = None, max_area: float | None = None,
    label_mapping: dict[str, str] | None = None, smooth_lines: bool = True,
    smoothing_sigma: float = 2, ks_eval_points: int | None = None,
    aggregate_by_frame: bool = False, group_mapping: dict[str, str] | None = None,
    pixel_size_um: float | None = None, baseline_json_files: list[str] | None = None,
    baseline_calc_pts: int = BASELINE_FRAMES, norm_mode: str | None = None,
    baseline_from_start: bool = False, area_filter_in_pixels: bool = False,
) -> None:
    """Plot frame means and collect the v1 Mann–Whitney comparisons."""
    all_data = []
    raw_distributions = {}

    if json_files is None:
        json_files = [f for f in os.listdir(stats_dir) if f.endswith(".json")]
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)

    metrics_list = ["mean_area", "mean_solidity", "mean_eccentricity", "mean_orientation", "mean_junction_fraction"]
    loaded_experiments = []
    min_len = float('inf')

    for jf in json_files:
        path = os.path.join(stats_dir, jf)
        with open(path, "r") as f:
            data = json.load(f)
            folder_name = data["folder"]
            tp_sorted = natural_sort(list(data["timepoints"].keys()))
            display_label = label_mapping[jf] if label_mapping is not None and jf in label_mapping else folder_name
            current_len = len(tp_sorted)
            if current_len < min_len: min_len = current_len
            loaded_experiments.append((data, tp_sorted, display_label, jf))

    for idx_f, (data, tp_sorted, exp_label, jf) in enumerate(loaded_experiments):
        main_jf = json_files[idx_f]
        interval_mins = data.get("interval", DEFAULT_INTERVAL_MINUTES)
        if interval_mins <= 1.0: interval_mins = DEFAULT_INTERVAL_MINUTES
        match = re.search(r'every\s*(\d+)\s*min', main_jf.lower() + " " + exp_label.lower())
        if match: interval_mins = float(match.group(1))

        is_literal_hours = (
            "timepoints" in main_jf.lower()
            or "sample_growth" in main_jf.lower()
            or "96h" in exp_label.lower()
        )
        tp_to_process = tp_sorted[:min_len]
        timepoints = data["timepoints"]
        raw_distributions[exp_label] = {m: [] for m in metrics_list}

        # BASELINE
        base_scalars = {m: None for m in metrics_list}
        if norm_mode in ['percent', 'absolute']:
            b_file = baseline_json_files[idx_f] if baseline_json_files else main_jf
            b_path = os.path.join(stats_dir, b_file)
            if os.path.exists(b_path):
                with open(b_path, "r") as f:
                    b_data = json.load(f)
                b_tps = natural_sort(list(b_data["timepoints"].keys()))

                if baseline_from_start:
                    b_eval_tps = b_tps[:baseline_calc_pts] if baseline_calc_pts else b_tps
                else:
                    b_eval_tps = b_tps[-baseline_calc_pts:] if baseline_calc_pts else b_tps

                b_accum = {m: [] for m in metrics_list}
                area_mult = (pixel_size_um ** 2) if pixel_size_um is not None else 1.0

                for bt in b_eval_tps:
                    bt_raw = b_data["timepoints"][bt]["all_values"]
                    br_area = bt_raw.get("mean_area", [])
                    br_sol = bt_raw.get("mean_solidity", [])
                    br_ecc = bt_raw.get("mean_eccentricity", [])
                    br_ori = bt_raw.get("mean_orientation", [])
                    br_junc = bt_raw.get("mean_junction_fraction", [])

                    for i in range(len(br_ecc)):
                        ecc_val = br_ecc[i]
                        area_val = br_area[i] * area_mult
                        if min_ecc is not None and ecc_val < min_ecc: continue
                        if max_ecc is not None and ecc_val > max_ecc: continue
                        filter_area = br_area[i] if area_filter_in_pixels else area_val
                        if min_area is not None and filter_area < min_area: continue
                        if max_area is not None and filter_area > max_area: continue

                        b_accum["mean_area"].append(area_val)
                        b_accum["mean_solidity"].append(br_sol[i])
                        b_accum["mean_eccentricity"].append(br_ecc[i])
                        b_accum["mean_orientation"].append(br_ori[i])
                        if i < len(br_junc): b_accum["mean_junction_fraction"].append(br_junc[i])

                for m in metrics_list:
                    if b_accum[m]: base_scalars[m] = np.nanmean(b_accum[m])

        exp_time_data = []
        for idx, t in enumerate(tp_to_process):
            if is_literal_hours:
                try: real_time_hours = float(t.split('_')[0])
                except ValueError: real_time_hours = idx * (interval_mins / 60.0)
            else:
                real_time_hours = idx * (interval_mins / 60.0)

            tp_data = timepoints[t]
            raw_vals = tp_data["all_values"]
            r_area = raw_vals.get("mean_area", [])
            r_sol = raw_vals.get("mean_solidity", [])
            r_ecc = raw_vals.get("mean_eccentricity", [])
            r_ori = raw_vals.get("mean_orientation", [])
            r_junc = raw_vals.get("mean_junction_fraction", [])

            filt_area, filt_sol, filt_ecc, filt_ori, filt_junc = [], [], [], [], []
            area_multiplier = (pixel_size_um ** 2) if pixel_size_um is not None else 1.0

            if len(r_ecc) > 0:
                for i in range(len(r_ecc)):
                    ecc_val = r_ecc[i]
                    area_val = r_area[i] * area_multiplier
                    if min_ecc is not None and ecc_val < min_ecc: continue
                    if max_ecc is not None and ecc_val > max_ecc: continue
                    filter_area = r_area[i] if area_filter_in_pixels else area_val
                    if min_area is not None and filter_area < min_area: continue
                    if max_area is not None and filter_area > max_area: continue

                    filt_area.append(area_val)
                    filt_sol.append(r_sol[i])
                    filt_ecc.append(r_ecc[i])
                    filt_ori.append(r_ori[i])
                    if i < len(r_junc): filt_junc.append(r_junc[i])

            exp_time_data.append({
                "idx": idx, "real_time": real_time_hours,
                "filt_area": filt_area, "filt_sol": filt_sol,
                "filt_ecc": filt_ecc, "filt_ori": filt_ori, "filt_junc": filt_junc
            })

        for tp in exp_time_data:
            idx = tp["idx"]
            real_time_hours = tp["real_time"]
            raw_m_area = np.mean(tp["filt_area"]) if tp["filt_area"] else np.nan
            raw_m_sol = np.mean(tp["filt_sol"]) if tp["filt_sol"] else np.nan
            raw_m_ecc = np.mean(tp["filt_ecc"]) if tp["filt_ecc"] else np.nan
            raw_m_ori = np.mean(tp["filt_ori"]) if tp["filt_ori"] else np.nan
            raw_m_junc = np.mean(tp["filt_junc"]) if tp["filt_junc"] else np.nan

            normalized_means = {}
            for m, raw_val in zip(metrics_list, [raw_m_area, raw_m_sol, raw_m_ecc, raw_m_ori, raw_m_junc]):
                b_val = base_scalars[m]
                if pd.isna(raw_val): normalized_means[m] = np.nan
                elif norm_mode == 'percent' and b_val is not None and b_val != 0:
                    normalized_means[m] = ((raw_val - b_val) / b_val) * 100.0
                elif norm_mode == 'absolute' and b_val is not None:
                    normalized_means[m] = raw_val - b_val
                else:
                    normalized_means[m] = raw_val

            all_data.append({
                "experiment": exp_label, "real_time_hours": real_time_hours,
                "mean_area": normalized_means["mean_area"],
                "mean_solidity": normalized_means["mean_solidity"],
                "mean_eccentricity": normalized_means["mean_eccentricity"],
                "mean_orientation": normalized_means["mean_orientation"],
                "mean_junction_fraction": normalized_means["mean_junction_fraction"]
            })

            if ks_eval_points is None or idx >= (min_len - ks_eval_points):
                for metric in metrics_list:
                    val = normalized_means[metric]
                    if not np.isnan(val):
                        raw_distributions[exp_label][metric].append(val)

    df = pd.DataFrame(all_data)
    df = df.sort_values(["experiment", "real_time_hours"])
    experiment_names = list(raw_distributions.keys())

    max_time_in_plot = df["real_time_hours"].max() if not df.empty else 0
    use_minutes = (max_time_in_plot <= 1.05 and max_time_in_plot > 0)
    time_multiplier = 60.0 if use_minutes else 1.0
    x_axis_label = "Time (minutes)" if use_minutes else "Time (hours)"

    filter_suffix = ""
    if min_ecc is not None: filter_suffix += f"_minEcc{min_ecc}"
    if max_ecc is not None: filter_suffix += f"_maxEcc{max_ecc}"
    if min_area is not None: filter_suffix += f"_minArea{min_area}"
    if max_area is not None: filter_suffix += f"_maxArea{max_area}"
    if norm_mode == 'percent': filter_suffix += "_pct"
    if norm_mode == 'absolute': filter_suffix += "_abs"

    for metric in metrics_list:
        plt.figure(figsize=(12, 8))
        ax = plt.gca()
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(False)

        for exp in experiment_names:
            df_exp = df[df["experiment"] == exp].sort_values("real_time_hours")
            x_vals = df_exp["real_time_hours"].values * time_multiplier
            y_vals = df_exp[metric].values
            mask = ~np.isnan(y_vals)
            x_clean, y_clean = x_vals[mask], y_vals[mask]

            if len(x_clean) > 1:
                try:
                    y_smooth = gaussian_filter1d(y_clean, sigma=smoothing_sigma)
                    p = plt.plot(x_clean, y_smooth, label=exp, linewidth=2, zorder=2)
                    color = p[0].get_color()
                    plt.plot(x_clean, y_clean, "o", color=color, markersize=5, markeredgecolor='black', markeredgewidth=0.8, zorder=3)
                except:
                    plt.plot(x_vals, y_vals, marker="o", label=exp, markeredgecolor='black', markeredgewidth=0.8)
            else:
                plt.plot(x_vals, y_vals, marker="o", label=exp, markeredgecolor='black', markeredgewidth=0.8)

        unique_x = np.sort(df["real_time_hours"].unique()) * time_multiplier
        if len(unique_x) <= 12: plt.xticks(unique_x)
        else: ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=12))

        ax.tick_params(axis='both', labelsize=12)

        base_metric_name = metric.replace("mean_", "").replace("_", " ").title()
        if norm_mode == 'percent': ylabel_text = f"Change in {base_metric_name} (%)"
        elif norm_mode == 'absolute': ylabel_text = f"Δ {base_metric_name} (Absolute)"
        else:
            if metric == "mean_area": ylabel_text = "Cell Area (μm²)" if pixel_size_um is not None else "Cell Area (pixels)"
            elif metric == "mean_junction_fraction": ylabel_text = "Junction Fraction (0 to 1)"
            else: ylabel_text = base_metric_name

        plt.ylabel(ylabel_text, fontsize=14, fontweight='bold')
        plt.xlabel(x_axis_label, fontsize=14, fontweight='bold')
        plt.title(f"{base_metric_name} Distribution Evolution", fontsize=18, fontweight='bold')

        if group_mapping is not None:
            distributions_to_test = {}
            for exp in experiment_names:
                grp = group_mapping.get(exp, exp)
                if grp not in distributions_to_test:
                    distributions_to_test[grp] = {m: [] for m in metrics_list}
                distributions_to_test[grp][metric].extend(raw_distributions[exp][metric])
            test_names_grouped = list(distributions_to_test.keys())
        else:
            test_names_grouped = experiment_names

        # CÁLCULO ESTADÍSTICO (SIN IMPRIMIR EN PANTALLA)
        # 1. Individual
        if len(experiment_names) >= 2:
            for exp1, exp2 in combinations(experiment_names, 2):
                vals1 = raw_distributions[exp1][metric]
                vals2 = raw_distributions[exp2][metric]
                if len(vals1) > 0 and len(vals2) > 0:
                    stat, pval = mannwhitneyu(vals1, vals2, alternative='two-sided')
                    n1, n2 = len(vals1), len(vals2)
                    cliff_d = abs((2 * stat) / (n1 * n2) - 1)

                    global_stats_list.append({
                        "Experiment": save_name,
                        "Metric": base_metric_name,
                        "Type": "Individual",
                        "Group A": exp1,
                        "Group B": exp2,
                        "Statistic (U/V)": round(stat, 3),
                        "p-value": pval,
                        "Cliff's Delta": round(cliff_d, 2)
                    })

        # 2. Grouped
        if group_mapping is not None and len(test_names_grouped) >= 2:
            for grp1, grp2 in combinations(test_names_grouped, 2):
                vals1 = distributions_to_test[grp1][metric]
                vals2 = distributions_to_test[grp2][metric]
                if len(vals1) > 0 and len(vals2) > 0:
                    stat, pval = mannwhitneyu(vals1, vals2, alternative='two-sided')
                    n1, n2 = len(vals1), len(vals2)
                    cliff_d = abs((2 * stat) / (n1 * n2) - 1)

                    global_stats_list.append({
                        "Experiment": save_name,
                        "Metric": base_metric_name,
                        "Type": "Grouped",
                        "Group A": grp1,
                        "Group B": grp2,
                        "Statistic (U/V)": round(stat, 3),
                        "p-value": pval,
                        "Cliff's Delta": round(cliff_d, 2)
                    })

        if norm_mode in ['percent', 'absolute']:
            plt.axhline(0, color='gray', linestyle='--', alpha=0.7)

        # LEYENDA Y GUARDADO (AHORA SIN EL CUADRO DE TEXTO AL LADO)
        plt.legend(title="Condition", loc='upper center', bbox_to_anchor=(0.5, -0.15),
                   fancybox=False, shadow=False, ncol=4, frameon=False, fontsize=12, title_fontsize=13)

        if save_dir is not None:
            metric_folder = os.path.join(save_dir, metric)
            os.makedirs(metric_folder, exist_ok=True)
            filename = f"{save_name}_{metric}{filter_suffix}.jpg"
            save_path = os.path.join(metric_folder, filename)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved CLEAN plot: {save_path}")

        plt.close()

def plot_polar_orientation(
    stats_dir: str | Path, json_files: list[str] | None = None,
    save_dir: str | Path | None = None, save_name: str = "angles",
    min_ecc: float | None = None, max_ecc: float | None = None,
    label_mapping: dict[str, str] | None = None, ks_eval_points: int | None = None,
    aggregate_by_frame: bool = False, group_mapping: dict[str, str] | None = None,
) -> None:
    """Plot axial orientation distributions and collect Kuiper comparisons."""

    if json_files is None:
        json_files = [f for f in os.listdir(stats_dir) if f.endswith(".json")]
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)

    loaded_experiments = []
    min_len = float('inf')

    for jf in json_files:
        path = os.path.join(stats_dir, jf)
        with open(path, "r") as f:
            data = json.load(f)
            folder_name = data["folder"]
            tp_sorted = natural_sort(list(data["timepoints"].keys()))
            display_label = label_mapping[jf] if label_mapping is not None and jf in label_mapping else folder_name
            if len(tp_sorted) < min_len: min_len = len(tp_sorted)
            loaded_experiments.append((data, tp_sorted, display_label))

    raw_angle_distributions = {}

    plt.figure(figsize=(10, 10))
    ax = plt.subplot(111, polar=True)
    ax.set_theta_zero_location('E')
    ax.set_theta_direction(1)
    ax.spines['polar'].set_linewidth(1.5)
    ax.grid(color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
    ax.tick_params(labelsize=12)

    palette = sns.color_palette("bright", len(json_files))

    for idx, (data, tp_sorted, display_label) in enumerate(loaded_experiments):
        all_angles_for_plot = []
        frame_means_for_test = []
        timepoints = data["timepoints"]

        if ks_eval_points is not None:
            start_idx = max(0, min_len - ks_eval_points)
            tp_to_process = tp_sorted[start_idx:min_len]
        else:
            tp_to_process = tp_sorted[:min_len]

        try:
            for t in tp_to_process:
                angles = timepoints[t]["all_values"]["mean_orientation"]
                eccentricities = timepoints[t]["all_values"]["mean_eccentricity"]
                frame_valid_angles = []
                for ang, ecc in zip(angles, eccentricities):
                    if min_ecc is not None and ecc < min_ecc: continue
                    if max_ecc is not None and ecc > max_ecc: continue
                    frame_valid_angles.append(ang)
                    all_angles_for_plot.append(ang)

                if len(frame_valid_angles) > 0:
                    c_mean = circmean(frame_valid_angles, high=180, low=0)
                    frame_means_for_test.append(c_mean)

            if not all_angles_for_plot:
                raw_angle_distributions[display_label] = []
                continue

            angles_deg_plot = np.array(all_angles_for_plot)
            if aggregate_by_frame: raw_angle_distributions[display_label] = np.deg2rad(np.array(frame_means_for_test))
            else: raw_angle_distributions[display_label] = np.deg2rad(angles_deg_plot)

            angles_rad_plot = np.deg2rad(angles_deg_plot)
            angles_rad_symmetric = np.concatenate([angles_rad_plot, angles_rad_plot + np.pi])
            angles_rad_symmetric = angles_rad_symmetric % (2 * np.pi)

            bins_number = 36
            counts, bin_edges = np.histogram(angles_rad_symmetric, bins=bins_number, range=(0, 2*np.pi), density=True)
            theta = (bin_edges[:-1] + bin_edges[1:]) / 2
            counts = np.append(counts, counts[0])
            theta = np.append(theta, theta[0])

            ax.plot(theta, counts, color=palette[idx], linewidth=2.5, label=display_label)
            ax.fill(theta, counts, color=palette[idx], alpha=0.1)

        except Exception as e:
            print(f"Error processing: {e}")

    plt.title(f"Orientation Distribution", y=1.08, fontsize=18, fontweight='bold')

    experiment_names = list(raw_angle_distributions.keys())

    # 1. Individual
    if len(experiment_names) >= 2:
        for exp1, exp2 in combinations(experiment_names, 2):
            vals1 = raw_angle_distributions[exp1]
            vals2 = raw_angle_distributions[exp2]
            if len(vals1) > 0 and len(vals2) > 0:
                stat, pval = kuiper_two(vals1, vals2)
                global_stats_list.append({
                    "Experiment": save_name,
                    "Metric": "Orientation",
                    "Type": "Individual",
                    "Group A": exp1,
                    "Group B": exp2,
                    "Statistic (U/V)": round(stat, 3),
                    "p-value": pval,
                    "Cliff's Delta": "N/A (Kuiper)"
                })

    # 2. Grouped
    if group_mapping is not None:
        distributions_to_test = {}
        for exp in experiment_names:
            grp = group_mapping.get(exp, exp)
            if grp not in distributions_to_test:
                distributions_to_test[grp] = []
            distributions_to_test[grp].extend(raw_angle_distributions[exp])

        test_names_grouped = list(distributions_to_test.keys())
        if len(test_names_grouped) >= 2:
            for grp1, grp2 in combinations(test_names_grouped, 2):
                vals1 = distributions_to_test[grp1]
                vals2 = distributions_to_test[grp2]
                if len(vals1) > 0 and len(vals2) > 0:
                    stat, pval = kuiper_two(vals1, vals2)
                    global_stats_list.append({
                        "Experiment": save_name,
                        "Metric": "Orientation",
                        "Type": "Grouped",
                        "Group A": grp1,
                        "Group B": grp2,
                        "Statistic (U/V)": round(stat, 3),
                        "p-value": pval,
                        "Cliff's Delta": "N/A (Kuiper)"
                    })

    # DIBUJO LIMPIO SIN TEXTO
    plt.legend(title="Condition", loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=4, frameon=False, fontsize=12, title_fontsize=13)

    lines, labels = plt.thetagrids(range(0, 360, 45), labels=["0°", "45°", "90°", "135°", "180°", "225°", "270°", "315°"])

    if save_dir is not None:
        metric = "polar_lines"
        metric_folder = os.path.join(save_dir, metric)
        os.makedirs(metric_folder, exist_ok=True)
        suffix = ""
        if min_ecc is not None: suffix += f"_min{min_ecc}"
        if max_ecc is not None: suffix += f"_max{max_ecc}"
        filename = f"{save_name}_polar_lines{suffix}.jpg"
        save_path = os.path.join(metric_folder, filename)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved CLEAN polar plot: {save_path}")

    plt.close()


def run_analysis(
    stats_dir: Path, save_dir: Path, pixel_size_um: float | None = None,
    *, sample_only: bool = False,
) -> None:
    """Run the v1 presets for available series and export eligible comparisons."""
    global_stats_list.clear()
    apply_plot_style()
    handled = set(UNSELECTED_CONDITIONS)
    common = dict(
        save_dir=save_dir, ks_eval_points=TEST_FRAMES, aggregate_by_frame=AGGREGATE_BY_FRAME,
    )
    filters = ({}, {"min_ecc": ECCENTRICITY_CUTOFF}, {"max_ecc": ECCENTRICITY_CUTOFF})

    def run_set(
        labels: dict[str, str], temporal_name: str, polar_name: str | None = None,
        *, temporal_filters: bool = False, polar_filters: bool = False,
        baseline_frames: int | None = None, max_area_px: float | None = None,
        groups: dict[str, str] | None = None,
    ) -> bool:
        handled.update(labels)
        available = []
        for filename in labels:
            path = stats_dir / filename
            if not path.is_file():
                LOGGER.info("Skipping missing condition %s", filename)
                continue
            with path.open() as stream:
                if not json.load(stream)["timepoints"]:
                    LOGGER.info("Skipping condition with no timepoints: %s", filename)
                    continue
            available.append(filename)
        if not available:
            return False
        if len(available) == 1:
            LOGGER.info("%s has one condition. Skipping pairwise tests.", temporal_name)
        kwargs = dict(
            json_files=available, label_mapping=labels, group_mapping=groups, **common,
        )
        baseline = {}
        if baseline_frames is not None:
            baseline = dict(
                baseline_json_files=available, baseline_calc_pts=baseline_frames,
                baseline_from_start=True, norm_mode="percent",
            )
        for selection in filters if temporal_filters else filters[:1]:
            plot_temporal_metrics_with_ks(
                stats_dir, save_name=temporal_name, pixel_size_um=pixel_size_um,
                max_area=max_area_px, area_filter_in_pixels=True, **kwargs, **baseline, **selection,
            )
        for selection in filters if polar_filters else filters[:1]:
            plot_polar_orientation(
                stats_dir, save_name=polar_name or temporal_name, **kwargs, **selection,
            )
        return True

    if sample_only:
        for filename in (SAMPLE_STATS, GROWTH_96H):
            if run_set({filename: "Growth (96h)"}, "sample_growth"):
                return
        raise FileNotFoundError(f"No demo timepoint statistics in {stats_dir}. Run --demo first.")

    run_set({EDTA_GROWTH: "Growth"}, "edta", "edta_growth", temporal_filters=True, polar_filters=True)
    run_set(EDTA_CONDITIONS, "edta_vs_growth", "edta", baseline_frames=BASELINE_FRAMES, polar_filters=True)
    run_set(GROWTH_CONDITIONS, "crecimiento")
    run_set(BEFORE_CONDITIONS, "before")
    run_set(TRIGGER_CONDITIONS, "trigger", baseline_frames=TRIGGER_BASELINE_FRAMES, groups=GROUPS)
    run_set(
        AFTER_CONDITIONS, "after_vs_trigger", "after",
        baseline_frames=BASELINE_FRAMES, max_area_px=AFTER_MAX_AREA_PX,
        groups=GROUPS, polar_filters=True,
    )
    run_set({GROWTH_96H: "Growth (96h)"}, "cru000_96h")
    if (stats_dir / SAMPLE_STATS).is_file():
        run_set({SAMPLE_STATS: "Growth (96h)"}, "sample_growth")

    for path in sorted(stats_dir.glob("*.json")):
        if path.name in handled or path.name.endswith("_opt_params.json"):
            continue
        with path.open() as stream:
            data = json.load(stream)
        if isinstance(data, dict) and {"folder", "timepoints"} <= data.keys():
            run_set({path.name: data["folder"]}, path.stem)

    if global_stats_list:
        save_statistics_to_excel(save_dir.parent / "statistical_results_table.xlsx")
    else:
        LOGGER.info("No eligible pairwise comparisons. Skipping Excel export.")
