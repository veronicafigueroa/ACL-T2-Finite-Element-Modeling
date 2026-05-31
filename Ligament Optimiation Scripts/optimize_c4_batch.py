# FILE: optimize_c4_batch.py
# AUTHOR: Veronica Figueroa
# DESCRIPTION: This script calibrates to experimental ligment stiffness over a 
# batch of training ligaments and outputs an optimized "c4_base" that serves as the stiffness 
# mapping parameter for the linear T2* to c4 mapping.

# INPUT FILES:
    # ACL mesh reoriented (xml)
    # femur insertion nodes (txt)
    # tibia insertion nodes (txt)
# OUTPUT FILES:
    # ACL mesh with nodesets (xml)

# Imports
import os
import re
import csv
import time
import subprocess
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xml.etree.ElementTree as ET
from pathlib import Path
from dataclasses import dataclass, asdict


# USER-DEFINED SETTINGS

# Thesis-specific baseline from Cleveland Clinic
BASELINE_C4 = 116.22

# can start with tighter bounds then expand to follow general direction
# NOTE: These bounds worked for my data, but I'd recommend analyzing
# data trends to see if they need to be expanded.
C4_LOWER = 6.22
C4_UPPER = 226.22

# From T2* -> c4 mapping defined earlier: 
    # c4_min = c4_base * alpha
    # c4_max = c4_base * beta
# can change to generate tighter/looser clustering
ALPHA = 0.6
BETA = 1.4

# FEBio executable
FEBIO_EXE = "febio4"

# - File names expected inside each ligament folder
# - These will hold true if the python scripts inside "Ligament-Specific
# file generate scripts" were not edited (outside of user-defined input files)
# - If content of those scripts were changed, then change these default names
# accordingly
DEFAULT_DRIVER = "Driver.feb"

# use "element_t2star_weighted.csv" if you want WA instead of NN
DEFAULT_T2_FILE = "element_t2star_nearest.csv"

# use "T2star_weighted" if you want WA instead of NN
DEFAULT_T2_COLUMN = "T2star_nearest"

DEFAULT_OUTPUT_XML = "acl_c4_values.xml"
DEFAULT_RUN_LOG = "febio_run.log"
DEFAULT_RX_FILE = "reaction_x.txt"
DEFAULT_RY_FILE = "reaction_y.txt"
DEFAULT_RZ_FILE = "reaction_z.txt"

NODE_SET_NAME = "femur_insertion"
FORCE_SIGN = 1.0

# Linear region auto-detection
# This allows for the automated stiffness calculation from force-displacement plots
DROP_ZERO_POINT = True
MIN_POINTS_LINEAR = 4
MIN_DISP_SPAN_LINEAR = 0.25

# want full R2 weight to maximize linearity
R2_WEIGHT = 1.0

# small weight applied to span
SPAN_WEIGHT = 0.15

# Generated from FEBio manual and previous experiences 
# Ensures that if any of the simulations fail too early, it is caught
MIN_VALID_TIME = 0.05
EARLY_FAILURE_TIME = 0.20
MIN_TRUSTED_FIT_SPAN = 1.0
MIN_R2 = 0.95

# penalties for failing early
FAIL_PENALTY = 1e6
EARLY_FAILURE_PENALTY = 100.0
FIT_SPAN_PENALTY_SCALE = 100.0
R2_PENALTY_SCALE = 50.0

# The step sizes for the c4_base trialing updates
    # Corse grid search
    # Refinement stage 1
    # Refinement stage 2
# (can reach more in the README)
COARSE_STEP = 10.0
REFINE1_HALF_WIDTH = 6.0
REFINE1_STEP = 2.0
REFINE2_HALF_WIDTH = 1.5
REFINE2_STEP = 0.5

# Outputs
BATCH_PLOT_DIR = "batch_optimization_plots"
PER_CASE_PLOT_SUBDIR = "per_case_plots"
# turn to FALSE if you don't want them saved
SAVE_EVERY_EVAL_PLOT = True 

# Optimizing over all ligaments in the specified csv folder
TRAINING_CSV = "training_ligaments.csv"

# Creating new class for each ligament
@dataclass
class LigamentCase:
    ligament_id: str
    folder: Path
    true_stiffness: float
    driver_feb: str = DEFAULT_DRIVER
    input_t2_file: str = DEFAULT_T2_FILE
    input_t2_column: str = DEFAULT_T2_COLUMN
    output_xml: str = DEFAULT_OUTPUT_XML
    run_log: str = DEFAULT_RUN_LOG
    rx_file: str = DEFAULT_RX_FILE
    ry_file: str = DEFAULT_RY_FILE
    rz_file: str = DEFAULT_RZ_FILE

# Global state initialization
batch_history = []
_batch_cache = {}
_eval_counter = 0

# ensure directory exists/is made
def ensure_dir(path: str | Path) -> None:
    os.makedirs(path, exist_ok=True)


# ensures no directory conflicts/duplicates
def delete_if_exists(path: Path) -> None:
    if path.exists():
        try:
            path.unlink()
        except PermissionError:
            time.sleep(0.5)
            try:
                path.unlink()
            except PermissionError:
                print(f"Warning: could not delete {path}")


# ensures no case conflicts/duplicates
def cleanup_case_outputs(case: LigamentCase) -> None:
    folder = case.folder
    for name in [case.run_log, case.rx_file, case.ry_file, case.rz_file]:
        delete_if_exists(folder / name)


# Grid search creation (corse grid search)
def make_grid(start: float, end: float, step: float) -> list[float]:
    vals = np.arange(start, end + 0.5 * step, step, dtype=float)
    vals = [float(v) for v in vals if C4_LOWER <= v <= C4_UPPER]
    vals = sorted(set(round(v, 8) for v in vals))
    return vals


# Refined grid search creation (2 refinement stages)
def build_refined_grid(center: float, half_width: float, step: float) -> list[float]:
    start = max(C4_LOWER, center - half_width)
    end = min(C4_UPPER, center + half_width)
    return make_grid(start, end, step)


# loads cases
def load_cases(csv_path: str | Path) -> list[LigamentCase]:
    df = pd.read_csv(csv_path)

    required_cols = {"ligament_id", "folder", "true_stiffness"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {csv_path}: {sorted(missing)}")

    cases = []
    for _, row in df.iterrows():
        case = LigamentCase(
            ligament_id=str(row["ligament_id"]),
            folder=Path(str(row["folder"])).resolve(),
            true_stiffness=float(row["true_stiffness"]),
            driver_feb=str(row["driver_feb"]) if "driver_feb" in df.columns and pd.notna(row["driver_feb"]) else DEFAULT_DRIVER,
            input_t2_file=str(row["input_t2_file"]) if "input_t2_file" in df.columns and pd.notna(row["input_t2_file"]) else DEFAULT_T2_FILE,
            input_t2_column=str(row["input_t2_column"]) if "input_t2_column" in df.columns and pd.notna(row["input_t2_column"]) else DEFAULT_T2_COLUMN,
            output_xml=str(row["output_xml"]) if "output_xml" in df.columns and pd.notna(row["output_xml"]) else DEFAULT_OUTPUT_XML,
            run_log=str(row["run_log"]) if "run_log" in df.columns and pd.notna(row["run_log"]) else DEFAULT_RUN_LOG,
            rx_file=str(row["rx_file"]) if "rx_file" in df.columns and pd.notna(row["rx_file"]) else DEFAULT_RX_FILE,
            ry_file=str(row["ry_file"]) if "ry_file" in df.columns and pd.notna(row["ry_file"]) else DEFAULT_RY_FILE,
            rz_file=str(row["rz_file"]) if "rz_file" in df.columns and pd.notna(row["rz_file"]) else DEFAULT_RZ_FILE,
        )
        cases.append(case)

    return cases


# Creaing xml outputs, finding values associated with current
# iteration's c4_base
def generate_c4_xml(
    c4_base: float,
    input_t2_file: Path,
    input_t2_column: str,
    output_xml: Path,
    alpha: float,
    beta: float,
) -> tuple[float, float]:
    """
    Lower T2* -> higher c4
    Higher T2* -> lower c4
    """
    if not input_t2_file.exists():
        raise FileNotFoundError(f"Missing T2* file: {input_t2_file}")

    df = pd.read_csv(input_t2_file)

    if input_t2_column not in df.columns:
        raise KeyError(f"Missing column '{input_t2_column}' in {input_t2_file}")

    t2 = df[input_t2_column].astype(float)

    if t2.isna().any():
        raise ValueError(f"{input_t2_column} contains NaNs")

    t2_min = t2.min()
    t2_max = t2.max()

    if np.isclose(t2_min, t2_max):
        raise ValueError("T2* values are constant; cannot normalize")

    c4_min = alpha * c4_base
    c4_max = beta * c4_base

    normalized = (t2_max - t2) / (t2_max - t2_min)
    df["c4"] = c4_min + normalized * (c4_max - c4_min)

    with open(output_xml, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="utf-8"?>\n')
        f.write('<febio_spec version="4.0">\n')
        f.write('  <MeshData>\n')
        f.write('    <ElementData name="c4" elem_set="ACL">\n')
        for i, val in enumerate(df["c4"], start=1):
            f.write(f'      <elem lid="{i}">{val:.6f}</elem>\n')
        f.write('    </ElementData>\n')
        f.write('  </MeshData>\n')
        f.write('</febio_spec>\n')

    return c4_min, c4_max


# Run FEBio (implicitly from command line)
def run_febio(febio_exe: str, driver_feb: Path, run_log: Path, workdir: Path) -> int:
    if not driver_feb.exists():
        raise FileNotFoundError(f"Could not find {driver_feb}")

    with open(run_log, "w", encoding="utf-8") as log:
        result = subprocess.run(
            [febio_exe, "-i", driver_feb.name],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
            cwd=workdir,
        )
    return result.returncode


# Uses ligament-specific experimental tensile load failure displacement
def extract_prescribed_displacement_from_feb(
    feb_path: Path,
    node_set_name: str = NODE_SET_NAME
) -> tuple[float, float, float]:
    tree = ET.parse(feb_path)
    root = tree.getroot()

    ux = uy = uz = None
    boundary = root.find("Boundary")
    if boundary is None:
        raise ValueError("No <Boundary> section found in FEB file")

    for bc in boundary.findall("bc"):
        bc_type = bc.get("type", "").strip().lower()
        node_set = bc.get("node_set", "").strip()

        if bc_type != "prescribed displacement":
            continue
        if node_set != node_set_name:
            continue

        dof_elem = bc.find("dof")
        value_elem = bc.find("value")
        if dof_elem is None or value_elem is None:
            continue

        dof = dof_elem.text.strip().lower()
        value = float(value_elem.text.strip())

        if dof == "x":
            ux = value
        elif dof == "y":
            uy = value
        elif dof == "z":
            uz = value

    if ux is None or uy is None or uz is None:
        raise ValueError(
            f"Could not find x/y/z prescribed displacement for node_set='{node_set_name}'"
        )

    return ux, uy, uz


# finding last converged time
# Experiment displacement is measured at failure, and FEBio deals with failure oddly
# SO, the last moment before failure is considered the end of the tensile load, 
# aka, the moment before it delves into stiffness
def extract_last_converged_time_from_log(log_path: Path) -> float | None:
    if not log_path.exists():
        return None

    text = log_path.read_text(encoding="utf-8", errors="ignore")
    matches = re.findall(r"converged at time\s*:\s*([0-9Ee+\-.]+)", text)
    if not matches:
        return None
    return float(matches[-1])


# checks for negative jacobians
# (which could indicate ligament failure and/or mesh collapse)
def extract_first_negative_jacobian_time_from_log(log_path: Path) -> float | None:
    if not log_path.exists():
        return None

    text = log_path.read_text(encoding="utf-8", errors="ignore")
    match = re.search(
        r"negative jacobians detected\.\s*\(t\s*=\s*([0-9Ee+\-.]+)\)",
        text,
        re.IGNORECASE
    )
    if match:
        return float(match.group(1))
    return None


# Parses FEBio log data and returns relevant data:
    # times: one time saved per step
    # summed_vals: sum of nodal values at specified step
def parse_febio_node_data_log(filepath: Path) -> tuple[np.ndarray, np.ndarray]:
    # one time saved per step
    times = []

    # sum of nodal values at that step
    summed_vals = []

    current_time = None
    current_vals = []

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue

            if line.startswith("*Step"):
                if current_time is not None and len(current_vals) > 0:
                    times.append(current_time)
                    summed_vals.append(np.sum(current_vals))
                current_time = None
                current_vals = []
                continue

            if line.startswith("*Time"):
                match = re.search(r'=\s*([0-9Ee+\-.]+)', line)
                if match:
                    current_time = float(match.group(1))
                continue

            if line.startswith("*Data"):
                continue

            parts = line.split()
            if len(parts) >= 2:
                try:
                    int(parts[0])
                    val = float(parts[1])
                    current_vals.append(val)
                except ValueError:
                    pass

    if current_time is not None and len(current_vals) > 0:
        times.append(current_time)
        summed_vals.append(np.sum(current_vals))

    return np.array(times), np.array(summed_vals)


# Detects linear region of force-displacement plot that represents stiffness
def detect_best_linear_region(
    disp: np.ndarray,
    force: np.ndarray,
    min_points: int = MIN_POINTS_LINEAR,
    min_disp_span: float = MIN_DISP_SPAN_LINEAR,
    r2_weight: float = R2_WEIGHT,
    span_weight: float = SPAN_WEIGHT,
) -> dict:
    n = len(disp)
    if n < min_points:
        raise RuntimeError("Not enough points to detect a linear region")

    best = None

    for i in range(n):
        for j in range(i + min_points - 1, n):
            x = disp[i:j + 1]
            y = force[i:j + 1]

            span = x[-1] - x[0]
            if span < min_disp_span:
                continue

            coef = np.polyfit(x, y, 1)
            slope = float(coef[0])
            intercept = float(coef[1])
            y_pred = slope * x + intercept

            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

            if np.isnan(r2):
                continue
            if slope <= 0:
                continue

            fit_score = r2_weight * r2 + span_weight * span

            if best is None or fit_score > best["fit_score"]:
                best = {
                    "start_idx": i,
                    "end_idx": j,
                    "x": x,
                    "y": y,
                    "y_pred": y_pred,
                    "slope": slope,
                    "intercept": intercept,
                    "r2": r2,
                    "span": span,
                    "fit_score": fit_score,
                }

    if best is None:
        raise RuntimeError("Could not detect a valid linear region")

    return best


# Computes stiffness (eliminating portions in the failure zone)
def compute_stiffness_from_partial_run(
    feb_path: Path,
    run_log: Path,
    rx_file: Path,
    ry_file: Path,
    rz_file: Path,
    node_set_name: str = NODE_SET_NAME,
    force_sign: float = FORCE_SIGN,
) -> dict:
    ux, uy, uz = extract_prescribed_displacement_from_feb(feb_path, node_set_name)
    u = np.array([ux, uy, uz], dtype=float)
    u_mag = np.linalg.norm(u)
    e_hat = u / u_mag

    last_converged_time = extract_last_converged_time_from_log(run_log)
    if last_converged_time is None:
        raise RuntimeError("No converged time found in run log")

    first_neg_jac_time = extract_first_negative_jacobian_time_from_log(run_log)

    for f in [rx_file, ry_file, rz_file]:
        if not f.exists():
            raise FileNotFoundError(f"Missing reaction file: {f}")

    tx, Rx = parse_febio_node_data_log(rx_file)
    ty, Ry = parse_febio_node_data_log(ry_file)
    tz, Rz = parse_febio_node_data_log(rz_file)

    if not (np.allclose(tx, ty) and np.allclose(tx, tz)):
        raise RuntimeError("Reaction file time arrays do not match")

    t = tx

    usable_end_time = last_converged_time
    if first_neg_jac_time is not None:
        usable_end_time = min(usable_end_time, first_neg_jac_time - 1e-9)

    mask = t <= usable_end_time

    t_use = t[mask]
    Rx_use = Rx[mask]
    Ry_use = Ry[mask]
    Rz_use = Rz[mask]

    if len(t_use) < 2:
        raise RuntimeError("Not enough trusted pre-failure reaction points")

    F = np.column_stack([Rx_use, Ry_use, Rz_use])
    F_parallel = force_sign * (F @ e_hat)

    disp = t_use * u_mag

    if DROP_ZERO_POINT:
        nz_mask = disp > 0
        disp = disp[nz_mask]
        F_parallel = F_parallel[nz_mask]

    if len(disp) < 2:
        raise RuntimeError("Not enough nonzero displacement points")

    fit_result = detect_best_linear_region(
        disp,
        F_parallel,
        min_points=MIN_POINTS_LINEAR,
        min_disp_span=MIN_DISP_SPAN_LINEAR,
        r2_weight=R2_WEIGHT,
        span_weight=SPAN_WEIGHT,
    )

    return {
        "ux": ux,
        "uy": uy,
        "uz": uz,
        "u_mag": u_mag,
        "last_converged_time": last_converged_time,
        "first_neg_jac_time": first_neg_jac_time,
        "usable_end_time": float(usable_end_time),
        "usable_end_disp": float(usable_end_time * u_mag),
        "last_converged_disp_from_log": float(last_converged_time * u_mag),
        "last_reaction_time": float(t_use[-1]),
        "last_reaction_disp": float(disp[-1]),
        "disp": disp,
        "force": F_parallel,
        "fit_x": fit_result["x"],
        "fit_y": fit_result["y"],
        "fit_y_pred": fit_result["y_pred"],
        "fit_span": fit_result["span"],
        "stiffness": fit_result["slope"],
        "intercept": fit_result["intercept"],
        "r2": fit_result["r2"],
        "fit_score": fit_result["fit_score"],
    }


# Saves force-displacement plot for each run
def save_force_displacement_plot(
    result: dict,
    c4_base: float,
    eval_id: int,
    status: str,
    ligament_id: str,
    out_dir: Path,
) -> str:
    ensure_dir(out_dir)
    plot_path = out_dir / f"eval_{eval_id:03d}_{ligament_id}_c4_{c4_base:.3f}.png"

    disp = result["disp"]
    force = result["force"]
    fit_x = result["fit_x"]
    fit_y_pred = result["fit_y_pred"]
    stiffness = result["stiffness"]

    plt.figure(figsize=(7, 5))
    plt.plot(disp, force, "o-", label="Trusted pre-failure data")
    plt.plot(fit_x, fit_y_pred, "--", label=f"Auto linear fit (k = {stiffness:.2f} N/mm)")
    plt.axvline(disp[-1], linestyle=":", label="Trusted endpoint")
    plt.xlabel("Displacement along loading axis (mm)")
    plt.ylabel("Reaction force magnitude along loading axis (N)")
    plt.title(f"Eval {eval_id}: {ligament_id}, c4_base = {c4_base:.3f}, status = {status}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path, dpi=200)
    plt.close()

    return str(plot_path)


# single-case evaluation
def evaluate_ligament(c4_base: float, case: LigamentCase, eval_id: int) -> dict:
    folder = case.folder

    driver_feb = folder / case.driver_feb
    input_t2_file = folder / case.input_t2_file
    output_xml = folder / case.output_xml
    run_log = folder / case.run_log
    rx_file = folder / case.rx_file
    ry_file = folder / case.ry_file
    rz_file = folder / case.rz_file

    cleanup_case_outputs(case)

    try:
        c4_min, c4_max = generate_c4_xml(
            c4_base=c4_base,
            input_t2_file=input_t2_file,
            input_t2_column=case.input_t2_column,
            output_xml=output_xml,
            alpha=ALPHA,
            beta=BETA,
        )
    except Exception as exc:
        return {
            "ligament_id": case.ligament_id,
            "folder": str(case.folder),
            "true_stiffness": case.true_stiffness,
            "c4_base": c4_base,
            "c4_min": None,
            "c4_max": None,
            "model_stiffness": None,
            "intercept": None,
            "r2": None,
            "fit_span": None,
            "usable_end_time": None,
            "usable_end_disp": None,
            "last_time": None,
            "last_reaction_time": None,
            "last_reaction_disp": None,
            "first_neg_jac_time": None,
            "percent_error": None,
            "early_failure_penalty": None,
            "r2_penalty": None,
            "fit_span_penalty": None,
            "total_penalty": None,
            "score": FAIL_PENALTY,
            "status": f"xml_failed: {exc}",
            "plot_path": None,
            "returncode": None,
        }

    try:
        returncode = run_febio(
            febio_exe=FEBIO_EXE,
            driver_feb=driver_feb,
            run_log=run_log,
            workdir=folder,
        )
    except Exception as exc:
        return {
            "ligament_id": case.ligament_id,
            "folder": str(case.folder),
            "true_stiffness": case.true_stiffness,
            "c4_base": c4_base,
            "c4_min": c4_min,
            "c4_max": c4_max,
            "model_stiffness": None,
            "intercept": None,
            "r2": None,
            "fit_span": None,
            "usable_end_time": None,
            "usable_end_disp": None,
            "last_time": None,
            "last_reaction_time": None,
            "last_reaction_disp": None,
            "first_neg_jac_time": None,
            "percent_error": None,
            "early_failure_penalty": None,
            "r2_penalty": None,
            "fit_span_penalty": None,
            "total_penalty": None,
            "score": FAIL_PENALTY,
            "status": f"run_failed: {exc}",
            "plot_path": None,
            "returncode": None,
        }

    last_time = extract_last_converged_time_from_log(run_log)
    if last_time is None:
        return {
            "ligament_id": case.ligament_id,
            "folder": str(case.folder),
            "true_stiffness": case.true_stiffness,
            "c4_base": c4_base,
            "c4_min": c4_min,
            "c4_max": c4_max,
            "model_stiffness": None,
            "intercept": None,
            "r2": None,
            "fit_span": None,
            "usable_end_time": None,
            "usable_end_disp": None,
            "last_time": None,
            "last_reaction_time": None,
            "last_reaction_disp": None,
            "first_neg_jac_time": None,
            "percent_error": None,
            "early_failure_penalty": None,
            "r2_penalty": None,
            "fit_span_penalty": None,
            "total_penalty": None,
            "score": FAIL_PENALTY,
            "status": f"no_converged_step_returncode_{returncode}",
            "plot_path": None,
            "returncode": returncode,
        }

    try:
        stiffness_result = compute_stiffness_from_partial_run(
            feb_path=driver_feb,
            run_log=run_log,
            rx_file=rx_file,
            ry_file=ry_file,
            rz_file=rz_file,
            node_set_name=NODE_SET_NAME,
            force_sign=FORCE_SIGN,
        )
    except Exception as exc:
        return {
            "ligament_id": case.ligament_id,
            "folder": str(case.folder),
            "true_stiffness": case.true_stiffness,
            "c4_base": c4_base,
            "c4_min": c4_min,
            "c4_max": c4_max,
            "model_stiffness": None,
            "intercept": None,
            "r2": None,
            "fit_span": None,
            "usable_end_time": last_time,
            "usable_end_disp": None,
            "last_time": last_time,
            "last_reaction_time": None,
            "last_reaction_disp": None,
            "first_neg_jac_time": None,
            "percent_error": None,
            "early_failure_penalty": None,
            "r2_penalty": None,
            "fit_span_penalty": None,
            "total_penalty": None,
            "score": FAIL_PENALTY,
            "status": f"postprocess_failed_returncode_{returncode}: {exc}",
            "plot_path": None,
            "returncode": returncode,
        }

    k_model = float(stiffness_result["stiffness"])
    intercept = float(stiffness_result["intercept"])
    r2 = float(stiffness_result["r2"])
    fit_span = float(stiffness_result["fit_span"])
    usable_end_time = float(stiffness_result["usable_end_time"])
    usable_end_disp = float(stiffness_result["usable_end_disp"])
    last_reaction_time = float(stiffness_result["last_reaction_time"])
    last_reaction_disp = float(stiffness_result["last_reaction_disp"])
    first_neg_jac_time = stiffness_result["first_neg_jac_time"]

    if usable_end_time < MIN_VALID_TIME:
        return {
            "ligament_id": case.ligament_id,
            "folder": str(case.folder),
            "true_stiffness": case.true_stiffness,
            "c4_base": c4_base,
            "c4_min": c4_min,
            "c4_max": c4_max,
            "model_stiffness": k_model,
            "intercept": intercept,
            "r2": r2,
            "fit_span": fit_span,
            "usable_end_time": usable_end_time,
            "usable_end_disp": usable_end_disp,
            "last_time": last_time,
            "last_reaction_time": last_reaction_time,
            "last_reaction_disp": last_reaction_disp,
            "first_neg_jac_time": first_neg_jac_time,
            "percent_error": None,
            "early_failure_penalty": None,
            "r2_penalty": None,
            "fit_span_penalty": None,
            "total_penalty": None,
            "score": FAIL_PENALTY,
            "status": f"failed_too_early_returncode_{returncode}",
            "plot_path": None,
            "returncode": returncode,
        }

    percent_error = abs(k_model - case.true_stiffness) / case.true_stiffness * 100.0

    if usable_end_time < EARLY_FAILURE_TIME:
        status = "unstable_early"
        early_failure_penalty = EARLY_FAILURE_PENALTY
    elif first_neg_jac_time is not None:
        status = "prefailure_truncated_at_negjac"
        early_failure_penalty = 0.0
    else:
        status = "ok_no_negjac_seen"
        early_failure_penalty = 0.0

    r2_penalty = 0.0
    if r2 < MIN_R2:
        r2_penalty = R2_PENALTY_SCALE * (MIN_R2 - r2)

    fit_span_penalty = 0.0
    if fit_span < MIN_TRUSTED_FIT_SPAN:
        fit_span_penalty = FIT_SPAN_PENALTY_SCALE * (MIN_TRUSTED_FIT_SPAN - fit_span)

    total_penalty = early_failure_penalty + r2_penalty + fit_span_penalty
    score = percent_error + total_penalty

    plot_path = None
    if SAVE_EVERY_EVAL_PLOT:
        plot_dir = Path(BATCH_PLOT_DIR) / PER_CASE_PLOT_SUBDIR / case.ligament_id
        plot_path = save_force_displacement_plot(
            result=stiffness_result,
            c4_base=c4_base,
            eval_id=eval_id,
            status=status,
            ligament_id=case.ligament_id,
            out_dir=plot_dir,
        )

    return {
        "ligament_id": case.ligament_id,
        "folder": str(case.folder),
        "true_stiffness": case.true_stiffness,
        "c4_base": c4_base,
        "c4_min": c4_min,
        "c4_max": c4_max,
        "model_stiffness": k_model,
        "intercept": intercept,
        "r2": r2,
        "fit_span": fit_span,
        "usable_end_time": usable_end_time,
        "usable_end_disp": usable_end_disp,
        "last_time": last_time,
        "last_reaction_time": last_reaction_time,
        "last_reaction_disp": last_reaction_disp,
        "first_neg_jac_time": first_neg_jac_time,
        "percent_error": percent_error,
        "early_failure_penalty": early_failure_penalty,
        "r2_penalty": r2_penalty,
        "fit_span_penalty": fit_span_penalty,
        "total_penalty": total_penalty,
        "score": score,
        "status": status,
        "plot_path": plot_path,
        "returncode": returncode,
    }


# batch evaluation
def evaluate_batch_c4(c4_base: float, cases: list[LigamentCase]) -> float:
    global _eval_counter

    c4_key = round(float(c4_base), 8)
    if c4_key in _batch_cache:
        cached_score = _batch_cache[c4_key]["batch_score"]
        print(f"\nCached batch evaluation for c4_base = {c4_base:.6f} -> batch score {cached_score:.6f}")
        return cached_score

    _eval_counter += 1
    per_case_results = []

    print("\n==================================================")
    print(f"BATCH EVALUATION {_eval_counter}")
    print(f"Testing c4_base = {c4_base:.6f}")
    print("==================================================")

    for case in cases:
        print(f"\n--- {case.ligament_id} ---")
        res = evaluate_ligament(c4_base, case, _eval_counter)
        per_case_results.append(res)

        print(f"Status: {res['status']}")
        print(f"Model stiffness: {res['model_stiffness']}")
        print(f"True stiffness: {res['true_stiffness']}")
        print(f"Percent error: {res['percent_error']}")
        print(f"Score: {res['score']}")

    valid_scores = [r["score"] for r in per_case_results if r["score"] is not None]
    valid_percent_errors = [r["percent_error"] for r in per_case_results if r["percent_error"] is not None]

    batch_score = float(np.mean(valid_scores)) if valid_scores else FAIL_PENALTY
    mean_percent_error = float(np.mean(valid_percent_errors)) if valid_percent_errors else None
    median_percent_error = float(np.median(valid_percent_errors)) if valid_percent_errors else None
    n_valid = sum(r["score"] < FAIL_PENALTY for r in per_case_results)

    batch_record = {
        "eval_id": _eval_counter,
        "c4_base": c4_base,
        "batch_score": batch_score,
        "mean_percent_error": mean_percent_error,
        "median_percent_error": median_percent_error,
        "n_cases": len(cases),
        "n_valid": n_valid,
        "per_case_results": per_case_results,
    }

    batch_history.append(batch_record)
    _batch_cache[c4_key] = batch_record

    print("\nBATCH SUMMARY")
    print(f"Mean percent error: {mean_percent_error}")
    print(f"Median percent error: {median_percent_error}")
    print(f"Valid cases: {n_valid}/{len(cases)}")
    print(f"Batch score: {batch_score}")

    return batch_score


# returns the best batch result
def get_best_batch_result() -> dict:
    if not batch_history:
        raise RuntimeError("No batch optimization history was recorded")
    return min(batch_history, key=lambda r: r["batch_score"])


# runs Grid Search
def run_search_stage(stage_name: str, c4_values: list[float], cases: list[LigamentCase]) -> None:
    print("\n======================================")
    print(stage_name)
    print("======================================")
    print("Testing values:", ", ".join(f"{v:.3f}" for v in c4_values))

    for c4 in c4_values:
        evaluate_batch_c4(c4, cases)


# writes full batch optimization history to csv
def write_batch_history_csv(filename: str = "batch_optimization_history.csv") -> None:
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "eval_id",
            "c4_base",
            "batch_score",
            "mean_percent_error",
            "median_percent_error",
            "n_cases",
            "n_valid",
        ])
        for r in batch_history:
            writer.writerow([
                r["eval_id"],
                r["c4_base"],
                r["batch_score"],
                r["mean_percent_error"],
                r["median_percent_error"],
                r["n_cases"],
                r["n_valid"],
            ])


def write_batch_detail_csv(filename: str = "batch_optimization_details.csv") -> None:
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "eval_id",
            "c4_base",
            "ligament_id",
            "folder",
            "true_stiffness",
            "model_stiffness",
            "percent_error",
            "score",
            "status",
            "returncode",
            "r2",
            "fit_span",
            "usable_end_time",
            "usable_end_disp",
            "first_neg_jac_time",
            "plot_path",
        ])

        for batch_rec in batch_history:
            eval_id = batch_rec["eval_id"]
            c4_base = batch_rec["c4_base"]
            for r in batch_rec["per_case_results"]:
                writer.writerow([
                    eval_id,
                    c4_base,
                    r["ligament_id"],
                    r["folder"],
                    r["true_stiffness"],
                    r["model_stiffness"],
                    r["percent_error"],
                    r["score"],
                    r["status"],
                    r["returncode"],
                    r["r2"],
                    r["fit_span"],
                    r["usable_end_time"],
                    r["usable_end_disp"],
                    r["first_neg_jac_time"],
                    r["plot_path"],
                ])


# writes best case results to txt file
def write_best_batch_result(best_result: dict, filename: str = "best_batch_result.txt") -> None:
    with open(filename, "w", encoding="utf-8") as f:
        f.write(f"Best c4_base: {best_result['c4_base']}\n")
        f.write(f"Batch score: {best_result['batch_score']}\n")
        f.write(f"Mean percent error: {best_result['mean_percent_error']}\n")
        f.write(f"Median percent error: {best_result['median_percent_error']}\n")
        f.write(f"Valid cases: {best_result['n_valid']} / {best_result['n_cases']}\n")
        f.write("\nPer-case results:\n")
        for r in best_result["per_case_results"]:
            f.write(
                f"{r['ligament_id']}: "
                f"status={r['status']}, "
                f"model_stiffness={r['model_stiffness']}, "
                f"true_stiffness={r['true_stiffness']}, "
                f"percent_error={r['percent_error']}, "
                f"score={r['score']}\n"
            )


# saves plots
def save_batch_summary_plot(filename: str = "batch_score_vs_c4.png") -> None:
    if not batch_history:
        return

    xs = [r["c4_base"] for r in batch_history]
    ys = [r["batch_score"] for r in batch_history]

    plt.figure(figsize=(7, 5))
    plt.plot(xs, ys, "o-")
    plt.xlabel("c4_base")
    plt.ylabel("Batch score")
    plt.title("Batch optimization score vs c4_base")
    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.close()


# MAIN
def main() -> None:
    ensure_dir(BATCH_PLOT_DIR)

    cases = load_cases(TRAINING_CSV)
    print(f"Loaded {len(cases)} training ligaments")
    for case in cases:
        print(f"  {case.ligament_id}: folder={case.folder}, true_stiffness={case.true_stiffness}")

    print("\n======================================")
    print("BASELINE BATCH EVALUATION")
    print("======================================")

    # start with initial user-defined (above) baseline_c4
    baseline_score = evaluate_batch_c4(BASELINE_C4, cases)

    coarse_grid = make_grid(C4_LOWER, C4_UPPER, COARSE_STEP)
    run_search_stage("COARSE GRID SEARCH", coarse_grid, cases)

    best_after_coarse = get_best_batch_result()
    coarse_center = float(best_after_coarse["c4_base"])

    refine1_grid = build_refined_grid(coarse_center, REFINE1_HALF_WIDTH, REFINE1_STEP)
    run_search_stage(f"REFINEMENT 1 AROUND {coarse_center:.3f}", refine1_grid, cases)

    best_after_refine1 = get_best_batch_result()
    refine1_center = float(best_after_refine1["c4_base"])

    refine2_grid = build_refined_grid(refine1_center, REFINE2_HALF_WIDTH, REFINE2_STEP)
    run_search_stage(f"REFINEMENT 2 AROUND {refine1_center:.3f}", refine2_grid, cases)

    best_result = get_best_batch_result()

    # write output results
    write_batch_history_csv("batch_optimization_history.csv")
    write_batch_detail_csv("batch_optimization_details.csv")
    write_best_batch_result(best_result, "best_batch_result.txt")
    save_batch_summary_plot("batch_score_vs_c4.png")

    # Terminal-printed conclusion
    print("\n======================================")
    print("BATCH OPTIMIZATION COMPLETE")
    print("======================================")
    print(f"Baseline c4_base: {BASELINE_C4}")
    print(f"Baseline batch score: {baseline_score}")
    print(f"Best c4_base: {best_result['c4_base']}")
    print(f"Best batch score: {best_result['batch_score']}")
    print(f"Best mean percent error: {best_result['mean_percent_error']}")
    print(f"Best median percent error: {best_result['median_percent_error']}")
    print(f"Valid cases: {best_result['n_valid']} / {best_result['n_cases']}")

    print("\nPer-case results at best c4_base:")
    for r in best_result["per_case_results"]:
        print(
            f"{r['ligament_id']}: "
            f"status={r['status']}, "
            f"model={r['model_stiffness']}, "
            f"true={r['true_stiffness']}, "
            f"pct_err={r['percent_error']}, "
            f"score={r['score']}"
        )

    print("\nRegenerating final XML for each training ligament using best c4_base...")
    for case in cases:
        try:
            generate_c4_xml(
                c4_base=best_result["c4_base"],
                input_t2_file=case.folder / case.input_t2_file,
                input_t2_column=case.input_t2_column,
                output_xml=case.folder / case.output_xml,
                alpha=ALPHA,
                beta=BETA,
            )
            print(f"  Wrote final XML for {case.ligament_id}")
        except Exception as exc:
            print(f"  Failed to write final XML for {case.ligament_id}: {exc}")

    print("Done.")


if __name__ == "__main__":
    main()