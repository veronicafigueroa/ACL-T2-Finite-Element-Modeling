# FILE: evaluate_best_c4.py
# AUTHOR: Veronica Figueroa
# DESCRIPTION: This evaluates the generalization of the stiffness mapping 
# parameter "c4_base" (optimized in "optimize_c4_batch") over naive meshes,
# the test set, outputting the test Mean Absolute Percent Error (MAPE)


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
from dataclasses import dataclass

# USER-DEFINED SETTINGS
# NOTE: many of these are the same as in "optimize_c4_batch"
# If confused, look there

# NOTE: OPTIMIZED PARAMETER FROM "optimize_c4_batch.py"
# REPLACE WITH YOUR SPECIFIC VALUE!!!!
BEST_C4_BASE = 52.22  

# all ligaments defined to be test cases
TEST_CSV = "test_ligaments.csv"

# same bounds as "optimize_c4_batch"
ALPHA = 0.6
BETA = 1.4

# Febio executable
FEBIO_EXE = "febio4"

# (same warning as optimize_c4_batch.py"):
# - File names expected inside each ligament folder
# - These will hold true if the python scripts inside "Ligament-Specific
# file generate scripts" were not edited (outside of user-defined input files)
# - If content of those scripts were changed, then change these default names
# accordingly
DEFAULT_DRIVER = "Driver.feb"
DEFAULT_T2_FILE = "element_t2star_nearest.csv"
DEFAULT_T2_COLUMN = "T2star_nearest"
DEFAULT_OUTPUT_XML = "acl_c4_values.xml"
DEFAULT_RUN_LOG = "febio_run.log"
DEFAULT_RX_FILE = "reaction_x.txt"
DEFAULT_RY_FILE = "reaction_y.txt"
DEFAULT_RZ_FILE = "reaction_z.txt"

NODE_SET_NAME = "femur_insertion"
FORCE_SIGN = 1.0

# linear automated stiffness calculation
DROP_ZERO_POINT = True
MIN_POINTS_LINEAR = 4
MIN_DISP_SPAN_LINEAR = 0.25
R2_WEIGHT = 1.0
SPAN_WEIGHT = 0.15

# Generated from FEBio manual and previous experiences 
# Ensures that if any of the simulations fail too early, it is caught
MIN_VALID_TIME = 0.05
MIN_VALID_TIME = 0.05
EARLY_FAILURE_TIME = 0.20
MIN_TRUSTED_FIT_SPAN = 1.0
MIN_R2 = 0.95

# penalties for failing early
FAIL_PENALTY = 1e6
EARLY_FAILURE_PENALTY = 100.0
FIT_SPAN_PENALTY_SCALE = 100.0
R2_PENALTY_SCALE = 50.0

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
    for name in [case.run_log, case.rx_file, case.ry_file, case.rz_file]:
        delete_if_exists(case.folder / name)


# loads cases
def load_cases(csv_path: str | Path) -> list[LigamentCase]:
    df = pd.read_csv(csv_path)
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

# Creaing xml outputs, finding values associated with current iteration's c4_base
def generate_c4_xml(
    c4_base: float,
    input_t2_file: Path,
    input_t2_column: str,
    output_xml: Path,
    alpha: float,
    beta: float,
) -> tuple[float, float]:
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
        raise ValueError(f"Could not find x/y/z prescribed displacement for node_set='{node_set_name}'")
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

    fit_result = detect_best_linear_region(disp, F_parallel)

    return {
        "stiffness": float(fit_result["slope"]),
        "intercept": float(fit_result["intercept"]),
        "r2": float(fit_result["r2"]),
        "fit_span": float(fit_result["span"]),
        "usable_end_time": float(usable_end_time),
        "usable_end_disp": float(usable_end_time * u_mag),
        "first_neg_jac_time": first_neg_jac_time,
    }


# Evaluates each case
# (remember, NO OPTIMIZATION in this test set step!!!)
def evaluate_case(case: LigamentCase, c4_base: float) -> dict:
    cleanup_case_outputs(case)

    driver_feb = case.folder / case.driver_feb
    input_t2_file = case.folder / case.input_t2_file
    output_xml = case.folder / case.output_xml
    run_log = case.folder / case.run_log
    rx_file = case.folder / case.rx_file
    ry_file = case.folder / case.ry_file
    rz_file = case.folder / case.rz_file

    try:
        generate_c4_xml(
            c4_base=c4_base,
            input_t2_file=input_t2_file,
            input_t2_column=case.input_t2_column,
            output_xml=output_xml,
            alpha=ALPHA,
            beta=BETA,
        )

        returncode = run_febio(
            febio_exe=FEBIO_EXE,
            driver_feb=driver_feb,
            run_log=run_log,
            workdir=case.folder,
        )

        result = compute_stiffness_from_partial_run(
            feb_path=driver_feb,
            run_log=run_log,
            rx_file=rx_file,
            ry_file=ry_file,
            rz_file=rz_file,
        )

        k_model = result["stiffness"]
        pct_err = abs(k_model - case.true_stiffness) / case.true_stiffness * 100.0

        if result["usable_end_time"] < EARLY_FAILURE_TIME:
            status = "unstable_early"
            early_failure_penalty = EARLY_FAILURE_PENALTY
        elif result["first_neg_jac_time"] is not None:
            status = "prefailure_truncated_at_negjac"
            early_failure_penalty = 0.0
        else:
            status = "ok_no_negjac_seen"
            early_failure_penalty = 0.0

        r2_penalty = 0.0
        if result["r2"] < MIN_R2:
            r2_penalty = R2_PENALTY_SCALE * (MIN_R2 - result["r2"])

        fit_span_penalty = 0.0
        if result["fit_span"] < MIN_TRUSTED_FIT_SPAN:
            fit_span_penalty = FIT_SPAN_PENALTY_SCALE * (MIN_TRUSTED_FIT_SPAN - result["fit_span"])

        total_penalty = early_failure_penalty + r2_penalty + fit_span_penalty
        score = pct_err + total_penalty

        return {
            "ligament_id": case.ligament_id,
            "true_stiffness": case.true_stiffness,
            "model_stiffness": k_model,
            "percent_error": pct_err,
            "intercept": result["intercept"],
            "r2": result["r2"],
            "fit_span": result["fit_span"],
            "usable_end_time": result["usable_end_time"],
            "first_neg_jac_time": result["first_neg_jac_time"],
            "status": status,
            "score": score,
            "returncode": returncode,
        }

    except Exception as exc:
        return {
            "ligament_id": case.ligament_id,
            "true_stiffness": case.true_stiffness,
            "model_stiffness": None,
            "percent_error": None,
            "intercept": None,
            "r2": None,
            "fit_span": None,
            "usable_end_time": None,
            "first_neg_jac_time": None,
            "status": f"failed: {exc}",
            "score": FAIL_PENALTY,
            "returncode": None,
        }


# MAIN
def main():
    cases = load_cases(TEST_CSV)
    print(f"Evaluating {len(cases)} held-out ligaments with BEST_C4_BASE = {BEST_C4_BASE}")

    results = []
    for case in cases:
        print(f"\n--- {case.ligament_id} ---")
        res = evaluate_case(case, BEST_C4_BASE)
        results.append(res)
        print(res)

    with open("test_set_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    valid_pct = [r["percent_error"] for r in results if r["percent_error"] is not None]
    if valid_pct:
        print("\n======================================")
        print("TEST SET SUMMARY")
        print("======================================")
        print(f"Mean percent error: {np.mean(valid_pct):.6f}")
        print(f"Median percent error: {np.median(valid_pct):.6f}")
        print(f"Std percent error: {np.std(valid_pct):.6f}")
    else:
        print("No valid test-set results were produced.")


if __name__ == "__main__":
    main()