import os
import glob
import numpy as np
import scipy.io as sio

# -------------------------------------------------------------------------
# Configuration and Path Definitions
# -------------------------------------------------------------------------
DATA_DIR = r"C:\RW-Mamba\data_SimTB"
OUTPUT_DIR = os.path.join(DATA_DIR, "dfnc_simtb")
COMBINED_OUTPUT_PATH = os.path.join(OUTPUT_DIR, "dfnc_simtb_all_subjects.npy")

# Sliding-window parameters
WINDOW_SIZE = 30
STRIDE = 1
EXPECTED_NUM_COMPONENTS = 30
EXPECTED_TIMEPOINTS = 150
EXPECTED_WINDOWS = (EXPECTED_TIMEPOINTS - WINDOW_SIZE) // STRIDE + 1  # 121 windows


def compute_sliding_window_dfnc(tc_matrix, window_size=30, stride=1):
    """
    Computes dynamic Functional Network Connectivity (dFNC) matrices
    using sliding-window Pearson correlation.

    Parameters:
        tc_matrix: np.ndarray of shape (T, N) -> (150, 30)
        window_size: int, duration of each temporal window (default: 30)
        stride: int, step size between windows (default: 1)

    Returns:
        dfnc: np.ndarray of shape (N, N, num_windows) -> (30, 30, 121)
    """
    num_timepoints, num_components = tc_matrix.shape
    num_windows = (num_timepoints - window_size) // stride + 1

    dfnc_matrix = np.zeros((num_components, num_components, num_windows), dtype=np.float32)

    for w_idx in range(num_windows):
        start_t = w_idx * stride
        end_t = start_t + window_size

        # Extract time-series segment for current window: shape (window_size, num_components)
        window_data = tc_matrix[start_t:end_t, :]

        # Verify that no component is constant within the window (standard deviation must be > 0)
        stds = np.std(window_data, axis=0)
        if np.any(stds == 0.0):
            zero_std_idx = np.where(stds == 0.0)[0]
            raise ValueError(
                f"Window {w_idx} (timepoints {start_t}:{end_t}) contains zero standard deviation "
                f"in components: {zero_std_idx.tolist()}."
            )

        # Pearson correlation: rowvar=False treats columns (components) as variables
        corr = np.corrcoef(window_data, rowvar=False)

        # Validate finite correlation output (no NaN or Inf values allowed)
        if not np.all(np.isfinite(corr)):
            raise ValueError(
                f"Computed correlation in window {w_idx} (timepoints {start_t}:{end_t}) "
                "contains NaN or Inf values."
            )

        dfnc_matrix[:, :, w_idx] = corr.astype(np.float32)

    return dfnc_matrix


def diagnose_tc_signal(subject_name, tc_matrix):
    """
    Performs detailed diagnostic reporting on TC time series if invalid values exist.
    """
    nan_mask = np.isnan(tc_matrix)
    inf_mask = np.isinf(tc_matrix)
    nan_count = int(np.sum(nan_mask))
    inf_count = int(np.sum(inf_mask))
    total_elements = tc_matrix.size
    finite_count = int(np.sum(np.isfinite(tc_matrix)))

    # Identify which components (columns) have NaN or Inf
    nan_cols = np.where(nan_mask.any(axis=0))[0].tolist()
    inf_cols = np.where(inf_mask.any(axis=0))[0].tolist()

    print("\n" + "=" * 70)
    print(f" [DIAGNOSTIC REPORT] Invalid Values Detected in {subject_name}")
    print("=" * 70)
    print(f"  - Shape of TC matrix    : {tc_matrix.shape}")
    print(f"  - Total elements        : {total_elements}")
    print(f"  - Total NaN count       : {nan_count} ({nan_count / total_elements * 100:.2f}%)")
    print(f"  - Total Inf count       : {inf_count} ({inf_count / total_elements * 100:.2f}%)")
    print(f"  - Finite values count   : {finite_count} ({finite_count / total_elements * 100:.2f}%)")
    print(f"  - Components with NaN   : {nan_cols}")
    print(f"  - Components with Inf   : {inf_cols}")
    print("=" * 70 + "\n")


def main():
    print("=" * 70)
    print("RECOMPUTING dFNC DATASET FROM SimTB SIM FILES")
    print("=" * 70)
    print(f"Data directory      : {DATA_DIR}")
    print(f"Output directory    : {OUTPUT_DIR}")
    print(f"Window size         : {WINDOW_SIZE}")
    print(f"Stride              : {STRIDE}")
    print("=" * 70)

    # Ensure output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Find all subject SIM .mat files
    sim_files = sorted(glob.glob(os.path.join(DATA_DIR, "sim_subject_*_SIM.mat")))
    num_subjects = len(sim_files)

    if num_subjects == 0:
        raise FileNotFoundError(f"No SIM files matching 'sim_subject_*_SIM.mat' found in {DATA_DIR}")

    print(f"Found {num_subjects} subject SIM files to process.\n")

    all_subjects_dfnc = []

    for idx, sim_file_path in enumerate(sim_files, start=1):
        file_name = os.path.basename(sim_file_path)
        subject_name = file_name.replace("_SIM.mat", "")

        print(f"[{idx}/{num_subjects}] Processing: {subject_name} ...", end=" ", flush=True)

        # Load MATLAB .mat file
        mat_data = sio.loadmat(sim_file_path)

        if "TC" not in mat_data:
            raise KeyError(f"Variable 'TC' not found in file: {file_name}")

        tc = mat_data["TC"]

        # Validate matrix shape
        expected_shape = (EXPECTED_TIMEPOINTS, EXPECTED_NUM_COMPONENTS)
        if tc.shape != expected_shape:
            raise ValueError(
                f"{subject_name}: Unexpected TC shape {tc.shape}. Expected {expected_shape}."
            )

        # Check for NaN or Inf in raw TC time series
        if not np.all(np.isfinite(tc)):
            diagnose_tc_signal(subject_name, tc)
            raise ValueError(f"{subject_name}: TC contains NaN or Inf values. Process halted.")

        # Compute dFNC using sliding window
        subject_dfnc = compute_sliding_window_dfnc(tc, window_size=WINDOW_SIZE, stride=STRIDE)

        # Save individual subject dFNC (.npy)
        subject_output_path = os.path.join(OUTPUT_DIR, f"{subject_name}_dfnc.npy")
        np.save(subject_output_path, subject_dfnc)

        all_subjects_dfnc.append(subject_dfnc)
        print(f"Done (shape: {subject_dfnc.shape})")

    # Stack all subjects into a combined array: (num_subjects, N, N, num_windows)
    combined_array = np.stack(all_subjects_dfnc, axis=0)
    np.save(COMBINED_OUTPUT_PATH, combined_array)

    print("\n" + "=" * 70)
    print("dFNC COMPUTATION COMPLETED SUCCESSFULLY")
    print("=" * 70)
    print(f"Combined dFNC array shape: {combined_array.shape}")
    print(f"Saved to                 : {COMBINED_OUTPUT_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    main()
