import os
import glob
import numpy as np
from scipy.io import loadmat, savemat


# Project paths
BASE_DIR = r"C:\RW-Mamba"
DATA_DIR = os.path.join(BASE_DIR, "data_SimTB")
OUTPUT_DIR = os.path.join(DATA_DIR, "dfnc_simtb")

# dFNC parameters
WINDOW_SIZE = 30
STRIDE = 1


def compute_window_correlation(window_data, subject_name, window_index):
    """
    Compute a Pearson correlation matrix for one time window.

    Input shape:
        window_data = (time_points, components)

    Output shape:
        correlation_matrix = (components, components)
    """

    if window_data.ndim != 2:
        raise ValueError(
            f"{subject_name}, window {window_index}: "
            f"Expected a 2D window, got shape {window_data.shape}."
        )

    time_points, n_components = window_data.shape

    if time_points < 2:
        raise ValueError(
            f"{subject_name}, window {window_index}: "
            "At least two time points are required."
        )

    if not np.all(np.isfinite(window_data)):
        raise ValueError(
            f"{subject_name}, window {window_index}: "
            "The window contains NaN or Inf values."
        )

    # Standard deviation of every component across time
    component_std = np.std(window_data, axis=0)

    # Pearson correlation is undefined for a constant signal
    constant_components = np.where(component_std <= 1e-12)[0]

    if len(constant_components) > 0:
        raise ValueError(
            f"{subject_name}, window {window_index}: "
            f"Constant component(s) found: {constant_components.tolist()}. "
            f"Component standard deviations: {component_std[constant_components]}"
        )

    # Each column is one component and each row is one time point
    correlation_matrix = np.corrcoef(window_data, rowvar=False)

    if correlation_matrix.shape != (n_components, n_components):
        raise ValueError(
            f"{subject_name}, window {window_index}: "
            f"Unexpected correlation shape {correlation_matrix.shape}."
        )

    if not np.all(np.isfinite(correlation_matrix)):
        raise ValueError(
            f"{subject_name}, window {window_index}: "
            "Correlation matrix contains NaN or Inf values."
        )

    # Enforce the mathematical diagonal of a correlation matrix
    np.fill_diagonal(correlation_matrix, 1.0)

    # Numerical cleanup for symmetry
    correlation_matrix = (correlation_matrix + correlation_matrix.T) / 2.0

    if np.min(correlation_matrix) < -1.000001:
        raise ValueError(
            f"{subject_name}, window {window_index}: "
            "Correlation value is smaller than -1."
        )

    if np.max(correlation_matrix) > 1.000001:
        raise ValueError(
            f"{subject_name}, window {window_index}: "
            "Correlation value is larger than 1."
        )

    return correlation_matrix


def compute_subject_dfnc(sim_file_path):
    """
    Compute dFNC for one subject.

    Expected TC shape:
        (150, 30) = (time points, components)

    Output shape:
        (30, 30, number_of_windows)
    """

    subject_name = os.path.basename(sim_file_path).replace("_SIM.mat", "")

    mat_data = loadmat(sim_file_path)

    if "TC" not in mat_data:
        raise KeyError(
            f"{subject_name}: Variable 'TC' was not found in the MAT file."
        )

    tc = np.asarray(mat_data["TC"], dtype=np.float64)

    if tc.ndim != 2:
        raise ValueError(
            f"{subject_name}: TC must be 2D, but its shape is {tc.shape}."
        )

    n_time_points, n_components = tc.shape

    if n_time_points < WINDOW_SIZE:
        raise ValueError(
            f"{subject_name}: TC has only {n_time_points} time points, "
            f"but WINDOW_SIZE is {WINDOW_SIZE}."
        )

    if n_components != 30:
        print(
            f"[WARNING] {subject_name}: "
            f"Expected 30 components, but TC has {n_components}."
        )

    if not np.all(np.isfinite(tc)):
        raise ValueError(
            f"{subject_name}: TC contains NaN or Inf values."
        )

    # Print basic diagnostics for every subject
    tc_std = np.std(tc, axis=0)

    print(
        f"{subject_name}: "
        f"TC shape={tc.shape}, "
        f"TC min={np.min(tc):.6f}, "
        f"TC max={np.max(tc):.6f}, "
        f"TC std min={np.min(tc_std):.6e}, "
        f"TC std max={np.max(tc_std):.6e}"
    )

    # Number of sliding windows
    n_windows = ((n_time_points - WINDOW_SIZE) // STRIDE) + 1

    dfnc = np.empty(
        (n_components, n_components, n_windows),
        dtype=np.float32
    )

    for window_index, start in enumerate(
        range(0, n_time_points - WINDOW_SIZE + 1, STRIDE)
    ):
        end = start + WINDOW_SIZE

        # Shape: (WINDOW_SIZE, n_components)
        window_data = tc[start:end, :]

        correlation_matrix = compute_window_correlation(
            window_data=window_data,
            subject_name=subject_name,
            window_index=window_index
        )

        dfnc[:, :, window_index] = correlation_matrix.astype(np.float32)

    # Final validation for this subject
    if not np.all(np.isfinite(dfnc)):
        raise ValueError(
            f"{subject_name}: Final dFNC contains NaN or Inf values."
        )

    diagonal_values = np.diagonal(dfnc, axis1=0, axis2=1)

    if not np.allclose(diagonal_values, 1.0, atol=1e-5):
        raise ValueError(
            f"{subject_name}: Some diagonal values are not equal to 1."
        )

    if np.allclose(dfnc, 0.0):
        raise ValueError(
            f"{subject_name}: dFNC is entirely zero. "
            "The result will not be saved."
        )

    return dfnc


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    sim_files = sorted(
        glob.glob(os.path.join(DATA_DIR, "*_SIM.mat"))
    )

    if len(sim_files) == 0:
        raise FileNotFoundError(
            f"No *_SIM.mat files were found in:\n{DATA_DIR}"
        )

    print("=" * 70)
    print("RECOMPUTING dFNC DATASET")
    print("=" * 70)
    print(f"Data directory      : {DATA_DIR}")
    print(f"Output directory    : {OUTPUT_DIR}")
    print(f"Number of subjects  : {len(sim_files)}")
    print(f"Window size         : {WINDOW_SIZE}")
    print(f"Stride              : {STRIDE}")
    print("=" * 70)

    all_subject_dfnc = []

    # Compute all subjects before writing the combined file
    # This prevents saving a partially valid dataset if an error occurs.
    for subject_index, sim_file_path in enumerate(sim_files, start=1):
        subject_name = os.path.basename(sim_file_path).replace(
            "_SIM.mat", ""
        )

        print(
            f"\n[{subject_index}/{len(sim_files)}] "
            f"Processing {subject_name}"
        )

        dfnc = compute_subject_dfnc(sim_file_path)

        print(f"  dFNC shape: {dfnc.shape}")
        print(f"  Min value: {np.min(dfnc):.6f}")
        print(f"  Max value: {np.max(dfnc):.6f}")
        print(f"  Mean value: {np.mean(dfnc):.6f}")
        print(f"  Std value: {np.std(dfnc):.6f}")

        # Save individual MAT file in the existing output directory
        individual_output_path = os.path.join(
            OUTPUT_DIR,
            f"{subject_name}_dFNC.mat"
        )

        savemat(
            individual_output_path,
            {
                "dfnc": dfnc,
                "window_size": WINDOW_SIZE,
                "stride": STRIDE
            }
        )

        all_subject_dfnc.append(dfnc)

    # Stack subjects into:
    # (subjects, components, components, windows)
    combined_dfnc = np.stack(all_subject_dfnc, axis=0)

    combined_output_path = os.path.join(
        OUTPUT_DIR,
        "dfnc_simtb_all_subjects.npy"
    )

    np.save(combined_output_path, combined_dfnc)

    # Final validation of the complete dataset
    print("\n" + "=" * 70)
    print("FINAL DATASET VALIDATION")
    print("=" * 70)

    print(f"Combined shape       : {combined_dfnc.shape}")
    print(f"Combined dtype       : {combined_dfnc.dtype}")
    print(f"Min value            : {np.min(combined_dfnc):.6f}")
    print(f"Max value            : {np.max(combined_dfnc):.6f}")
    print(f"Mean value           : {np.mean(combined_dfnc):.6f}")
    print(f"Standard deviation   : {np.std(combined_dfnc):.6f}")
    print(f"NaN count            : {np.isnan(combined_dfnc).sum()}")
    print(f"Inf count            : {np.isinf(combined_dfnc).sum()}")

    sample_matrix = combined_dfnc[0, :, :, 0]

    print(
        f"Sample diagonal min  : {np.min(np.diag(sample_matrix)):.6f}"
    )
    print(
        f"Sample diagonal max  : {np.max(np.diag(sample_matrix)):.6f}"
    )
    print(
        f"Sample symmetric     : "
        f"{np.allclose(sample_matrix, sample_matrix.T, atol=1e-5)}"
    )

    print("\nSaved combined file:")
    print(combined_output_path)

    print("\nAll dFNC files were recomputed successfully.")
    print("=" * 70)


if __name__ == "__main__":
    main()
