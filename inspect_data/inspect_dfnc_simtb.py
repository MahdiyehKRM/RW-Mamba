import os
import numpy as np
from scipy.io import loadmat

def inspect_dfnc_data():
    """
    Validates and inspects the generated dFNC dataset:
    - Checks the combined .npy file (shapes, data types, min/max values, NaN/Inf checks).
    - Checks matrix properties (symmetry, diagonal values).
    - Samples individual subject .mat files for integrity.
    """
    base_dir = r"C:\RW-Mamba"
    dfnc_dir = os.path.join(base_dir, "data_SimTB", "dfnc_simtb")
    combined_npy_path = os.path.join(dfnc_dir, "dfnc_simtb_all_subjects.npy")
    
    print("=" * 65)
    print("           dFNC OUTPUT DATASET INSPECTION")
    print("=" * 65)
    
    # 1. Verify existence of combined file
    if not os.path.exists(combined_npy_path):
        print(f"[ERROR] Combined file not found at: {combined_npy_path}")
        return
        
    # 2. Load and inspect the combined .npy array
    print(f"\n[1] Inspecting Combined File: dfnc_simtb_all_subjects.npy")
    data = np.load(combined_npy_path)
    
    print(f"  - Shape                : {data.shape}")
    print(f"  - Data Type (dtype)    : {data.dtype}")
    print(f"  - Total elements       : {data.size:,}")
    print(f"  - Memory usage         : {data.nbytes / (1024 * 1024):.2f} MB")
    
    # Check for NaN / Inf values
    nan_count = np.isnan(data).sum()
    inf_count = np.isinf(data).sum()
    print(f"  - NaN values count     : {nan_count}")
    print(f"  - Inf values count     : {inf_count}")
    
    # Value range check (Pearson correlation must be within [-1.0, 1.0])
    min_val = np.min(data)
    max_val = np.max(data)
    mean_val = np.mean(data)
    std_val = np.std(data)
    print(f"  - Min value            : {min_val:.4f}")
    print(f"  - Max value            : {max_val:.4f}")
    print(f"  - Mean value           : {mean_val:.4f}")
    print(f"  - Standard Deviation   : {std_val:.4f}")
    
    # 3. Mathematical property checks on a sample subject and window
    print(f"\n[2] Mathematical Sanity Checks (Subject 0, Window 0):")
    sample_mat = data[0, :, :, 0]  # First subject, first time window: (30, 30)
    
    # Check diagonal elements (Pearson correlation of a signal with itself should be 1.0)
    diagonal_vals = np.diag(sample_mat)
    is_diag_one = np.allclose(diagonal_vals, 1.0, atol=1e-4)
    print(f"  - Diagonal is all 1.0s : {is_diag_one} (min: {diagonal_vals.min():.4f}, max: {diagonal_vals.max():.4f})")
    
    # Check symmetry (Correlation matrix must be symmetric: A = A^T)
    is_symmetric = np.allclose(sample_mat, sample_mat.T, atol=1e-5)
    print(f"  - Matrix is symmetric  : {is_symmetric}")
    
    # 4. Check individual .mat files
    print(f"\n[3] Inspecting Sample Individual .mat Files:")
    sample_mat_file = os.path.join(dfnc_dir, "sim_subject_001_dFNC.mat")
    if os.path.exists(sample_mat_file):
        mat_content = loadmat(sample_mat_file)
        if 'dfnc' in mat_content:
            mat_shape = mat_content['dfnc'].shape
            print(f"  - File 'sim_subject_001_dFNC.mat' loaded successfully.")
            print(f"  - Stored 'dfnc' variable shape: {mat_shape}")
        else:
            print(f"  - [WARNING] 'dfnc' key missing in {sample_mat_file}")
    else:
        print(f"  - [WARNING] Sample file {sample_mat_file} not found.")

    print("\n" + "=" * 65)
    if nan_count == 0 and inf_count == 0 and is_symmetric and is_diag_one:
        print("  --> ALL CHECKS PASSED: Dataset is healthy and mathematically valid! <--")
    else:
        print("  --> WARNING: Some sanity checks reported unexpected values! <--")
    print("=" * 65)

if __name__ == "__main__":
    inspect_dfnc_data()
