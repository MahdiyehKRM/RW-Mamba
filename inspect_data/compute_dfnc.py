import os
import glob
import numpy as np
from scipy.io import loadmat, savemat

def compute_sliding_window_dfnc(tc, window_size=30, step=1):
    """
    Computes Dynamic Functional Network Connectivity (dFNC) using sliding window Pearson correlation.
    
    Args:
        tc (numpy.ndarray): Timecourse matrix of shape (nT, nC) -> (150, 30).
        window_size (int): Length of the sliding window in time points (TRs).
        step (int): Step size (stride) to shift the window.
        
    Returns:
        dfnc (numpy.ndarray): dFNC tensor of shape (nC, nC, num_windows) -> (30, 30, num_windows).
    """
    num_timepoints, num_components = tc.shape
    num_windows = (num_timepoints - window_size) // step + 1
    
    # Pre-allocate array for dFNC: (nC, nC, num_windows)
    dfnc = np.zeros((num_components, num_components, num_windows), dtype=np.float32)
    
    for w in range(num_windows):
        start_idx = w * step
        end_idx = start_idx + window_size
        
        # Extract time window segment: shape (window_size, num_components)
        window_data = tc[start_idx:end_idx, :]
        
        # Calculate Pearson correlation matrix for this window: shape (num_components, num_components)
        corr_matrix = np.corrcoef(window_data, rowvar=False)
        
        # Replace possible NaNs or Infs (e.g. constant signals) with zero
        corr_matrix = np.nan_to_num(corr_matrix, nan=0.0, posinf=1.0, neginf=-1.0)
        
        dfnc[:, :, w] = corr_matrix
        
    return dfnc


def main():
    # Define directories
    base_dir = r"C:\RW-Mamba"
    data_dir = os.path.join(base_dir, "data_SimTB")
    output_dir = os.path.join(data_dir, "dfnc_simtb")
    
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Find all subject SIM files
    sim_files = sorted(glob.glob(os.path.join(data_dir, "*_SIM.mat")))
    print(f"Found {len(sim_files)} subject SIM files.")
    
    # Sliding window parameters (window_size=30 time points = 60 seconds with TR=2)
    window_size = 30
    step = 1
    
    all_dfnc_list = []
    
    for file_path in sim_files:
        filename = os.path.basename(file_path)
        subject_id = filename.replace("_SIM.mat", "")
        
        # Load .mat file
        mat_contents = loadmat(file_path)
        
        if 'TC' not in mat_contents:
            print(f"Skipping {filename}: 'TC' variable not found.")
            continue
            
        # Extract component timecourses: shape (150, 30)
        tc = mat_contents['TC']
        
        # Compute sliding-window dFNC: shape (30, 30, num_windows)
        dfnc = compute_sliding_window_dfnc(tc, window_size=window_size, step=step)
        
        # Save per-subject dFNC in both .mat and .npy formats for flexibility
        subject_output_mat = os.path.join(output_dir, f"{subject_id}_dFNC.mat")
        savemat(subject_output_mat, {'dfnc': dfnc})
        
        all_dfnc_list.append(dfnc)
        print(f"Processed: {subject_id} -> dFNC shape: {dfnc.shape}")
        
    # Stack all subjects into a single array: shape (num_subjects, 30, 30, num_windows)
    all_dfnc = np.array(all_dfnc_list)
    
    # Save combined dataset as .npy (matching FunctionalMamba input convention)
    combined_npy_path = os.path.join(output_dir, "dfnc_simtb_all_subjects.npy")
    np.save(combined_npy_path, all_dfnc)
    
    print("\n" + "="*60)
    print("Processing successfully finished!")
    print(f"Total subjects processed: {all_dfnc.shape[0]}")
    print(f"Combined dFNC array shape: {all_dfnc.shape}")
    print(f"Combined file saved to: {combined_npy_path}")
    print("="*60)


if __name__ == "__main__":
    main()
