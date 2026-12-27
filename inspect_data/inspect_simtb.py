import os
import scipy.io as sio
import numpy as np

# مسیر پوشه داده‌های SimTB نسبت به این اسکریپت
DATA_DIR = os.path.join("..", "data_SimTB")

def inspect_mat_file():
    if not os.path.exists(DATA_DIR):
        print(f"Error: Directory '{DATA_DIR}' does not exist!")
        return

    # لیست کردن تمام فایل‌های .mat
    mat_files = sorted([f for f in os.listdir(DATA_DIR) if f.endswith('.mat')])
    
    if not mat_files:
        print(f"No .mat files found in '{DATA_DIR}'.")
        print("Existing files in folder:", os.listdir(DATA_DIR)[:10])
        return

    print(f"Found {len(mat_files)} .mat files.")
    print("First 5 files:", mat_files[:5])
    print("=" * 60)

    # بررسی اولین فایل سابجکت
    sample_file = mat_files[0]
    file_path = os.path.join(DATA_DIR, sample_file)
    print(f"--> Inspecting: {sample_file}\n")

    try:
        mat_data = sio.loadmat(file_path)
        print("Keys and Shapes in .mat:")
        print("-" * 60)
        for key, val in mat_data.items():
            if key.startswith('__'):
                continue
            if isinstance(val, np.ndarray):
                print(f"Key: {key:<20} | Shape: {str(val.shape):<18} | Dtype: {val.dtype}")
                # اگر آرایه ۱ بعدی یا تک مقداری بود، مقدارش را هم نشان بده
                if val.size <= 5:
                    print(f"     Values: {val.flatten()}")
            elif isinstance(val, dict):
                print(f"Key: {key:<20} | Type: dict with keys: {list(val.keys())}")
            else:
                print(f"Key: {key:<20} | Type: {type(val)}")
        print("-" * 60)

    except Exception as e:
        print(f"Failed to read with scipy.io: {e}")
        print("Trying with h5py (in case file is MATLAB v7.3)...")
        try:
            import h5py
            with h5py.File(file_path, 'r') as f:
                print("Keys in HDF5 file:")
                for k in f.keys():
                    print(f"Key: {k} | Shape: {f[k].shape}")
        except Exception as e2:
            print(f"Failed with h5py as well: {e2}")

if __name__ == "__main__":
    inspect_mat_file()
