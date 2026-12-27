from pathlib import Path
from scipy.io import loadmat

# Project root: one level up from inspect_data
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data_SimTB"

# Subject simulation metadata and component timecourses file to inspect
SAMPLE_FILE = "sim_subject_001_SIM.mat"


def main():
    if not DATA_DIR.exists():
        print(f"Data folder not found: {DATA_DIR}")
        return

    mat_files = sorted(DATA_DIR.glob("*.mat"))
    print(f"Data folder: {DATA_DIR}")
    print(f"Found {len(mat_files)} .mat files.")

    sample_path = DATA_DIR / SAMPLE_FILE
    if not sample_path.exists():
        print(f"\nSample file not found: {sample_path}")
        print("\nFirst .mat files available:")
        for path in mat_files[:10]:
            print(f"  {path.name}")
        return

    print("\n" + "=" * 60)
    print(f"Inspecting: {sample_path.name}")
    print("=" * 60)

    try:
        mat_data = loadmat(sample_path, squeeze_me=False, struct_as_record=False)
    except Exception as error:
        print(f"Could not read the file: {error}")
        return

    # Exclude internal MATLAB metadata keys (e.g., __header__, __version__)
    data_keys = [key for key in mat_data if not key.startswith("__")]

    if not data_keys:
        print("No data variables found in this .mat file.")
        return

    print("\nKeys and shapes:")
    for key in data_keys:
        value = mat_data[key]
        print(f"  Key: {key}")
        print(f"    Shape: {getattr(value, 'shape', 'N/A')}")
        print(f"    Dtype: {getattr(value, 'dtype', type(value).__name__)}")

        # Print fields if the variable is a MATLAB struct
        fields = getattr(value, "_fieldnames", None)
        if fields:
            print(f"    Fields: {fields}")

    print("\nInspection complete.")


if __name__ == "__main__":
    main()
