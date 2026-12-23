import numpy as np

def calculate_isc_noise_ceiling(subject_data_list):
    """
    Calculates Inter-Subject Correlation (ISC) for a given voxel/ROI time course 
    to estimate the noise ceiling of the fMRI signal.
    
    Args:
        subject_data_list: List of 2D numpy arrays.
                           Each array is expected to be shape (T, V) 
                           where T is timepoints and V is voxels.
                           All subjects must have identical shape for the shared segment.
    
    Returns:
        np.ndarray: Average correlation array of shape (V,) across all unique subject pairs.
                    This estimates the upper bound of extractable shared variance.
    """
    n_subjects = len(subject_data_list)
    if n_subjects < 2:
        raise ValueError("At least two subjects are required to calculate ISC (Noise Ceiling).")
        
    s_shape = subject_data_list[0].shape
    for s in subject_data_list:
        if s.shape != s_shape:
            raise ValueError("All subject arrays must have the exact same shape (Time, Voxels).")
            
    n_timepoints, n_voxels = s_shape
    
    correlations = []
    
    # Calculate temporal correlation per voxel for every pair
    for i in range(n_subjects):
        for j in range(i + 1, n_subjects):
            subj1 = subject_data_list[i]
            subj2 = subject_data_list[j]
            
            # Center sequences
            s1_centered = subj1 - subj1.mean(axis=0, keepdims=True)
            s2_centered = subj2 - subj2.mean(axis=0, keepdims=True)
            
            # Covariance & Variance along temporal axis (axis 0)
            cov = (s1_centered * s2_centered).mean(axis=0)
            var1 = (s1_centered ** 2).mean(axis=0)
            var2 = (s2_centered ** 2).mean(axis=0)
            
            # Prevent divide by zero
            corr = cov / np.sqrt(var1 * var2 + 1e-12)
            correlations.append(corr)
            
    # Return average across all unique subject pairs
    mean_isc = np.mean(correlations, axis=0)
    return mean_isc

if __name__ == "__main__":
    import os
    import sys
    from pathlib import Path
    import yaml
    
    # Allow importing from src
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.data_loader import load_config
    
    print("=====================================================")
    print(" fMRI PREPROCESSING VALIDATION: NOISE CEILING TEST   ")
    print("=====================================================")
    print("This script checks if the preprocessed fMRI data contains")
    print("shared narrative signal by measuring the Inter-Subject")
    print("Correlation (ISC) across subjects listening to the same story.\n")
    
    try:
        config = load_config()
    except Exception as e:
        print(f"Could not load config: {e}")
        # Build hardcoded subjects if config fails
        config = {
            "data": {
                "processed_root": "LPP_Project/processed_data",
                "subjects": {
                    "en": ["sub-EN057", "sub-EN058", "sub-EN059"],
                    "fr": ["sub-FR001", "sub-FR002", "sub-FR003"],
                    "cn": ["sub-CN001", "sub-CN002", "sub-CN003"]
                }
            }
        }
        
    processed_dir = Path(config.get("data", {}).get("processed_root", "LPP_Project/processed_data"))
    subjects_dict = config.get("data", {}).get("subjects", {})
    
    for lang, subjects in subjects_dict.items():
        print(f"--- Analyzing {lang.upper()} (Subjects: {', '.join(subjects)}) ---")
        lang_data = []
        
        for sub in subjects:
            test_path = processed_dir / sub / "X_test.npy"
            if not test_path.exists():
                print(f"  [!] Missing data for {sub}: {test_path}")
                continue
            
            try:
                data = np.load(test_path) # Shape: (TRs, Voxels)
                lang_data.append(data)
            except Exception as e:
                print(f"  [!] Error loading {sub}: {e}")
                
        if len(lang_data) < 2:
            print(f"  [!] Not enough subjects loaded for {lang.upper()} to calculate ISC.\n")
            continue
            
        # Calculate Noise Ceiling
        try:
            mean_isc = calculate_isc_noise_ceiling(lang_data)
            mean_all_voxels = np.mean(mean_isc)
            
            # Sort to find the best functioning voxels (e.g. Auditory Cortex)
            top_100_mean = np.mean(np.sort(mean_isc)[-100:])
            top_10_percent = np.mean(np.sort(mean_isc)[-int(len(mean_isc)*0.1):])
            
            print(f"  > Mean ISC (All {len(mean_isc)} voxels): {mean_all_voxels:.4f}")
            print(f"  > Mean ISC (Top 10% voxels):    {top_10_percent:.4f}")
            print(f"  > Mean ISC (Top 100 voxels):    {top_100_mean:.4f}")
            print("")
            
            if top_100_mean > 0.15:
                print("  => VERDICT: PREPROCESSING IS GOOD! Shared signal is detected.\n")
            elif top_100_mean > 0.05:
                print("  => VERDICT: BORDERLINE. Some signal detected, but quite noisy.\n")
            else:
                print("  => VERDICT: POOR! Almost no shared signal. Check detrending, Z-scoring, or HRF logic.\n")
                
        except Exception as e:
            print(f"  [!] Analysis failed for {lang.upper()}: {e}\n")
