# filename: codebase/step_3.py
import sys
import os
sys.path.insert(0, os.path.abspath("codebase"))
import numpy as np
import os
from datetime import datetime

def map_linear_to_indices(lin_idx, nx, ny, nz, n_per_time):
    t = lin_idx // n_per_time
    rem = lin_idx % n_per_time
    x = rem // (ny * nz)
    rem2 = rem % (ny * nz)
    y = rem2 // nz
    z = rem2 % nz
    return t.astype(np.int32), x.astype(np.int32), y.astype(np.int32), z.astype(np.int32)

def sample_space_time_indices(n_time_valid, nx, ny, nz, n_samples, seed=42):
    n_per_time = nx * ny * nz
    total = n_time_valid * n_per_time
    if n_samples > total:
        n_samples = total
    rng = np.random.RandomState(seed)
    lin = rng.choice(total, size=n_samples, replace=False).astype(np.int64)
    t, x, y, z = map_linear_to_indices(lin, nx, ny, nz, n_per_time)
    return lin, t, x, y, z

def gather_from_system_memmap(system_memmap, var_idx, t_idx_valid, x_idx, y_idx, z_idx, t_offset):
    t_actual = t_idx_valid + t_offset
    vals = system_memmap[t_actual, var_idx, x_idx, y_idx, z_idx]
    return vals.astype(np.float32, copy=False)

def gather_from_npz(npz_path, key, t_idx_valid, x_idx, y_idx, z_idx, t_offset):
    with np.load(npz_path) as f:
        arr = f[key]
        t_actual = t_idx_valid + t_offset
        vals = arr[t_actual, x_idx, y_idx, z_idx]
        vals = vals.astype(np.float32, copy=False)
    return vals

def validate_flattening_consistency(system_memmap, rho_feature, t_idx_valid, x_idx, y_idx, z_idx, check_index, t_offset):
    t = int(t_idx_valid[check_index]) + t_offset
    x = int(x_idx[check_index])
    y = int(y_idx[check_index])
    z = int(z_idx[check_index])
    direct_val = system_memmap[t, 3, x, y, z]
    sampled_val = float(rho_feature[check_index])
    return np.isclose(direct_val, sampled_val, rtol=1e-6, atol=1e-6)

def build_feature_library(system_path, deriv_paths, temp_deriv_path, n_sub_samples, seed=42):
    data = np.load(system_path, mmap_mode='r')
    T, V, nx, ny, nz = data.shape
    n_time_valid = T - 2
    lin_idx, t_idx, x_idx, y_idx, z_idx = sample_space_time_indices(n_time_valid, nx, ny, nz, n_sub_samples, seed=seed)
    rho_vals = gather_from_system_memmap(data, 3, t_idx, x_idx, y_idx, z_idx, t_offset=1)
    vx_vals = gather_from_system_memmap(data, 0, t_idx, x_idx, y_idx, z_idx, t_offset=1)
    vy_vals = gather_from_system_memmap(data, 1, t_idx, x_idx, y_idx, z_idx, t_offset=1)
    vz_vals = gather_from_system_memmap(data, 2, t_idx, x_idx, y_idx, z_idx, t_offset=1)
    ok = validate_flattening_consistency(data, rho_vals, t_idx, x_idx, y_idx, z_idx, check_index=min(123, rho_vals.size - 1), t_offset=1)
    if not ok:
        raise RuntimeError("Validation of index flattening failed. The sampled feature does not match the original data at the mapped indices.")
    drho_dx = gather_from_npz(deriv_paths["rho"], "d_dx", t_idx, x_idx, y_idx, z_idx, t_offset=1)
    drho_dy = gather_from_npz(deriv_paths["rho"], "d_dy", t_idx, x_idx, y_idx, z_idx, t_offset=1)
    drho_dz = gather_from_npz(deriv_paths["rho"], "d_dz", t_idx, x_idx, y_idx, z_idx, t_offset=1)
    lap_rho = gather_from_npz(deriv_paths["rho"], "laplacian", t_idx, x_idx, y_idx, z_idx, t_offset=1)
    dvx_dx = gather_from_npz(deriv_paths["vx"], "d_dx", t_idx, x_idx, y_idx, z_idx, t_offset=1)
    dvx_dy = gather_from_npz(deriv_paths["vx"], "d_dy", t_idx, x_idx, y_idx, z_idx, t_offset=1)
    dvx_dz = gather_from_npz(deriv_paths["vx"], "d_dz", t_idx, x_idx, y_idx, z_idx, t_offset=1)
    lap_vx = gather_from_npz(deriv_paths["vx"], "laplacian", t_idx, x_idx, y_idx, z_idx, t_offset=1)
    dvy_dx = gather_from_npz(deriv_paths["vy"], "d_dx", t_idx, x_idx, y_idx, z_idx, t_offset=1)
    dvy_dy = gather_from_npz(deriv_paths["vy"], "d_dy", t_idx, x_idx, y_idx, z_idx, t_offset=1)
    dvy_dz = gather_from_npz(deriv_paths["vy"], "d_dz", t_idx, x_idx, y_idx, z_idx, t_offset=1)
    lap_vy = gather_from_npz(deriv_paths["vy"], "laplacian", t_idx, x_idx, y_idx, z_idx, t_offset=1)
    dvz_dx = gather_from_npz(deriv_paths["vz"], "d_dx", t_idx, x_idx, y_idx, z_idx, t_offset=1)
    dvz_dy = gather_from_npz(deriv_paths["vz"], "d_dy", t_idx, x_idx, y_idx, z_idx, t_offset=1)
    dvz_dz = gather_from_npz(deriv_paths["vz"], "d_dz", t_idx, x_idx, y_idx, z_idx, t_offset=1)
    lap_vz = gather_from_npz(deriv_paths["vz"], "laplacian", t_idx, x_idx, y_idx, z_idx, t_offset=1)
    div_v = gather_from_npz(deriv_paths["divcurl"], "divergence", t_idx, x_idx, y_idx, z_idx, t_offset=1)
    curl_x = gather_from_npz(deriv_paths["divcurl"], "curl_x", t_idx, x_idx, y_idx, z_idx, t_offset=1)
    curl_y = gather_from_npz(deriv_paths["divcurl"], "curl_y", t_idx, x_idx, y_idx, z_idx, t_offset=1)
    curl_z = gather_from_npz(deriv_paths["divcurl"], "curl_z", t_idx, x_idx, y_idx, z_idx, t_offset=1)
    vdot_grad_rho = vx_vals * drho_dx + vy_vals * drho_dy + vz_vals * drho_dz
    vdot_grad_vx = vx_vals * dvx_dx + vy_vals * dvx_dy + vz_vals * dvx_dz
    vdot_grad_vy = vx_vals * dvy_dx + vy_vals * dvy_dy + vz_vals * dvy_dz
    vdot_grad_vz = vx_vals * dvz_dx + vy_vals * dvz_dy + vz_vals * dvz_dz
    feats = []
    names = []
    feats.append(rho_vals); names.append("rho")
    feats.append(vx_vals); names.append("vx")
    feats.append(vy_vals); names.append("vy")
    feats.append(vz_vals); names.append("vz")
    feats.append(rho_vals * rho_vals); names.append("rho^2")
    feats.append(vx_vals * vx_vals); names.append("vx^2")
    feats.append(vy_vals * vy_vals); names.append("vy^2")
    feats.append(vz_vals * vz_vals); names.append("vz^2")
    feats.append(rho_vals * vx_vals); names.append("rho*vx")
    feats.append(rho_vals * vy_vals); names.append("rho*vy")
    feats.append(rho_vals * vz_vals); names.append("rho*vz")
    feats.append(vx_vals * vy_vals); names.append("vx*vy")
    feats.append(vx_vals * vz_vals); names.append("vx*vz")
    feats.append(vy_vals * vz_vals); names.append("vy*vz")
    feats.append(drho_dx); names.append("drho_dx")
    feats.append(drho_dy); names.append("drho_dy")
    feats.append(drho_dz); names.append("drho_dz")
    feats.append(dvx_dx); names.append("dvx_dx")
    feats.append(dvx_dy); names.append("dvx_dy")
    feats.append(dvx_dz); names.append("dvx_dz")
    feats.append(dvy_dx); names.append("dvy_dx")
    feats.append(dvy_dy); names.append("dvy_dy")
    feats.append(dvy_dz); names.append("dvy_dz")
    feats.append(dvz_dx); names.append("dvz_dx")
    feats.append(dvz_dy); names.append("dvz_dy")
    feats.append(dvz_dz); names.append("dvz_dz")
    feats.append(vdot_grad_rho); names.append("v_dot_grad_rho")
    feats.append(vdot_grad_vx); names.append("(v_dot_grad)_vx")
    feats.append(vdot_grad_vy); names.append("(v_dot_grad)_vy")
    feats.append(vdot_grad_vz); names.append("(v_dot_grad)_vz")
    feats.append(lap_rho); names.append("lap_rho")
    feats.append(lap_vx); names.append("lap_vx")
    feats.append(lap_vy); names.append("lap_vy")
    feats.append(lap_vz); names.append("lap_vz")
    feats.append(rho_vals * lap_rho); names.append("rho*lap_rho")
    feats.append(rho_vals * lap_vx); names.append("rho*lap_vx")
    feats.append(rho_vals * lap_vy); names.append("rho*lap_vy")
    feats.append(rho_vals * lap_vz); names.append("rho*lap_vz")
    feats.append(div_v); names.append("div_v")
    feats.append(rho_vals * div_v); names.append("rho*div_v")
    feats.append(curl_x); names.append("curl_x")
    feats.append(curl_y); names.append("curl_y")
    feats.append(curl_z); names.append("curl_z")
    X = np.stack(feats, axis=1).astype(np.float32, copy=False)
    with np.load(temp_deriv_path) as f:
        drho_dt_full = f["drho_dt"]
        dvx_dt_full = f["dvx_dt"]
        dvy_dt_full = f["dvy_dt"]
        dvz_dt_full = f["dvz_dt"]
        y_rho = drho_dt_full[t_idx, x_idx, y_idx, z_idx].astype(np.float32, copy=False)
        y_vx = dvx_dt_full[t_idx, x_idx, y_idx, z_idx].astype(np.float32, copy=False)
        y_vy = dvy_dt_full[t_idx, x_idx, y_idx, z_idx].astype(np.float32, copy=False)
        y_vz = dvz_dt_full[t_idx, x_idx, y_idx, z_idx].astype(np.float32, copy=False)
    return X, y_rho, y_vx, y_vy, y_vz, np.array(names, dtype="U"), lin_idx, t_idx, x_idx, y_idx, z_idx, (nx, ny, nz), n_time_valid

def standardize_and_split(X, y_dict, test_size=0.2, seed=42):
    try:
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import train_test_split
    except Exception as e:
        print("Required scikit-learn components are missing: " + str(e))
        raise
    scaler = StandardScaler(with_mean=True, with_std=True, copy=True)
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, idx_train, idx_test = train_test_split(X_scaled, np.arange(X_scaled.shape[0]), test_size=test_size, random_state=seed, shuffle=True)
    splits = {}
    for key in y_dict:
        y = y_dict[key]
        y_train = y[idx_train]
        y_test = y[idx_test]
        splits[key] = (y_train, y_test)
    return scaler, X_scaled, X_train, X_test, idx_train, idx_test, splits

def print_summary(n_total_valid, n_sub, n_features, feature_names, scaler, X, X_scaled, splits, idx_train, idx_test):
    np.set_printoptions(precision=6, suppress=False, linewidth=200, threshold=1000000)
    print("Feature library construction and data preparation summary:")
    print("  Total valid samples across t=1..8: " + str(n_total_valid))
    print("  Subsampled samples: " + str(n_sub))
    print("  Number of features: " + str(n_features))
    print("  Feature names (43):")
    print("  " + str(list(feature_names)))
    means = np.mean(X, axis=0)
    stds = np.std(X, axis=0)
    print("Per-feature mean and std before scaling (computed on subsample):")
    for i in range(n_features):
        print("  " + feature_names[i] + " -> mean=" + str(float(means[i])) + ", std=" + str(float(stds[i])))
    means_scaled = np.mean(X_scaled, axis=0)
    stds_scaled = np.std(X_scaled, axis=0)
    mean_max_abs = float(np.max(np.abs(means_scaled)))
    std_deviation_from_one = float(np.max(np.abs(stds_scaled - 1.0)))
    print("Scaled features summary:")
    print("  Max absolute mean across features after scaling: " + str(mean_max_abs))
    print("  Max absolute deviation of std from 1 after scaling: " + str(std_deviation_from_one))
    print("Train/test split sizes (common indices used for all targets):")
    print("  Train size: " + str(idx_train.size) + ", Test size: " + str(idx_test.size))
    print("Target arrays available for variables: " + str(list(splits.keys())))

if __name__ == '__main__':
    data_input_path = "/Users/fvillaescusa/Library/CloudStorage/Dropbox/Denario/Arizona/data/system.npy"
    data_dir = "data/"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    deriv_paths = {
        "rho": os.path.join(data_dir, "density_spatial_derivatives_step2.npz"),
        "vx": os.path.join(data_dir, "velocity_x_spatial_derivatives_step2.npz"),
        "vy": os.path.join(data_dir, "velocity_y_spatial_derivatives_step2.npz"),
        "vz": os.path.join(data_dir, "velocity_z_spatial_derivatives_step2.npz"),
        "divcurl": os.path.join(data_dir, "velocity_divergence_curl_step2.npz"),
    }
    temp_deriv_path = os.path.join(data_dir, "temporal_derivatives_step2.npz")
    n_sub_samples = 200000
    try:
        X, y_rho, y_vx, y_vy, y_vz, feature_names, lin_idx, t_idx, x_idx, y_idx, z_idx, grid_shape, n_time_valid = build_feature_library(
            data_input_path, deriv_paths, temp_deriv_path, n_sub_samples, seed=42
        )
    except Exception as e:
        print("Error during feature construction: " + str(e))
        raise
    y_dict = {"drho_dt": y_rho, "dvx_dt": y_vx, "dvy_dt": y_vy, "dvz_dt": y_vz}
    try:
        scaler, X_scaled, X_train, X_test, idx_train, idx_test, splits = standardize_and_split(X, y_dict, test_size=0.2, seed=42)
    except Exception as e:
        print("Error during standardization or splitting: " + str(e))
        raise
    n_per_time = int(grid_shape[0] * grid_shape[1] * grid_shape[2])
    n_total_valid = int(n_time_valid * n_per_time)
    print_summary(n_total_valid, X.shape[0], X.shape[1], feature_names, scaler, X, X_scaled, splits, idx_train, idx_test)
    out_npz = os.path.join(data_dir, "step3_feature_data_" + timestamp + ".npz")
    try:
        np.savez_compressed(
            out_npz,
            feature_names=np.array(feature_names, dtype="U"),
            X_subsample=X.astype(np.float32, copy=False),
            X_subsample_scaled=X_scaled.astype(np.float32, copy=False),
            X_train=X_train.astype(np.float32, copy=False),
            X_test=X_test.astype(np.float32, copy=False),
            y_rho_train=splits["drho_dt"][0].astype(np.float32, copy=False),
            y_rho_test=splits["drho_dt"][1].astype(np.float32, copy=False),
            y_vx_train=splits["dvx_dt"][0].astype(np.float32, copy=False),
            y_vx_test=splits["dvx_dt"][1].astype(np.float32, copy=False),
            y_vy_train=splits["dvy_dt"][0].astype(np.float32, copy=False),
            y_vy_test=splits["dvy_dt"][1].astype(np.float32, copy=False),
            y_vz_train=splits["dvz_dt"][0].astype(np.float32, copy=False),
            y_vz_test=splits["dvz_dt"][1].astype(np.float32, copy=False),
            scaler_mean=scaler.mean_.astype(np.float64, copy=False),
            scaler_scale=scaler.scale_.astype(np.float64, copy=False),
            subsample_linear_indices=lin_idx.astype(np.int64, copy=False),
            subsample_t_indices=t_idx.astype(np.int32, copy=False),
            subsample_x_indices=x_idx.astype(np.int32, copy=False),
            subsample_y_indices=y_idx.astype(np.int32, copy=False),
            subsample_z_indices=z_idx.astype(np.int32, copy=False),
            train_indices=idx_train.astype(np.int64, copy=False),
            test_indices=idx_test.astype(np.int64, copy=False),
            grid_shape=np.array(grid_shape, dtype=np.int32),
            n_time_valid=np.int32(n_time_valid),
            random_seed=np.int32(42)
        )
    except Exception as e:
        print("Error saving prepared data: " + str(e))
        raise
    print("Prepared feature and target datasets saved to " + out_npz)