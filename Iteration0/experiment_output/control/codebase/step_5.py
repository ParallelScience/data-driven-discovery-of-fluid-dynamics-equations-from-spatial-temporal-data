# filename: codebase/step_5.py
import sys
import os
sys.path.insert(0, os.path.abspath("codebase"))
import numpy as np
import pickle
import matplotlib.pyplot as plt
from matplotlib import rcParams
from datetime import datetime
import os

def load_latest_by_prefix(data_dir, prefix):
    candidates = []
    for fn in os.listdir(data_dir):
        if fn.startswith(prefix):
            full = os.path.join(data_dir, fn)
            if os.path.isfile(full):
                candidates.append((full, os.path.getmtime(full)))
    if len(candidates) == 0:
        raise FileNotFoundError("No files found in " + data_dir + " with prefix " + prefix)
    candidates.sort(key=lambda x: x[1])
    return candidates[-1][0]

def evaluate_predictions(y_true_train, y_pred_train, y_true_test, y_pred_test):
    from sklearn.metrics import mean_squared_error, r2_score
    mse_train = float(mean_squared_error(y_true_train, y_pred_train))
    r2_train = float(r2_score(y_true_train, y_pred_train))
    mse_test = float(mean_squared_error(y_true_test, y_pred_test))
    r2_test = float(r2_score(y_true_test, y_pred_test))
    return {"mse_train": mse_train, "r2_train": r2_train, "mse_test": mse_test, "r2_test": r2_test}

def print_metrics(metrics_per_target, alphas_per_target):
    print("Evaluation metrics for discovered equations (standardized feature space):")
    for tgt in ["drho_dt", "dvx_dt", "dvy_dt", "dvz_dt"]:
        m = metrics_per_target[tgt]
        a = alphas_per_target.get(tgt, np.nan)
        print("Target: " + tgt)
        print("  Selected alpha: " + str(a))
        print("  Train MSE: " + str(m["mse_train"]) + " | Train R^2: " + str(m["r2_train"]))
        print("  Test  MSE: " + str(m["mse_test"]) + " | Test  R^2: " + str(m["r2_test"]))

def plot_scatter_residuals(y_tr, y_pr, y_te, y_pe, target_name, out_path):
    rcParams['text.usetex'] = False
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes[0, 0].scatter(y_tr, y_pr, s=5, alpha=0.4, color='tab:blue', edgecolors='none')
    axes[0, 0].set_title("Train: Actual vs Predicted for " + target_name)
    axes[0, 0].set_xlabel("actual " + target_name + " [a.u./time]")
    axes[0, 0].set_ylabel("predicted " + target_name + " [a.u./time]")
    axes[0, 0].grid(True, linestyle=':', alpha=0.4)
    res_tr = y_tr - y_pr
    axes[0, 1].scatter(y_pr, res_tr, s=5, alpha=0.4, color='tab:orange', edgecolors='none')
    axes[0, 1].set_title("Train: Residuals vs Predicted for " + target_name)
    axes[0, 1].set_xlabel("predicted " + target_name + " [a.u./time]")
    axes[0, 1].set_ylabel("residuals [a.u./time]")
    axes[0, 1].grid(True, linestyle=':', alpha=0.4)
    axes[1, 0].scatter(y_te, y_pe, s=5, alpha=0.4, color='tab:green', edgecolors='none')
    axes[1, 0].set_title("Test: Actual vs Predicted for " + target_name)
    axes[1, 0].set_xlabel("actual " + target_name + " [a.u./time]")
    axes[1, 0].set_ylabel("predicted " + target_name + " [a.u./time]")
    axes[1, 0].grid(True, linestyle=':', alpha=0.4)
    res_te = y_te - y_pe
    axes[1, 1].scatter(y_pe, res_te, s=5, alpha=0.4, color='tab:red', edgecolors='none')
    axes[1, 1].set_title("Test: Residuals vs Predicted for " + target_name)
    axes[1, 1].set_xlabel("predicted " + target_name + " [a.u./time]")
    axes[1, 1].set_ylabel("residuals [a.u./time]")
    axes[1, 1].grid(True, linestyle=':', alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)

def central_first_at_point(a, i, j, k, axis, dx):
    nx, ny, nz = a.shape
    if axis == 0:
        ip = (i + 1) % nx
        im = (i - 1) % nx
        val = (a[ip, j, k] - a[im, j, k]) / (2.0 * dx)
    elif axis == 1:
        jp = (j + 1) % ny
        jm = (j - 1) % ny
        val = (a[i, jp, k] - a[i, jm, k]) / (2.0 * dx)
    else:
        kp = (k + 1) % nz
        km = (k - 1) % nz
        val = (a[i, j, kp] - a[i, j, km]) / (2.0 * dx)
    return float(val)

def central_second_at_point(a, i, j, k, axis, dx):
    nx, ny, nz = a.shape
    if axis == 0:
        ip = (i + 1) % nx
        im = (i - 1) % nx
        val = (a[ip, j, k] - 2.0 * a[i, j, k] + a[im, j, k]) / (dx * dx)
    elif axis == 1:
        jp = (j + 1) % ny
        jm = (j - 1) % ny
        val = (a[i, jp, k] - 2.0 * a[i, j, k] + a[i, jm, k]) / (dx * dx)
    else:
        kp = (k + 1) % nz
        km = (k - 1) % nz
        val = (a[i, j, kp] - 2.0 * a[i, j, k] + a[i, j, km]) / (dx * dx)
    return float(val)

def build_features_for_points_time(system_mmap, t_actual, points, dx):
    vx_t = system_mmap[t_actual, 0]
    vy_t = system_mmap[t_actual, 1]
    vz_t = system_mmap[t_actual, 2]
    rho_t = system_mmap[t_actual, 3]
    feats_all = []
    for (ix, iy, iz) in points:
        rho = float(rho_t[ix, iy, iz])
        vx = float(vx_t[ix, iy, iz])
        vy = float(vy_t[ix, iy, iz])
        vz = float(vz_t[ix, iy, iz])
        drho_dx = central_first_at_point(rho_t, ix, iy, iz, 0, dx)
        drho_dy = central_first_at_point(rho_t, ix, iy, iz, 1, dx)
        drho_dz = central_first_at_point(rho_t, ix, iy, iz, 2, dx)
        dvx_dx = central_first_at_point(vx_t, ix, iy, iz, 0, dx)
        dvx_dy = central_first_at_point(vx_t, ix, iy, iz, 1, dx)
        dvx_dz = central_first_at_point(vx_t, ix, iy, iz, 2, dx)
        dvy_dx = central_first_at_point(vy_t, ix, iy, iz, 0, dx)
        dvy_dy = central_first_at_point(vy_t, ix, iy, iz, 1, dx)
        dvy_dz = central_first_at_point(vy_t, ix, iy, iz, 2, dx)
        dvz_dx = central_first_at_point(vz_t, ix, iy, iz, 0, dx)
        dvz_dy = central_first_at_point(vz_t, ix, iy, iz, 1, dx)
        dvz_dz = central_first_at_point(vz_t, ix, iy, iz, 2, dx)
        vdot_grad_rho = vx * drho_dx + vy * drho_dy + vz * drho_dz
        vdot_grad_vx = vx * dvx_dx + vy * dvx_dy + vz * dvx_dz
        vdot_grad_vy = vx * dvy_dx + vy * dvy_dy + vz * dvy_dz
        vdot_grad_vz = vx * dvz_dx + vy * dvz_dy + vz * dvz_dz
        d2rho_dx2 = central_second_at_point(rho_t, ix, iy, iz, 0, dx)
        d2rho_dy2 = central_second_at_point(rho_t, ix, iy, iz, 1, dx)
        d2rho_dz2 = central_second_at_point(rho_t, ix, iy, iz, 2, dx)
        lap_rho = d2rho_dx2 + d2rho_dy2 + d2rho_dz2
        d2vx_dx2 = central_second_at_point(vx_t, ix, iy, iz, 0, dx)
        d2vx_dy2 = central_second_at_point(vx_t, ix, iy, iz, 1, dx)
        d2vx_dz2 = central_second_at_point(vx_t, ix, iy, iz, 2, dx)
        lap_vx = d2vx_dx2 + d2vx_dy2 + d2vx_dz2
        d2vy_dx2 = central_second_at_point(vy_t, ix, iy, iz, 0, dx)
        d2vy_dy2 = central_second_at_point(vy_t, ix, iy, iz, 1, dx)
        d2vy_dz2 = central_second_at_point(vy_t, ix, iy, iz, 2, dx)
        lap_vy = d2vy_dx2 + d2vy_dy2 + d2vy_dz2
        d2vz_dx2 = central_second_at_point(vz_t, ix, iy, iz, 0, dx)
        d2vz_dy2 = central_second_at_point(vz_t, ix, iy, iz, 1, dx)
        d2vz_dz2 = central_second_at_point(vz_t, ix, iy, iz, 2, dx)
        lap_vz = d2vz_dx2 + d2vz_dy2 + d2vz_dz2
        div_v = dvx_dx + dvy_dy + dvz_dz
        curl_x = dvz_dy - dvy_dz
        curl_y = dvx_dz - dvz_dx
        curl_z = dvy_dx - dvx_dy
        feats = [rho, vx, vy, vz, rho * rho, vx * vx, vy * vy, vz * vz, rho * vx, rho * vy, rho * vz, vx * vy, vx * vz, vy * vz, drho_dx, drho_dy, drho_dz, dvx_dx, dvx_dy, dvx_dz, dvy_dx, dvy_dy, dvy_dz, dvz_dx, dvz_dy, dvz_dz, vdot_grad_rho, vdot_grad_vx, vdot_grad_vy, vdot_grad_vz, lap_rho, lap_vx, lap_vy, lap_vz, rho * lap_rho, rho * lap_vx, rho * lap_vy, rho * lap_vz, div_v, rho * div_v, curl_x, curl_y, curl_z]
        feats_all.append(feats)
    return np.array(feats_all, dtype=np.float64)

def compute_temporal_derivatives_at_points(system_mmap, points, dt):
    T = system_mmap.shape[0]
    n_valid = T - 2
    n_points = len(points)
    out = {"drho_dt": np.zeros((n_valid, n_points), dtype=np.float64), "dvx_dt": np.zeros((n_valid, n_points), dtype=np.float64), "dvy_dt": np.zeros((n_valid, n_points), dtype=np.float64), "dvz_dt": np.zeros((n_valid, n_points), dtype=np.float64)}
    for t_valid in range(n_valid):
        t_minus = t_valid
        t_plus = t_valid + 2
        for pidx, (ix, iy, iz) in enumerate(points):
            rho_m = float(system_mmap[t_minus, 3, ix, iy, iz])
            rho_p = float(system_mmap[t_plus, 3, ix, iy, iz])
            vx_m = float(system_mmap[t_minus, 0, ix, iy, iz])
            vx_p = float(system_mmap[t_plus, 0, ix, iy, iz])
            vy_m = float(system_mmap[t_minus, 1, ix, iy, iz])
            vy_p = float(system_mmap[t_plus, 1, ix, iy, iz])
            vz_m = float(system_mmap[t_minus, 2, ix, iy, iz])
            vz_p = float(system_mmap[t_plus, 2, ix, iy, iz])
            out["drho_dt"][t_valid, pidx] = (rho_p - rho_m) / (2.0 * dt)
            out["dvx_dt"][t_valid, pidx] = (vx_p - vx_m) / (2.0 * dt)
            out["dvy_dt"][t_valid, pidx] = (vy_p - vy_m) / (2.0 * dt)
            out["dvz_dt"][t_valid, pidx] = (vz_p - vz_m) / (2.0 * dt)
    return out

def plot_time_series_points(times, actual_series, predicted_series, points, target_name, out_path):
    rcParams['text.usetex'] = False
    n_points = actual_series.shape[1]
    fig, axes = plt.subplots(n_points, 1, figsize=(10, 6), sharex=True)
    if n_points == 1:
        axes = [axes]
    for idx in range(n_points):
        ax = axes[idx]
        ax.plot(times, actual_series[:, idx], marker='o', linewidth=1.5, color='tab:blue', label='actual')
        ax.plot(times, predicted_series[:, idx], marker='s', linewidth=1.5, color='tab:orange', label='predicted')
        p = points[idx]
        ax.set_title(target_name + " at point (" + str(p[0]) + ", " + str(p[1]) + ", " + str(p[2]) + ")")
        ax.set_ylabel(target_name + " [a.u./time]")
        ax.grid(True, linestyle=':', alpha=0.4)
        ax.legend(loc='best')
    axes[-1].set_xlabel("time index [a.u.]")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)

def standardize_features(X, mean, scale):
    return (X - mean) / scale

if __name__ == '__main__':
    data_dir = "data/"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    step3_npz_path = load_latest_by_prefix(data_dir, "step3_feature_data_")
    step4_models_pkl = load_latest_by_prefix(data_dir, "step4_models_")
    d3 = np.load(step3_npz_path, allow_pickle=True)
    feature_names = d3["feature_names"].astype("U")
    X_train = d3["X_train"].astype(np.float32, copy=False)
    X_test = d3["X_test"].astype(np.float32, copy=False)
    y_rho_train = d3["y_rho_train"].astype(np.float32, copy=False)
    y_rho_test = d3["y_rho_test"].astype(np.float32, copy=False)
    y_vx_train = d3["y_vx_train"].astype(np.float32, copy=False)
    y_vx_test = d3["y_vx_test"].astype(np.float32, copy=False)
    y_vy_train = d3["y_vy_train"].astype(np.float32, copy=False)
    y_vy_test = d3["y_vy_test"].astype(np.float32, copy=False)
    y_vz_train = d3["y_vz_train"].astype(np.float32, copy=False)
    y_vz_test = d3["y_vz_test"].astype(np.float32, copy=False)
    scaler_mean = d3["scaler_mean"].astype(np.float64, copy=False)
    scaler_scale = d3["scaler_scale"].astype(np.float64, copy=False)
    with open(step4_models_pkl, "rb") as f:
        payload = pickle.load(f)
    models = payload["models"]
    alphas = {}
    for k in models:
        try:
            alphas[k] = float(models[k].alpha_)
        except Exception:
            alphas[k] = np.nan
    preds = {}
    metrics = {}
    preds["drho_dt_train"] = models["drho_dt"].predict(X_train)
    preds["drho_dt_test"] = models["drho_dt"].predict(X_test)
    metrics["drho_dt"] = evaluate_predictions(y_rho_train, preds["drho_dt_train"], y_rho_test, preds["drho_dt_test"])
    preds["dvx_dt_train"] = models["dvx_dt"].predict(X_train)
    preds["dvx_dt_test"] = models["dvx_dt"].predict(X_test)
    metrics["dvx_dt"] = evaluate_predictions(y_vx_train, preds["dvx_dt_train"], y_vx_test, preds["dvx_dt_test"])
    preds["dvy_dt_train"] = models["dvy_dt"].predict(X_train)
    preds["dvy_dt_test"] = models["dvy_dt"].predict(X_test)
    metrics["dvy_dt"] = evaluate_predictions(y_vy_train, preds["dvy_dt_train"], y_vy_test, preds["dvy_dt_test"])
    preds["dvz_dt_train"] = models["dvz_dt"].predict(X_train)
    preds["dvz_dt_test"] = models["dvz_dt"].predict(X_test)
    metrics["dvz_dt"] = evaluate_predictions(y_vz_train, preds["dvz_dt_train"], y_vz_test, preds["dvz_dt_test"])
    print_metrics(metrics, alphas)
    scatter_paths = []
    p1 = os.path.join(data_dir, "scatter_residuals_drho_dt_1_" + timestamp + ".png")
    plot_scatter_residuals(y_rho_train, preds["drho_dt_train"], y_rho_test, preds["drho_dt_test"], "drho_dt", p1)
    scatter_paths.append(p1)
    p2 = os.path.join(data_dir, "scatter_residuals_dvx_dt_2_" + timestamp + ".png")
    plot_scatter_residuals(y_vx_train, preds["dvx_dt_train"], y_vx_test, preds["dvx_dt_test"], "dvx_dt", p2)
    scatter_paths.append(p2)
    p3 = os.path.join(data_dir, "scatter_residuals_dvy_dt_3_" + timestamp + ".png")
    plot_scatter_residuals(y_vy_train, preds["dvy_dt_train"], y_vy_test, preds["dvy_dt_test"], "dvy_dt", p3)
    scatter_paths.append(p3)
    p4 = os.path.join(data_dir, "scatter_residuals_dvz_dt_4_" + timestamp + ".png")
    plot_scatter_residuals(y_vz_train, preds["dvz_dt_train"], y_vz_test, preds["dvz_dt_test"], "dvz_dt", p4)
    scatter_paths.append(p4)
    for pp in scatter_paths:
        print(pp)
    data_input_path = "/Users/fvillaescusa/Library/CloudStorage/Dropbox/Denario/Arizona/data/system.npy"
    system = np.load(data_input_path, mmap_mode='r')
    dx = 1.0 / 128.0
    dt = 1.0
    points = [(64, 64, 64), (10, 10, 10)]
    T = system.shape[0]
    valid_times = np.arange(1, T - 1, dtype=np.int32)
    n_valid = valid_times.size
    actual_dt_series = compute_temporal_derivatives_at_points(system, points, dt)
    pred_series = {"drho_dt": np.zeros((n_valid, len(points)), dtype=np.float64), "dvx_dt": np.zeros((n_valid, len(points)), dtype=np.float64), "dvy_dt": np.zeros((n_valid, len(points)), dtype=np.float64), "dvz_dt": np.zeros((n_valid, len(points)), dtype=np.float64)}
    for idx_t, t_act in enumerate(valid_times):
        feats = build_features_for_points_time(system, int(t_act), points, dx)
        feats_scaled = standardize_features(feats, scaler_mean, scaler_scale)
        pred_series["drho_dt"][idx_t, :] = models["drho_dt"].predict(feats_scaled)
        pred_series["dvx_dt"][idx_t, :] = models["dvx_dt"].predict(feats_scaled)
        pred_series["dvy_dt"][idx_t, :] = models["dvy_dt"].predict(feats_scaled)
        pred_series["dvz_dt"][idx_t, :] = models["dvz_dt"].predict(feats_scaled)
    ts_paths = []
    ts1 = os.path.join(data_dir, "timeseries_drho_dt_5_" + timestamp + ".png")
    plot_time_series_points(valid_times, actual_dt_series["drho_dt"], pred_series["drho_dt"], points, "drho_dt", ts1)
    ts_paths.append(ts1)
    ts2 = os.path.join(data_dir, "timeseries_dvx_dt_6_" + timestamp + ".png")
    plot_time_series_points(valid_times, actual_dt_series["dvx_dt"], pred_series["dvx_dt"], points, "dvx_dt", ts2)
    ts_paths.append(ts2)
    ts3 = os.path.join(data_dir, "timeseries_dvy_dt_7_" + timestamp + ".png")
    plot_time_series_points(valid_times, actual_dt_series["dvy_dt"], pred_series["dvy_dt"], points, "dvy_dt", ts3)
    ts_paths.append(ts3)
    ts4 = os.path.join(data_dir, "timeseries_dvz_dt_8_" + timestamp + ".png")
    plot_time_series_points(valid_times, actual_dt_series["dvz_dt"], pred_series["dvz_dt"], points, "dvz_dt", ts4)
    ts_paths.append(ts4)
    for pp in ts_paths:
        print(pp)
    out_npz = os.path.join(data_dir, "step5_evaluation_predictions_" + timestamp + ".npz")
    np.savez_compressed(out_npz, feature_names=np.array(feature_names, dtype="U"), y_rho_train=y_rho_train, y_rho_test=y_rho_test, y_vx_train=y_vx_train, y_vx_test=y_vx_test, y_vy_train=y_vy_train, y_vy_test=y_vy_test, y_vz_train=y_vz_train, y_vz_test=y_vz_test, yhat_rho_train=preds["drho_dt_train"], yhat_rho_test=preds["drho_dt_test"], yhat_vx_train=preds["dvx_dt_train"], yhat_vx_test=preds["dvx_dt_test"], yhat_vy_train=preds["dvy_dt_train"], yhat_vy_test=preds["dvy_dt_test"], yhat_vz_train=preds["dvz_dt_train"], yhat_vz_test=preds["dvz_dt_test"], metrics_drho_dt=np.array([metrics["drho_dt"]["mse_train"], metrics["drho_dt"]["r2_train"], metrics["drho_dt"]["mse_test"], metrics["drho_dt"]["r2_test"]], dtype=np.float64), metrics_dvx_dt=np.array([metrics["dvx_dt"]["mse_train"], metrics["dvx_dt"]["r2_train"], metrics["dvx_dt"]["mse_test"], metrics["dvx_dt"]["r2_test"]], dtype=np.float64), metrics_dvy_dt=np.array([metrics["dvy_dt"]["mse_train"], metrics["dvy_dt"]["r2_train"], metrics["dvy_dt"]["mse_test"], metrics["dvy_dt"]["r2_test"]], dtype=np.float64), metrics_dvz_dt=np.array([metrics["dvz_dt"]["mse_train"], metrics["dvz_dt"]["r2_train"], metrics["dvz_dt"]["mse_test"], metrics["dvz_dt"]["r2_test"]], dtype=np.float64), alphas=np.array([alphas.get("drho_dt", np.nan), alphas.get("dvx_dt", np.nan), alphas.get("dvy_dt", np.nan), alphas.get("dvz_dt", np.nan)], dtype=np.float64), valid_times=valid_times.astype(np.int32), points=np.array(points, dtype=np.int32), actual_series_drho_dt=actual_dt_series["drho_dt"].astype(np.float64, copy=False), actual_series_dvx_dt=actual_dt_series["dvx_dt"].astype(np.float64, copy=False), actual_series_dvy_dt=actual_dt_series["dvy_dt"].astype(np.float64, copy=False), actual_series_dvz_dt=actual_dt_series["dvz_dt"].astype(np.float64, copy=False), predicted_series_drho_dt=pred_series["drho_dt"].astype(np.float64, copy=False), predicted_series_dvx_dt=pred_series["dvx_dt"].astype(np.float64, copy=False), predicted_series_dvy_dt=pred_series["dvy_dt"].astype(np.float64, copy=False), predicted_series_dvz_dt=pred_series["dvz_dt"].astype(np.float64, copy=False))
    print("Saved evaluation predictions and metrics to " + out_npz)