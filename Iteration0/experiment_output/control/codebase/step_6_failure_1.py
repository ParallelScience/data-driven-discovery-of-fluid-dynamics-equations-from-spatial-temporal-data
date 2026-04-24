# filename: codebase/step_6.py
import sys
import os
sys.path.insert(0, os.path.abspath("codebase"))
import numpy as np
import pickle
import matplotlib.pyplot as plt
from matplotlib import rcParams
from datetime import datetime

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

def get_feature_names_order():
    names = [
        "rho", "vx", "vy", "vz",
        "rho^2", "vx^2", "vy^2", "vz^2",
        "rho*vx", "rho*vy", "rho*vz", "vx*vy", "vx*vz", "vy*vz",
        "drho_dx", "drho_dy", "drho_dz",
        "dvx_dx", "dvx_dy", "dvx_dz",
        "dvy_dx", "dvy_dy", "dvy_dz",
        "dvz_dx", "dvz_dy", "dvz_dz",
        "v_dot_grad_rho", "(v_dot_grad)_vx", "(v_dot_grad)_vy", "(v_dot_grad)_vz",
        "lap_rho", "lap_vx", "lap_vy", "lap_vz",
        "rho*lap_rho", "rho*lap_vx", "rho*lap_vy", "rho*lap_vz",
        "div_v", "rho*div_v",
        "curl_x", "curl_y", "curl_z"
    ]
    return names

def build_plane_features(system_path, deriv_paths, t_index, z_index):
    data = np.load(system_path, mmap_mode='r')
    vx = data[t_index, 0, :, :, z_index].astype(np.float64, copy=False)
    vy = data[t_index, 1, :, :, z_index].astype(np.float64, copy=False)
    vz = data[t_index, 2, :, :, z_index].astype(np.float64, copy=False)
    rho = data[t_index, 3, :, :, z_index].astype(np.float64, copy=False)
    with np.load(deriv_paths["rho"]) as f:
        drho_dx = f["d_dx"][t_index, :, :, z_index].astype(np.float64, copy=False)
        drho_dy = f["d_dy"][t_index, :, :, z_index].astype(np.float64, copy=False)
        drho_dz = f["d_dz"][t_index, :, :, z_index].astype(np.float64, copy=False)
        lap_rho = f["laplacian"][t_index, :, :, z_index].astype(np.float64, copy=False)
    with np.load(deriv_paths["vx"]) as f:
        dvx_dx = f["d_dx"][t_index, :, :, z_index].astype(np.float64, copy=False)
        dvx_dy = f["d_dy"][t_index, :, :, z_index].astype(np.float64, copy=False)
        dvx_dz = f["d_dz"][t_index, :, :, z_index].astype(np.float64, copy=False)
        lap_vx = f["laplacian"][t_index, :, :, z_index].astype(np.float64, copy=False)
    with np.load(deriv_paths["vy"]) as f:
        dvy_dx = f["d_dx"][t_index, :, :, z_index].astype(np.float64, copy=False)
        dvy_dy = f["d_dy"][t_index, :, :, z_index].astype(np.float64, copy=False)
        dvy_dz = f["d_dz"][t_index, :, :, z_index].astype(np.float64, copy=False)
        lap_vy = f["laplacian"][t_index, :, :, z_index].astype(np.float64, copy=False)
    with np.load(deriv_paths["vz"]) as f:
        dvz_dx = f["d_dx"][t_index, :, :, z_index].astype(np.float64, copy=False)
        dvz_dy = f["d_dy"][t_index, :, :, z_index].astype(np.float64, copy=False)
        dvz_dz = f["d_dz"][t_index, :, :, z_index].astype(np.float64, copy=False)
        lap_vz = f["laplacian"][t_index, :, :, z_index].astype(np.float64, copy=False)
    with np.load(deriv_paths["divcurl"]) as f:
        div_v = f["divergence"][t_index, :, :, z_index].astype(np.float64, copy=False)
        curl_x = f["curl_x"][t_index, :, :, z_index].astype(np.float64, copy=False)
        curl_y = f["curl_y"][t_index, :, :, z_index].astype(np.float64, copy=False)
        curl_z = f["curl_z"][t_index, :, :, z_index].astype(np.float64, copy=False)
    vdot_grad_rho = vx * drho_dx + vy * drho_dy + vz * drho_dz
    vdot_grad_vx = vx * dvx_dx + vy * dvx_dy + vz * dvx_dz
    vdot_grad_vy = vx * dvy_dx + vy * dvy_dy + vz * dvy_dz
    vdot_grad_vz = vx * dvz_dx + vy * dvz_dy + vz * dvz_dz
    feats_list = []
    names = get_feature_names_order()
    feats_grid = {}
    feats_grid["rho"] = rho
    feats_grid["vx"] = vx
    feats_grid["vy"] = vy
    feats_grid["vz"] = vz
    feats_grid["rho^2"] = rho * rho
    feats_grid["vx^2"] = vx * vx
    feats_grid["vy^2"] = vy * vy
    feats_grid["vz^2"] = vz * vz
    feats_grid["rho*vx"] = rho * vx
    feats_grid["rho*vy"] = rho * vy
    feats_grid["rho*vz"] = rho * vz
    feats_grid["vx*vy"] = vx * vy
    feats_grid["vx*vz"] = vx * vz
    feats_grid["vy*vz"] = vy * vz
    feats_grid["drho_dx"] = drho_dx
    feats_grid["drho_dy"] = drho_dy
    feats_grid["drho_dz"] = drho_dz
    feats_grid["dvx_dx"] = dvx_dx
    feats_grid["dvx_dy"] = dvx_dy
    feats_grid["dvx_dz"] = dvx_dz
    feats_grid["dvy_dx"] = dvy_dx
    feats_grid["dvy_dy"] = dvy_dy
    feats_grid["dvy_dz"] = dvy_dz
    feats_grid["dvz_dx"] = dvz_dx
    feats_grid["dvz_dy"] = dvz_dy
    feats_grid["dvz_dz"] = dvz_dz
    feats_grid["v_dot_grad_rho"] = vdot_grad_rho
    feats_grid["(v_dot_grad)_vx"] = vdot_grad_vx
    feats_grid["(v_dot_grad)_vy"] = vdot_grad_vy
    feats_grid["(v_dot_grad)_vz"] = vdot_grad_vz
    feats_grid["lap_rho"] = lap_rho
    feats_grid["lap_vx"] = lap_vx
    feats_grid["lap_vy"] = lap_vy
    feats_grid["lap_vz"] = lap_vz
    feats_grid["rho*lap_rho"] = rho * lap_rho
    feats_grid["rho*lap_vx"] = rho * lap_vx
    feats_grid["rho*lap_vy"] = rho * lap_vy
    feats_grid["rho*lap_vz"] = rho * lap_vz
    feats_grid["div_v"] = div_v
    feats_grid["rho*div_v"] = rho * div_v
    feats_grid["curl_x"] = curl_x
    feats_grid["curl_y"] = curl_y
    feats_grid["curl_z"] = curl_z
    for nm in names:
        feats_list.append(feats_grid[nm])
    Nx, Ny = rho.shape
    X_plane = np.stack([a.reshape(-1) for a in feats_list], axis=1)
    return X_plane, (Nx, Ny), feats_grid

def standardize_features(X, mean, scale):
    return (X - mean) / scale

def percentile_limits(arrays, pmin=2.0, pmax=98.0):
    concat = np.concatenate([a.ravel() for a in arrays])
    vmin = np.percentile(concat, pmin)
    vmax = np.percentile(concat, pmax)
    if vmin == vmax:
        vmax = vmin + 1e-12
    return float(vmin), float(vmax)

def predict_plane_and_contributions(model, X_scaled, plane_shape, feature_names, threshold=1e-12):
    coef = np.array(model.coef_, dtype=np.float64, copy=False)
    intercept = float(model.intercept_)
    y_pred = intercept + np.dot(X_scaled, coef)
    Nx, Ny = plane_shape
    y_pred_map = y_pred.reshape(Nx, Ny)
    contrib_maps = {}
    contrib_maps["intercept"] = np.full((Nx, Ny), intercept, dtype=np.float64)
    nz_idx = np.where(np.abs(coef) > threshold)[0]
    nonzero_info = []
    for j in nz_idx:
        term_map = (coef[j] * X_scaled[:, j]).reshape(Nx, Ny)
        contrib_maps[feature_names[j]] = term_map
        nonzero_info.append((feature_names[j], float(coef[j])))
    return y_pred_map, contrib_maps, nonzero_info

def plot_actual_vs_predicted(actual_map, pred_map, target_name, L, out_path):
    rcParams['text.usetex'] = False
    extent = [0.0, L, 0.0, L]
    vmin, vmax = percentile_limits([actual_map, pred_map])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    im0 = axes[0].imshow(actual_map.T, origin='lower', extent=extent, vmin=vmin, vmax=vmax, aspect='equal')
    axes[0].set_title("Actual " + target_name + " at t=5, z=0.5 L")
    axes[0].set_xlabel("x [a.u.]")
    axes[0].set_ylabel("y [a.u.]")
    axes[0].grid(True, linestyle=':', alpha=0.4)
    c0 = fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    c0.set_label(target_name + " [a.u./time]")
    im1 = axes[1].imshow(pred_map.T, origin='lower', extent=extent, vmin=vmin, vmax=vmax, aspect='equal')
    axes[1].set_title("Predicted " + target_name + " at t=5, z=0.5 L")
    axes[1].set_xlabel("x [a.u.]")
    axes[1].set_ylabel("y [a.u.]")
    axes[1].grid(True, linestyle=':', alpha=0.4)
    c1 = fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    c1.set_label(target_name + " [a.u./time]")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)

def plot_term_contributions(contrib_maps, nonzero_terms, target_name, L, out_path):
    rcParams['text.usetex'] = False
    terms_to_plot = [("intercept", 1.0)] + nonzero_terms
    n_terms = len(terms_to_plot)
    cols = int(np.ceil(np.sqrt(n_terms)))
    rows = int(np.ceil(float(n_terms) / float(cols)))
    fig_w = 3.0 * cols
    fig_h = 3.0 * rows
    fig, axes = plt.subplots(rows, cols, figsize=(fig_w, fig_h))
    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1 or cols == 1:
        axes = np.atleast_2d(axes)
    extent = [0.0, L, 0.0, L]
    for idx in range(rows * cols):
        r = idx // cols
        c = idx % cols
        ax = axes[r, c]
        if idx < n_terms:
            name, coef = terms_to_plot[idx]
            arr = contrib_maps[name]
            vmin, vmax = percentile_limits([arr])
            im = ax.imshow(arr.T, origin='lower', extent=extent, vmin=vmin, vmax=vmax, aspect='equal')
            if name == "intercept":
                ttl = "intercept"
            else:
                ttl = name + " (coef=" + str(coef) + ")"
            ax.set_title(ttl, fontsize=9)
            ax.set_xlabel("x [a.u.]")
            ax.set_ylabel("y [a.u.]")
            ax.grid(True, linestyle=':', alpha=0.4)
        else:
            ax.axis("off")
    plt.suptitle("Per-term contributions for " + target_name + " at t=5, z=0.5 L", y=0.995)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)

def print_nonzero_coefficients_summary(models, feature_names, threshold=1e-12):
    targets = ["drho_dt", "dvx_dt", "dvy_dt", "dvz_dt"]
    for tgt in targets:
        model = models[tgt]
        coef = np.array(model.coef_, dtype=np.float64, copy=False)
        intercept = float(model.intercept_)
        nz = np.where(np.abs(coef) > threshold)[0]
        print("Equation summary for " + tgt + ":")
        print("  Intercept: " + str(intercept))
        print("  Non-zero terms: " + str(nz.size))
        if nz.size > 0:
            for j in nz:
                print("    " + feature_names[j] + " : " + str(float(coef[j])))

if __name__ == '__main__':
    data_dir = "data/"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    L = 1.0
    z_index = 64
    t_index = 5
    t_valid = t_index - 1
    system_path = "/Users/fvillaescusa/Library/CloudStorage/Dropbox/Denario/Arizona/data/system.npy"
    deriv_paths = {
        "rho": os.path.join(data_dir, "density_spatial_derivatives_step2.npz"),
        "vx": os.path.join(data_dir, "velocity_x_spatial_derivatives_step2.npz"),
        "vy": os.path.join(data_dir, "velocity_y_spatial_derivatives_step2.npz"),
        "vz": os.path.join(data_dir, "velocity_z_spatial_derivatives_step2.npz"),
        "divcurl": os.path.join(data_dir, "velocity_divergence_curl_step2.npz"),
    }
    step3_npz_path = load_latest_by_prefix(data_dir, "step3_feature_data_")
    step4_models_pkl = load_latest_by_prefix(data_dir, "step4_models_")
    d3 = np.load(step3_npz_path, allow_pickle=True)
    feature_names = d3["feature_names"].astype("U")
    scaler_mean = d3["scaler_mean"].astype(np.float64, copy=False)
    scaler_scale = d3["scaler_scale"].astype(np.float64, copy=False)
    with open(step4_models_pkl, "rb") as f:
        payload = pickle.load(f)
    models = payload["models"]
    print_nonzero_coefficients_summary(models, feature_names, threshold=1e-12)
    X_plane, plane_shape, feats_grid = build_plane_features(system_path, deriv_paths, t_index, z_index)
    X_plane_scaled = standardize_features(X_plane, scaler_mean, scaler_scale)
    temp_derivs_path = os.path.join(data_dir, "temporal_derivatives_step2.npz")
    with np.load(temp_derivs_path) as ftd:
        drho_dt_plane = ftd["drho_dt"][t_valid, :, :, z_index].astype(np.float64, copy=False)
        dvx_dt_plane = ftd["dvx_dt"][t_valid, :, :, z_index].astype(np.float64, copy=False)
        dvy_dt_plane = ftd["dvy_dt"][t_valid, :, :, z_index].astype(np.float64, copy=False)
        dvz_dt_plane = ftd["dvz_dt"][t_valid, :, :, z_index].astype(np.float64, copy=False)
    preds = {}
    contribs = {}
    nonzero_lists = {}
    for tgt in ["drho_dt", "dvx_dt", "dvy_dt", "dvz_dt"]:
        y_pred_map, contrib_maps, nonzero_info = predict_plane_and_contributions(models[tgt], X_plane_scaled, plane_shape, feature_names, threshold=1e-12)
        preds[tgt] = y_pred_map
        contribs[tgt] = contrib_maps
        nonzero_lists[tgt] = nonzero_info
    out1 = os.path.join(data_dir, "spatial_fit_drho_dt_1_" + timestamp + ".png")
    plot_actual_vs_predicted(drho_dt_plane, preds["drho_dt"], "drho_dt", L, out1)
    print(out1)
    out2 = os.path.join(data_dir, "spatial_fit_dvx_dt_2_" + timestamp + ".png")
    plot_actual_vs_predicted(dvx_dt_plane, preds["dvx_dt"], "dvx_dt", L, out2)
    print(out2)
    out3 = os.path.join(data_dir, "spatial_fit_dvy_dt_3_" + timestamp + ".png")
    plot_actual_vs_predicted(dvy_dt_plane, preds["dvy_dt"], "dvy_dt", L, out3)
    print(out3)
    out4 = os.path.join(data_dir, "spatial_fit_dvz_dt_4_" + timestamp + ".png")
    plot_actual_vs_predicted(dvz_dt_plane, preds["dvz_dt"], "dvz_dt", L, out4)
    print(out4)
    out5 = os.path.join(data_dir, "term_contrib_drho_dt_5_" + timestamp + ".png")
    plot_term_contributions(contribs["drho_dt"], nonzero_lists["drho_dt"], "drho_dt", L, out5)
    print(out5)
    out6 = os.path.join(data_dir, "term_contrib_dvx_dt_6_" + timestamp + ".png")
    plot_term_contributions(contribs["dvx_dt"], nonzero_lists["dvx_dt"], "dvx_dt", L, out6)
    print(out6)
    out7 = os.path.join(data_dir, "term_contrib_dvy_dt_7_" + timestamp + ".png")
    plot_term_contributions(contribs["dvy_dt"], nonzero_lists["dvy_dt"], "dvy_dt", L, out7)
    print(out7)
    out8 = os.path.join(data_dir, "term_contrib_dvz_dt_8_" + timestamp + ".png")
    plot_term_contributions(contribs["dvz_dt"], nonzero_lists["dvz_dt"], "dvz_dt", L, out8)
    print(out8)