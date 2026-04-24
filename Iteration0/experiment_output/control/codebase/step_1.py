# filename: codebase/step_1.py
import sys
import os
sys.path.insert(0, os.path.abspath("codebase"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from datetime import datetime
import os
import sys

def load_system_data(file_path):
    data = np.load(file_path)
    expected_shape = (10, 4, 128, 128, 128)
    if data.shape != expected_shape:
        raise ValueError("Data shape mismatch. Expected " + str(expected_shape) + " but got " + str(data.shape))
    return data

def compute_spatial_stats(data):
    means = np.mean(data, axis=(2, 3, 4))
    stds = np.std(data, axis=(2, 3, 4))
    return means, stds

def percentile_limits(arrays, pmin=2.0, pmax=98.0):
    concat = np.concatenate([a.ravel() for a in arrays])
    vmin = np.percentile(concat, pmin)
    vmax = np.percentile(concat, pmax)
    if vmin == vmax:
        vmax = vmin + 1e-12
    return vmin, vmax

def plot_heatmaps_xy(vx, rho, z_index, times, L, out_path):
    rcParams['text.usetex'] = False
    t0, t1 = times
    rho_t0_xy = rho[t0, :, :, z_index]
    rho_t1_xy = rho[t1, :, :, z_index]
    vx_t0_xy = vx[t0, :, :, z_index]
    vx_t1_xy = vx[t1, :, :, z_index]
    vmin_rho, vmax_rho = percentile_limits([rho_t0_xy, rho_t1_xy])
    vmin_vx, vmax_vx = percentile_limits([vx_t0_xy, vx_t1_xy])
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    extent = [0.0, L, 0.0, L]
    im0 = axes[0, 0].imshow(rho_t0_xy.T, origin='lower', extent=extent, vmin=vmin_rho, vmax=vmax_rho, aspect='equal')
    axes[0, 0].set_title("Density at t=" + str(t0) + ", z=" + str(float(z_index) / 128.0))
    axes[0, 0].set_xlabel("x position [a.u.]")
    axes[0, 0].set_ylabel("y position [a.u.]")
    axes[0, 0].grid(True, linestyle=':', alpha=0.4)
    c0 = fig.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.04)
    c0.set_label("density [a.u.]")
    im1 = axes[0, 1].imshow(rho_t1_xy.T, origin='lower', extent=extent, vmin=vmin_rho, vmax=vmax_rho, aspect='equal')
    axes[0, 1].set_title("Density at t=" + str(t1) + ", z=" + str(float(z_index) / 128.0))
    axes[0, 1].set_xlabel("x position [a.u.]")
    axes[0, 1].set_ylabel("y position [a.u.]")
    axes[0, 1].grid(True, linestyle=':', alpha=0.4)
    c1 = fig.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)
    c1.set_label("density [a.u.]")
    im2 = axes[1, 0].imshow(vx_t0_xy.T, origin='lower', extent=extent, vmin=vmin_vx, vmax=vmax_vx, aspect='equal')
    axes[1, 0].set_title("Velocity x at t=" + str(t0) + ", z=" + str(float(z_index) / 128.0))
    axes[1, 0].set_xlabel("x position [a.u.]")
    axes[1, 0].set_ylabel("y position [a.u.]")
    axes[1, 0].grid(True, linestyle=':', alpha=0.4)
    c2 = fig.colorbar(im2, ax=axes[1, 0], fraction=0.046, pad=0.04)
    c2.set_label("velocity x [a.u.]")
    im3 = axes[1, 1].imshow(vx_t1_xy.T, origin='lower', extent=extent, vmin=vmin_vx, vmax=vmax_vx, aspect='equal')
    axes[1, 1].set_title("Velocity x at t=" + str(t1) + ", z=" + str(float(z_index) / 128.0))
    axes[1, 1].set_xlabel("x position [a.u.]")
    axes[1, 1].set_ylabel("y position [a.u.]")
    axes[1, 1].grid(True, linestyle=':', alpha=0.4)
    c3 = fig.colorbar(im3, ax=axes[1, 1], fraction=0.046, pad=0.04)
    c3.set_label("velocity x [a.u.]")
    plt.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)

def plot_global_stats(times, means, stds, var_names, out_path):
    rcParams['text.usetex'] = False
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    markers = ['o', 's', '^', 'd']
    for i in range(4):
        axes[0].plot(times, means[:, i], marker=markers[i], linewidth=1.5, label=var_names[i])
    axes[0].set_ylabel("spatial mean [a.u.]")
    axes[0].set_title("Spatial Means Over Time")
    axes[0].grid(True, linestyle=':', alpha=0.4)
    axes[0].legend(loc='best')
    for i in range(4):
        axes[1].plot(times, stds[:, i], marker=markers[i], linewidth=1.5, label=var_names[i])
    axes[1].set_xlabel("time index [a.u.]")
    axes[1].set_ylabel("spatial std [a.u.]")
    axes[1].set_title("Spatial Standard Deviations Over Time")
    axes[1].grid(True, linestyle=':', alpha=0.4)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)

def freedman_diaconis_bins(x, max_bins=200, min_bins=20):
    x = x.ravel()
    x = x[np.isfinite(x)]
    n = x.size
    if n < 2:
        return min_bins
    q75, q25 = np.percentile(x, [75, 25])
    iqr = q75 - q25
    if iqr <= 0:
        return 50
    bin_width = 2.0 * iqr / np.power(n, 1.0 / 3.0)
    if bin_width <= 0:
        return 50
    data_range = np.max(x) - np.min(x)
    if data_range <= 0:
        return 50
    nbins = int(np.ceil(data_range / bin_width))
    if nbins < min_bins:
        nbins = min_bins
    if nbins > max_bins:
        nbins = max_bins
    return nbins

def plot_histograms_t0_t9(data, var_names, out_path, t0=0, t1=9):
    rcParams['text.usetex'] = False
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for j in range(4):
        x0 = data[t0, j].ravel()
        x1 = data[t1, j].ravel()
        bins0 = freedman_diaconis_bins(x0)
        bins1 = freedman_diaconis_bins(x1)
        ax0 = axes[0, j]
        ax0.hist(x0, bins=bins0, color='tab:blue', alpha=0.8)
        ax0.set_title(var_names[j] + " at t=" + str(t0))
        ax0.set_xlabel(var_names[j] + " [a.u.]")
        ax0.set_ylabel("count")
        ax0.grid(True, linestyle=':', alpha=0.4)
        ax1 = axes[1, j]
        ax1.hist(x1, bins=bins1, color='tab:orange', alpha=0.8)
        ax1.set_title(var_names[j] + " at t=" + str(t1))
        ax1.set_xlabel(var_names[j] + " [a.u.]")
        ax1.set_ylabel("count")
        ax1.grid(True, linestyle=':', alpha=0.4)
        for tick in ax0.get_xticklabels():
            tick.set_rotation(15)
        for tick in ax1.get_xticklabels():
            tick.set_rotation(15)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)

def save_stats_npz(means, stds, var_names, out_path):
    np.savez(out_path, means=means, stds=stds, variables=np.array(var_names, dtype='U'))

def print_stats_report(means, stds, var_names):
    np.set_printoptions(precision=6, suppress=False, linewidth=200, threshold=10000)
    T = means.shape[0]
    print("Global spatial statistics across the full 3D domain (128x128x128) by time slice:")
    print("Number of time slices: " + str(T))
    for i, name in enumerate(var_names):
        print("Variable: " + name)
        print("  Spatial means [a.u.] over time (t=0.." + str(T - 1) + "):")
        print("  " + str(means[:, i]))
        print("  Spatial standard deviations [a.u.] over time (t=0.." + str(T - 1) + "):")
        print("  " + str(stds[:, i]))

if __name__ == '__main__':
    data_input_path = "/Users/fvillaescusa/Library/CloudStorage/Dropbox/Denario/Arizona/data/system.npy"
    data_dir = "data/"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    try:
        data = load_system_data(data_input_path)
    except Exception as e:
        print("Error loading data: " + str(e))
        sys.exit(1)
    T, V, Nx, Ny, Nz = data.shape
    var_index_map = {"velocity_x": 0, "velocity_y": 1, "velocity_z": 2, "density": 3}
    var_names = ["velocity_x", "velocity_y", "velocity_z", "density"]
    print("Loaded data shape: " + str(data.shape))
    print("Variable index mapping:")
    for k in var_names:
        print("  " + k + " -> index " + str(var_index_map[k]))
    means, stds = compute_spatial_stats(data)
    print_stats_report(means, stds, var_names)
    vx = data[:, var_index_map["velocity_x"], :, :, :]
    rho = data[:, var_index_map["density"], :, :, :]
    L = 1.0
    z_index = 64
    times_to_plot = (0, 9)
    heatmap_path = os.path.join(data_dir, "heatmaps_xy_1_" + timestamp + ".png")
    plot_heatmaps_xy(vx, rho, z_index, times_to_plot, L, heatmap_path)
    print(heatmap_path)
    time_indices = np.arange(T)
    global_stats_path = os.path.join(data_dir, "global_stats_2_" + timestamp + ".png")
    plot_global_stats(time_indices, means, stds, var_names, global_stats_path)
    print(global_stats_path)
    histograms_path = os.path.join(data_dir, "histograms_3_" + timestamp + ".png")
    plot_histograms_t0_t9(data, var_names, histograms_path, t0=0, t1=9)
    print(histograms_path)
    stats_npz_path = os.path.join(data_dir, "global_stats_step1.npz")
    save_stats_npz(means, stds, var_names, stats_npz_path)
    print("Saved spatial statistics to " + stats_npz_path)