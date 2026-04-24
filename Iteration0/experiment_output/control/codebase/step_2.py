# filename: codebase/step_2.py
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

def first_derivative_central_periodic(a, axis, dx):
    return (np.roll(a, -1, axis=axis) - np.roll(a, 1, axis=axis)) / (2.0 * dx)

def second_derivative_central_periodic(a, axis, dx):
    return (np.roll(a, -1, axis=axis) - 2.0 * a + np.roll(a, 1, axis=axis)) / (dx * dx)

def compute_spatial_derivatives_for_variable(var_array, dx):
    d_dx = first_derivative_central_periodic(var_array, axis=1, dx=dx)
    d_dy = first_derivative_central_periodic(var_array, axis=2, dx=dx)
    d_dz = first_derivative_central_periodic(var_array, axis=3, dx=dx)
    d2_dx2 = second_derivative_central_periodic(var_array, axis=1, dx=dx)
    d2_dy2 = second_derivative_central_periodic(var_array, axis=2, dx=dx)
    d2_dz2 = second_derivative_central_periodic(var_array, axis=3, dx=dx)
    lap = d2_dx2 + d2_dy2 + d2_dz2
    derivs = {
        "d_dx": d_dx.astype(np.float32),
        "d_dy": d_dy.astype(np.float32),
        "d_dz": d_dz.astype(np.float32),
        "d2_dx2": d2_dx2.astype(np.float32),
        "d2_dy2": d2_dy2.astype(np.float32),
        "d2_dz2": d2_dz2.astype(np.float32),
        "laplacian": lap.astype(np.float32),
    }
    return derivs

def compute_divergence_and_curl(vx, vy, vz, dx):
    dvx_dx = first_derivative_central_periodic(vx, axis=1, dx=dx)
    dvy_dy = first_derivative_central_periodic(vy, axis=2, dx=dx)
    dvz_dz = first_derivative_central_periodic(vz, axis=3, dx=dx)
    divergence = (dvx_dx + dvy_dy + dvz_dz).astype(np.float32)
    dvz_dy = first_derivative_central_periodic(vz, axis=2, dx=dx)
    dvy_dz = first_derivative_central_periodic(vy, axis=3, dx=dx)
    dvx_dz = first_derivative_central_periodic(vx, axis=3, dx=dx)
    dvz_dx = first_derivative_central_periodic(vz, axis=1, dx=dx)
    dvy_dx = first_derivative_central_periodic(vy, axis=1, dx=dx)
    dvx_dy = first_derivative_central_periodic(vx, axis=2, dx=dx)
    curl_x = (dvz_dy - dvy_dz).astype(np.float32)
    curl_y = (dvx_dz - dvz_dx).astype(np.float32)
    curl_z = (dvy_dx - dvx_dy).astype(np.float32)
    return {
        "divergence": divergence,
        "curl_x": curl_x,
        "curl_y": curl_y,
        "curl_z": curl_z,
    }

def temporal_derivative_central(a, dt):
    return (a[2:] - a[:-2]) / (2.0 * dt)

def percentile_limits(arrays, pmin=2.0, pmax=98.0):
    concat = np.concatenate([np.ravel(a) for a in arrays])
    vmin = np.percentile(concat, pmin)
    vmax = np.percentile(concat, pmax)
    if vmin == vmax:
        vmax = vmin + 1e-12
    return vmin, vmax

def plot_rho_dx_xy_slice(drho_dx, t_index, z_index, L, out_path):
    rcParams['text.usetex'] = False
    slice_xy = drho_dx[t_index, :, :, z_index]
    vmin, vmax = percentile_limits([slice_xy])
    fig, ax = plt.subplots(1, 1, figsize=(7, 6))
    extent = [0.0, L, 0.0, L]
    im = ax.imshow(slice_xy.T, origin='lower', extent=extent, vmin=vmin, vmax=vmax, aspect='equal')
    ax.set_title("d(rho)/dx at t=" + str(t_index) + ", z-index=" + str(z_index))
    ax.set_xlabel("x position [a.u.]")
    ax.set_ylabel("y position [a.u.]")
    ax.grid(True, linestyle=':', alpha=0.4)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("d(rho)/dx [a.u./length]")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)

def plot_center_timeseries(rho, drho_dt, center_idx, dt, out_path):
    rcParams['text.usetex'] = False
    ix, iy, iz = center_idx
    T = rho.shape[0]
    times_full = np.arange(T)
    times_dt = np.arange(1, T - 1)
    y_rho = rho[:, ix, iy, iz]
    y_drho_dt = drho_dt[:, ix, iy, iz]
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=False)
    axes[0].plot(times_full, y_rho, marker='o', linewidth=1.5, color='tab:blue')
    axes[0].set_title("Density at point (" + str(ix) + ", " + str(iy) + ", " + str(iz) + ")")
    axes[0].set_ylabel("density [a.u.]")
    axes[0].grid(True, linestyle=':', alpha=0.4)
    axes[1].plot(times_dt, y_drho_dt, marker='s', linewidth=1.5, color='tab:orange')
    axes[1].set_title("Temporal derivative d(rho)/dt at point (" + str(ix) + ", " + str(iy) + ", " + str(iz) + ")")
    axes[1].set_xlabel("time index [a.u.]")
    axes[1].set_ylabel("d(rho)/dt [a.u./time]")
    axes[1].grid(True, linestyle=':', alpha=0.4)
    for ax in axes:
        for tick in ax.get_xticklabels():
            tick.set_rotation(0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)

if __name__ == '__main__':
    data_input_path = "/Users/fvillaescusa/Library/CloudStorage/Dropbox/Denario/Arizona/data/system.npy"
    data_dir = "data/"
    L = 1.0
    N = 128
    dx = 1.0 / float(N)
    dt = 1.0
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    try:
        data = load_system_data(data_input_path)
    except Exception as e:
        print("Error loading data: " + str(e))
        sys.exit(1)
    T, V, Nx, Ny, Nz = data.shape
    var_index_map = {"velocity_x": 0, "velocity_y": 1, "velocity_z": 2, "density": 3}
    vx = data[:, var_index_map["velocity_x"], :, :, :].astype(np.float32, copy=False)
    vy = data[:, var_index_map["velocity_y"], :, :, :].astype(np.float32, copy=False)
    vz = data[:, var_index_map["velocity_z"], :, :, :].astype(np.float32, copy=False)
    rho = data[:, var_index_map["density"], :, :, :].astype(np.float32, copy=False)
    deriv_out_vx = os.path.join(data_dir, "velocity_x_spatial_derivatives_step2.npz")
    derivs_vx = compute_spatial_derivatives_for_variable(vx, dx)
    np.savez_compressed(deriv_out_vx, d_dx=derivs_vx["d_dx"], d_dy=derivs_vx["d_dy"], d_dz=derivs_vx["d_dz"], d2_dx2=derivs_vx["d2_dx2"], d2_dy2=derivs_vx["d2_dy2"], d2_dz2=derivs_vx["d2_dz2"], laplacian=derivs_vx["laplacian"])
    deriv_out_vy = os.path.join(data_dir, "velocity_y_spatial_derivatives_step2.npz")
    derivs_vy = compute_spatial_derivatives_for_variable(vy, dx)
    np.savez_compressed(deriv_out_vy, d_dx=derivs_vy["d_dx"], d_dy=derivs_vy["d_dy"], d_dz=derivs_vy["d_dz"], d2_dx2=derivs_vy["d2_dx2"], d2_dy2=derivs_vy["d2_dy2"], d2_dz2=derivs_vy["d2_dz2"], laplacian=derivs_vy["laplacian"])
    deriv_out_vz = os.path.join(data_dir, "velocity_z_spatial_derivatives_step2.npz")
    derivs_vz = compute_spatial_derivatives_for_variable(vz, dx)
    np.savez_compressed(deriv_out_vz, d_dx=derivs_vz["d_dx"], d_dy=derivs_vz["d_dy"], d_dz=derivs_vz["d_dz"], d2_dx2=derivs_vz["d2_dx2"], d2_dy2=derivs_vz["d2_dy2"], d2_dz2=derivs_vz["d2_dz2"], laplacian=derivs_vz["laplacian"])
    deriv_out_rho = os.path.join(data_dir, "density_spatial_derivatives_step2.npz")
    derivs_rho = compute_spatial_derivatives_for_variable(rho, dx)
    np.savez_compressed(deriv_out_rho, d_dx=derivs_rho["d_dx"], d_dy=derivs_rho["d_dy"], d_dz=derivs_rho["d_dz"], d2_dx2=derivs_rho["d2_dx2"], d2_dy2=derivs_rho["d2_dy2"], d2_dz2=derivs_rho["d2_dz2"], laplacian=derivs_rho["laplacian"])
    vel_divcurl_out = os.path.join(data_dir, "velocity_divergence_curl_step2.npz")
    divcurl = compute_divergence_and_curl(vx, vy, vz, dx)
    np.savez_compressed(vel_divcurl_out, divergence=divcurl["divergence"], curl_x=divcurl["curl_x"], curl_y=divcurl["curl_y"], curl_z=divcurl["curl_z"])
    temp_derivs_out = os.path.join(data_dir, "temporal_derivatives_step2.npz")
    drho_dt = temporal_derivative_central(rho, dt).astype(np.float32)
    dvx_dt = temporal_derivative_central(vx, dt).astype(np.float32)
    dvy_dt = temporal_derivative_central(vy, dt).astype(np.float32)
    dvz_dt = temporal_derivative_central(vz, dt).astype(np.float32)
    np.savez_compressed(temp_derivs_out, drho_dt=drho_dt, dvx_dt=dvx_dt, dvy_dt=dvy_dt, dvz_dt=dvz_dt)
    t_plot = 5
    z_index = 64
    rho_dx_plot_path = os.path.join(data_dir, "rho_dx_xy_1_" + timestamp + ".png")
    plot_rho_dx_xy_slice(derivs_rho["d_dx"], t_plot, z_index, L, rho_dx_plot_path)
    center_idx = (64, 64, 64)
    rho_timeseries_path = os.path.join(data_dir, "rho_timeseries_center_2_" + timestamp + ".png")
    plot_center_timeseries(rho, drho_dt, center_idx, dt, rho_timeseries_path)
    print("Analysis complete. Plots saved to data/.")