# filename: codebase/step_4.py
import sys
import os
sys.path.insert(0, os.path.abspath("codebase"))
import numpy as np
import os
import pickle
from datetime import datetime

def load_latest_step3_npz(data_dir):
    candidates = []
    for fn in os.listdir(data_dir):
        if fn.startswith("step3_feature_data_") and fn.endswith(".npz"):
            full = os.path.join(data_dir, fn)
            candidates.append((full, os.path.getmtime(full)))
    if len(candidates) == 0:
        raise FileNotFoundError("No Step 3 dataset found in " + data_dir)
    candidates.sort(key=lambda x: x[1])
    latest_path = candidates[-1][0]
    data = np.load(latest_path, allow_pickle=True)
    return data

def run_lasso_cv(X_train, y_train, alphas, cv_folds, n_jobs):
    from sklearn.linear_model import LassoCV
    model = LassoCV(alphas=alphas, cv=cv_folds, fit_intercept=True, n_jobs=n_jobs, random_state=None)
    model.fit(X_train, y_train)
    return model, float(model.alpha_)

def evaluate_model(model, X, y):
    from sklearn.metrics import mean_squared_error, r2_score
    y_pred = model.predict(X)
    mse = float(mean_squared_error(y, y_pred))
    r2 = float(r2_score(y, y_pred))
    return mse, r2

def print_equation_summary(target_name, alpha_value, coef, intercept, feature_names, mse_train, r2_train, mse_test, r2_test, threshold=1e-8):
    nz = np.where(np.abs(coef) > threshold)[0]
    print("Target: " + target_name)
    print("  Selected alpha: " + str(alpha_value))
    print("  Non-zero coefficients: " + str(nz.size) + " out of " + str(coef.size))
    print("  Performance:")
    print("    Train MSE: " + str(mse_train) + " | Train R^2: " + str(r2_train))
    print("    Test  MSE: " + str(mse_test) + " | Test  R^2: " + str(r2_test))
    print("  Discovered equation (standardized features):")
    print("    " + target_name + " = intercept + sum_i c_i * feature_i")
    print("    intercept = " + str(intercept))
    if nz.size == 0:
        print("    No non-zero terms selected.")
        return
    order = np.argsort(-np.abs(coef[nz]))
    for idx in order:
        j = nz[idx]
        print("    " + feature_names[j] + " : " + str(coef[j]))

def save_discovered_equations(out_npz_path, equations_dict, feature_names, meta):
    save_kwargs = {}
    for k in equations_dict:
        save_kwargs[k + "_coef"] = equations_dict[k]["coef"].astype(np.float64, copy=False)
        save_kwargs[k + "_intercept"] = np.array([equations_dict[k]["intercept"]], dtype=np.float64)
        save_kwargs[k + "_alpha"] = np.array([equations_dict[k]["alpha"]], dtype=np.float64)
    save_kwargs["feature_names"] = np.array(feature_names, dtype="U")
    for mk in meta:
        val = meta[mk]
        if isinstance(val, np.ndarray):
            save_kwargs[mk] = val
        else:
            save_kwargs[mk] = np.array([val]).astype("U")
    np.savez_compressed(out_npz_path, **save_kwargs)

def save_models_pickle(out_pkl_path, models, feature_names, config):
    payload = {"models": models, "feature_names": feature_names, "config": config}
    with open(out_pkl_path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

if __name__ == '__main__':
    data_dir = "data/"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    d = load_latest_step3_npz(data_dir)
    feature_names = d["feature_names"].astype("U")
    X_train = d["X_train"].astype(np.float32, copy=False)
    X_test = d["X_test"].astype(np.float32, copy=False)
    y_rho_train = d["y_rho_train"].astype(np.float32, copy=False)
    y_rho_test = d["y_rho_test"].astype(np.float32, copy=False)
    y_vx_train = d["y_vx_train"].astype(np.float32, copy=False)
    y_vx_test = d["y_vx_test"].astype(np.float32, copy=False)
    y_vy_train = d["y_vy_train"].astype(np.float32, copy=False)
    y_vy_test = d["y_vy_test"].astype(np.float32, copy=False)
    y_vz_train = d["y_vz_train"].astype(np.float32, copy=False)
    y_vz_test = d["y_vz_test"].astype(np.float32, copy=False)
    targets = {
        "drho_dt": (y_rho_train, y_rho_test),
        "dvx_dt": (y_vx_train, y_vx_test),
        "dvy_dt": (y_vy_train, y_vy_test),
        "dvz_dt": (y_vz_train, y_vz_test),
    }
    alphas = np.logspace(-5.0, 1.0, 50)
    cv_folds = 5
    n_jobs = -1
    equations = {}
    models = {}
    for target_name in ["drho_dt", "dvx_dt", "dvy_dt", "dvz_dt"]:
        y_tr, y_te = targets[target_name]
        model, alpha_sel = run_lasso_cv(X_train, y_tr, alphas, cv_folds, n_jobs)
        mse_tr, r2_tr = evaluate_model(model, X_train, y_tr)
        mse_te, r2_te = evaluate_model(model, X_test, y_te)
        coef = model.coef_.astype(np.float64, copy=False)
        intercept = float(model.intercept_)
        equations[target_name] = {"coef": coef, "intercept": intercept, "alpha": float(alpha_sel), "mse_train": mse_tr, "r2_train": r2_tr, "mse_test": mse_te, "r2_test": r2_te}
        models[target_name] = model
    for target_name in ["drho_dt", "dvx_dt", "dvy_dt", "dvz_dt"]:
        eq = equations[target_name]
        print_equation_summary(target_name=target_name, alpha_value=eq["alpha"], coef=eq["coef"], intercept=eq["intercept"], feature_names=feature_names, mse_train=eq["mse_train"], r2_train=eq["r2_train"], mse_test=eq["mse_test"], r2_test=eq["r2_test"], threshold=1e-8)
    out_npz = os.path.join(data_dir, "step4_discovered_equations_" + timestamp + ".npz")
    meta = {"timestamp": timestamp, "alpha_grid": "logspace(-5,1,50)", "cv_folds": "5", "scaling": "Standardized features from Step 3"}
    save_discovered_equations(out_npz, equations, feature_names, meta)
    print("Saved discovered equations to " + out_npz)
    out_pkl = os.path.join(data_dir, "step4_models_" + timestamp + ".pkl")
    config = {"alphas": alphas, "cv_folds": cv_folds, "timestamp": timestamp}
    save_models_pickle(out_pkl, models, feature_names, config)
    print("Saved trained models to " + out_pkl)