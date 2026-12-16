import os
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from physics_and_ml import _safe_numeric_series, detect_export_column
from upgrade_wape import UpgradedNetMeteringForecaster

DEFAULT_TRAIN_FILE = "rooftop_solar_monthly.parquet"
DEFAULT_MODEL_FILE = "solar_quantile_model.joblib"


def read_any_table(source) -> pd.DataFrame:
    if isinstance(source, (str, os.PathLike)):
        path_str = str(source)
        df = (
            pd.read_parquet(path_str)
            if path_str.lower().endswith(".parquet")
            else pd.read_csv(path_str, keep_default_na=False)
        )
    else:
        name = getattr(source, "name", "").lower()
        if hasattr(source, "seek"):
            source.seek(0)
        df = (
            pd.read_parquet(source)
            if name.endswith(".parquet")
            else pd.read_csv(source, keep_default_na=False)
        )

    if df.index.name == "cons_code" and "cons_code" not in df.columns:
        df = df.reset_index()
    return df


def _wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sum(np.abs(y_true)))
    return float(np.sum(np.abs(y_true - y_pred)) / denom) if denom > 0 else 0.0


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred))) if len(y_true) > 0 else 0.0


def train_and_evaluate(
    train_source=DEFAULT_TRAIN_FILE,
    model_out: str = DEFAULT_MODEL_FILE,
    target_col: str = "tot_sol_gen_units_kwh",
) -> dict:
    df = read_any_table(train_source)
    y = pd.to_numeric(df[target_col], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(dtype=float)
    groups = df["cons_code"].astype(str) if "cons_code" in df.columns else np.arange(len(df))

    gkf = GroupKFold(n_splits=5)
    oof_p50 = np.zeros(len(df), dtype=float)
    oof_prob = np.zeros(len(df), dtype=float)
    oof_phys = np.zeros(len(df), dtype=float)

    fold_wapes_all, fold_wapes_act = [], []
    holdout_mask = np.zeros(len(df), dtype=bool)
    has_export = detect_export_column(df) is not None

    for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(df, y, groups=groups)):
        m = UpgradedNetMeteringForecaster()
        m.fit_upgraded(df.iloc[tr_idx], tau=0.50)

        va_df = df.iloc[va_idx]
        preds = m.predict_upgraded(va_df)
        _, p_act, _ = m.predict_components(va_df)
        _, phys_va, _ = m._build_features(va_df, fit=False)

        oof_p50[va_idx] = preds
        oof_prob[va_idx] = p_act
        oof_phys[va_idx] = phys_va

        y_f = y[va_idx]
        act_f = y_f > 0.0
        fold_wapes_all.append(_wape(y_f, oof_p50[va_idx]))
        if np.any(act_f):
            fold_wapes_act.append(_wape(y_f[act_f], oof_p50[va_idx][act_f]))

        if fold_idx == 0:
            holdout_mask[va_idx] = True

    yh = y[holdout_mask]
    p50_h = oof_p50[holdout_mask]
    prob_h = oof_prob[holdout_mask]
    phys_h = oof_phys[holdout_mask]
    act_h = yh > 0.0

    y_bin = act_h.astype(int)
    y_hat_bin = (p50_h > 0.0).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_bin, y_hat_bin, labels=[0, 1]).ravel()
    clf_prec = round(float(precision_score(y_bin, y_hat_bin, zero_division=0)), 4)
    clf_rec = round(float(recall_score(y_bin, y_hat_bin, zero_division=0)), 4)
    clf_auc = round(float(roc_auc_score(y_bin, prob_h)), 4)

    wape_all = round(_wape(yh, p50_h), 4)
    mae_all = round(_mae(yh, p50_h), 2)
    wape_phys_all = round(_wape(yh, phys_h), 4)

    wape_act = round(_wape(yh[act_h], p50_h[act_h]), 4) if np.any(act_h) else wape_all
    mae_act = round(_mae(yh[act_h], p50_h[act_h]), 2) if np.any(act_h) else mae_all
    mean_act_kwh = round(float(np.mean(yh[act_h])), 2) if np.any(act_h) else 0.0
    wape_phys_act = round(_wape(yh[act_h], phys_h[act_h]), 4) if np.any(act_h) else wape_phys_all

    # Fit final UpgradedNetMeteringForecaster on 100% of uploaded dataset
    full_model = UpgradedNetMeteringForecaster()
    full_model.fit_upgraded(df, tau=0.50)
    joblib.dump(full_model, model_out)

    return {
        "holdout_rows": int(holdout_mask.sum()),
        "active_holdout_rows": int(act_h.sum()),
        "mean_active_gen_kwh": mean_act_kwh,
        "wape_all_rows": wape_all,
        "mae_all_rows_kwh": mae_all,
        "wape_active_only": wape_act,
        "mae_active_only_kwh": mae_act,
        "cv5_wape_all_mean_std": f"{np.mean(fold_wapes_all):.4f} ± {np.std(fold_wapes_all):.4f}",
        "cv5_wape_active_mean_std": f"{np.mean(fold_wapes_act):.4f} ± {np.std(fold_wapes_act):.4f}",
        "baseline_physics_all_wape": wape_phys_all,
        "baseline_physics_active_wape": wape_phys_act,
        "hurdle_auc": clf_auc,
        "hurdle_precision": clf_prec,
        "hurdle_recall": clf_rec,
        "hurdle_confusion_matrix": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
        "export_column_detected": "tot_exp_units_kwh" if has_export else "None",
        "physics_wape": wape_phys_all,
        "hybrid_wape": wape_all,
        "hybrid_mae_kwh": mae_all,
    }


def generate_s5_submission(
    test_source,
    team_id: str = "TEAM_IIIT",
    model_path: str = DEFAULT_MODEL_FILE,
    fallback_train_path: str = DEFAULT_TRAIN_FILE,
) -> str:
    if not os.path.exists(model_path):
        if os.path.exists(fallback_train_path):
            train_and_evaluate(fallback_train_path, model_out=model_path)
        else:
            raise FileNotFoundError(f"Neither '{model_path}' nor '{fallback_train_path}' was found.")

    model: UpgradedNetMeteringForecaster = joblib.load(model_path)
    test_df = read_any_table(test_source)
    preds = model.predict_upgraded(test_df)
    sub = UpgradedNetMeteringForecaster.format_submission(test_df, preds)

    clean_team = team_id.strip() or "TEAM_IIIT"
    out_csv = f"{clean_team}_S5_predictions.csv"
    sub.to_csv(out_csv, index=False)
    return out_csv
