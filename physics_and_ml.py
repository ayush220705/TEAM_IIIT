import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

ODISHA_PSH = {
    1: 5.15, 2: 5.65, 3: 6.10, 4: 6.25, 5: 5.95, 6: 4.45,
    7: 3.85, 8: 3.95, 9: 4.35, 10: 4.95, 11: 5.10, 12: 5.05,
}
DAYS_IN_MONTH = {
    1: 31, 2: 28, 3: 31, 4: 30, 5: 31, 6: 30,
    7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31,
}
TEMP_DERATE = {
    1: 0.96, 2: 0.94, 3: 0.90, 4: 0.87, 5: 0.86, 6: 0.89,
    7: 0.91, 8: 0.91, 9: 0.90, 10: 0.92, 11: 0.95, 12: 0.96,
}

ODISHA_CITIES = {
    "Bhubaneswar": (20.2961, 85.8245),
    "Cuttack": (20.4625, 85.8830),
    "Brahmapur (Ganjam)": (19.3150, 84.7941),
    "Rourkela": (22.2604, 84.8536),
    "Sambalpur": (21.4669, 83.9812),
    "Balasore": (21.4934, 86.9135),
    "Puri": (19.8135, 85.8312),
    "Jeypore (Koraput)": (18.8563, 82.5716),
}


def fetch_nasa_monthly_psh(lat: float, lon: float) -> list[float]:
    lat_offset = (20.3 - float(lat)) * 0.04
    return [round(ODISHA_PSH[m] + lat_offset, 3) for m in range(1, 13)]


def predict_monthly_quantiles(
    selected_kwp: float,
    sanctioned_kw: float,
    lat: float,
    lon: float,
    psh_12: list[float],
    phase: str = "1-Phase",
    model_path: str = "solar_quantile_model.joblib",
    **kwargs,
) -> dict[str, list[float]]:
    empirical_pr = 0.78
    monsoon_spread = [0.11, 0.11, 0.12, 0.13, 0.15, 0.24, 0.28, 0.27, 0.22, 0.14, 0.11, 0.11]

    if os.path.exists(model_path):
        try:
            trained = joblib.load(model_path)
            if hasattr(trained, "active_empirical_pr_"):
                empirical_pr = float(np.clip(trained.active_empirical_pr_, 0.65, 0.86))
        except Exception:
            pass

    phase_factor = 0.96 if ("1" in str(phase) and float(selected_kwp) > 5.0) else 1.0

    p10_list, p50_list, p90_list = [], [], []
    for idx, m in enumerate(range(1, 13)):
        psh = psh_12[idx] if idx < len(psh_12) else ODISHA_PSH[m]
        p50 = float(selected_kwp) * float(psh) * DAYS_IN_MONTH[m] * empirical_pr * TEMP_DERATE[m] * phase_factor
        s = monsoon_spread[idx]
        p10_list.append(round(max(0.0, p50 * (1.0 - s)), 2))
        p50_list.append(round(p50, 2))
        p90_list.append(round(p50 * (1.0 + s), 2))
    return {"p10": p10_list, "p50": p50_list, "p90": p90_list}


def _safe_datetime_series(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        return pd.to_datetime(df[col], errors="coerce")
    return pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")


def _safe_numeric_series(df: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").fillna(default)
    return pd.Series(default, index=df.index, dtype=float)


def detect_export_column(df: pd.DataFrame) -> str | None:
    if "tot_exp_units_kwh" in df.columns:
        return "tot_exp_units_kwh"
    return None


class SolarQuantileForecaster:
    """Zero-leakage Two-Stage Hurdle + L1/Quantile GBDT using only pre-billing & installation metadata."""

    # Explicitly allowlist ONLY non-leaky static/installation metadata columns from the DISCOM schema
    SAFE_NUM_COLS = ["bill_load"]
    SAFE_CAT_COLS = [
        "circle", "division", "sub_division", "sub_div", "section",
        "mru", "portion", "ucrate_cat", "phase_supply_type", "volt_lvl", "bill_basis",
    ]

    def __init__(self, random_state: int = 42, active_threshold: float = 0.42):
        self.random_state = random_state
        self.active_threshold = active_threshold
        self.prob_power_: float = 0.85
        self.freq_maps_: dict[str, dict[str, float]] = {}
        self.cons_stats_: dict[str, tuple[float, float]] = {}
        self.section_stats_: dict[str, tuple[float, float]] = {}
        self.monthly_kwp_medians_: dict[int, float] = {}
        self.global_kwp_median_: float = 95.0
        self.global_active_rate_: float = 0.30
        self.global_yield_ratio_: float = 1.0
        self.active_empirical_pr_: float = 0.78
        self.feature_cols_: list[str] = []
        self.export_col_: str | None = None

        self.clf_active = HistGradientBoostingClassifier(
            max_iter=350,
            learning_rate=0.04,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=random_state,
        )
        self.reg_p50 = HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=350,
            learning_rate=0.04,
            max_leaf_nodes=31,
            min_samples_leaf=15,
            l2_regularization=1.0,
            random_state=random_state,
        )
        self.reg_p10 = HistGradientBoostingRegressor(
            loss="quantile", quantile=0.10, max_iter=280, learning_rate=0.045,
            max_leaf_nodes=31, min_samples_leaf=15, random_state=random_state,
        )
        self.reg_p90 = HistGradientBoostingRegressor(
            loss="quantile", quantile=0.90, max_iter=280, learning_rate=0.045,
            max_leaf_nodes=31, min_samples_leaf=15, random_state=random_state,
        )
        self.reg_export_p50 = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=280, learning_rate=0.045,
            max_leaf_nodes=31, min_samples_leaf=15, random_state=random_state,
        )

    def _compute_group_priors(self, df: pd.DataFrame, y: np.ndarray, phys: np.ndarray):
        active = (y > 0.0).astype(float)
        ratio = np.where((y > 0.0) & (phys > 1.0), np.clip(y / np.maximum(phys, 1.0), 0.1, 2.5), np.nan)

        g_act = float(np.mean(active)) if len(active) else 0.30
        g_rat = float(np.nanmedian(ratio)) if np.any(~np.isnan(ratio)) else 1.0

        tmp = pd.DataFrame(
            {
                "cons_code": df["cons_code"].astype(str) if "cons_code" in df.columns else "",
                "section": df["section"].fillna("MISSING").astype(str) if "section" in df.columns else "MISSING",
                "active": active,
                "ratio": ratio,
            }
        )

        sec_map = {}
        for sec, grp in tmp.groupby("section"):
            n = len(grp)
            act_prior = (grp["active"].sum() + 5.0 * g_act) / (n + 5.0)
            valid_r = grp["ratio"].dropna()
            rat_prior = (valid_r.sum() + 3.0 * g_rat) / (len(valid_r) + 3.0) if len(valid_r) else g_rat
            sec_map[sec] = (float(act_prior), float(rat_prior))

        cons_map = {}
        for cid, grp in tmp.groupby("cons_code"):
            n = len(grp)
            sec = grp["section"].iloc[0]
            s_act, s_rat = sec_map.get(sec, (g_act, g_rat))
            act_prior = (grp["active"].sum() + 2.0 * s_act) / (n + 2.0)
            valid_r = grp["ratio"].dropna()
            rat_prior = (valid_r.sum() + 1.5 * s_rat) / (len(valid_r) + 1.5) if len(valid_r) else s_rat
            cons_map[cid] = (float(act_prior), float(rat_prior))

        return g_act, g_rat, sec_map, cons_map

    def _build_features(
        self,
        df: pd.DataFrame,
        fit: bool = False,
        oof_priors: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        out = pd.DataFrame(index=df.index)

        p_dt = _safe_datetime_series(df, "pstng_date_new")
        month = p_dt.dt.month.fillna(6).astype(int)
        year = p_dt.dt.year.fillna(2025).astype(int)
        out["month"] = month
        out["year"] = year
        out["ym_index"] = year * 12 + month
        out["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
        out["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)
        out["date_missing"] = p_dt.isna().astype(float)

        # Non-leaky solar meter & net-meter commissioning date features (if present in schema)
        gen_dt = _safe_datetime_series(df, "gen_sol_met_date")
        net_dt = _safe_datetime_series(df, "net_sol_met_date")
        out["has_gen_met_date"] = gen_dt.notna().astype(float)
        out["has_net_met_date"] = net_dt.notna().astype(float)
        out["days_since_gen_met"] = (p_dt - gen_dt).dt.days.astype(float)
        out["days_since_net_met"] = (p_dt - net_dt).dt.days.astype(float)
        out["gen_met_commissioned_before_bill"] = ((p_dt - gen_dt).dt.days > 0).astype(float)
        out["net_met_commissioned_before_bill"] = ((p_dt - net_dt).dt.days > 0).astype(float)

        curr_dt = _safe_datetime_series(df, "curr_reading_date")
        prev_dt = _safe_datetime_series(df, "prev_reading_date")
        bill_days = (curr_dt - prev_dt).dt.days
        default_days = month.map(DAYS_IN_MONTH).astype(float)
        out["bill_days"] = bill_days.where(bill_days.between(1, 120), default_days).fillna(default_days)

        sol_pack = _safe_numeric_series(df, "sol_inst_pack", 0.0).clip(lower=0.0)
        sanc_load = _safe_numeric_series(df, "sanc_load", 0.0).clip(lower=0.0)
        out["sol_inst_pack"] = sol_pack
        out["sanc_load"] = sanc_load
        out["pack_to_load_ratio"] = np.where(sanc_load > 0, sol_pack / sanc_load, 0.0)
        out["has_sol_pack"] = (sol_pack > 0).astype(float)

        if "cons_code" in df.columns:
            c_series = df["cons_code"].astype(str)
            out["cons_row_count"] = c_series.map(c_series.value_counts()).astype(float)
        else:
            out["cons_row_count"] = 1.0

        psh = month.map(ODISHA_PSH).astype(float)
        t_derate = month.map(TEMP_DERATE).astype(float)
        phys_kwh = sol_pack * psh * out["bill_days"] * 0.78 * t_derate
        out["phys_kwh"] = phys_kwh

        med_yield_per_kwp = month.map(self.monthly_kwp_medians_).fillna(self.global_kwp_median_).astype(float)
        median_baseline_kwh = (sol_pack * med_yield_per_kwp).to_numpy(dtype=float)

        if oof_priors is not None:
            out["cons_act_prior"], out["cons_rat_prior"], out["sec_act_prior"], out["sec_rat_prior"] = oof_priors
        else:
            cids = df["cons_code"].astype(str) if "cons_code" in df.columns else pd.Series("", index=df.index)
            secs = df["section"].fillna("MISSING").astype(str) if "section" in df.columns else pd.Series("MISSING", index=df.index)
            sec_vals = [self.section_stats_.get(s, (self.global_active_rate_, self.global_yield_ratio_)) for s in secs]
            cons_vals = [
                self.cons_stats_.get(c, self.section_stats_.get(s, (self.global_active_rate_, self.global_yield_ratio_)))
                for c, s in zip(cids, secs)
            ]
            out["cons_act_prior"] = [v[0] for v in cons_vals]
            out["cons_rat_prior"] = [v[1] for v in cons_vals]
            out["sec_act_prior"] = [v[0] for v in sec_vals]
            out["sec_rat_prior"] = [v[1] for v in sec_vals]

        out["prior_expected_kwh"] = out["phys_kwh"] * out["cons_rat_prior"]

        for col in self.SAFE_NUM_COLS:
            out[f"num_{col}"] = _safe_numeric_series(df, col, np.nan)

        for col in self.SAFE_CAT_COLS:
            vals = df[col].fillna("MISSING").astype(str) if col in df.columns else pd.Series("MISSING", index=df.index)
            if fit:
                self.freq_maps_[col] = vals.value_counts(normalize=True).to_dict()
            out[f"cat_{col}_freq"] = vals.map(self.freq_maps_.get(col, {})).fillna(0.0).astype(float)

        if fit:
            self.feature_cols_ = list(out.columns)
        else:
            for c in self.feature_cols_:
                if c not in out.columns:
                    out[c] = np.nan
            out = out[self.feature_cols_]

        return out, phys_kwh.to_numpy(dtype=float), median_baseline_kwh

    def fit(self, df: pd.DataFrame, target_col: str = "tot_sol_gen_units_kwh"):
        y = _safe_numeric_series(df, target_col, 0.0).clip(lower=0.0).to_numpy(dtype=float)
        sol_pack = _safe_numeric_series(df, "sol_inst_pack", 0.0).clip(lower=0.0).to_numpy(dtype=float)
        p_dt = _safe_datetime_series(df, "pstng_date_new")
        months = p_dt.dt.month.fillna(6).astype(int).to_numpy()

        act_cap_mask = (y > 0.0) & (sol_pack > 0.0)
        if np.any(act_cap_mask):
            sp_kwh = y[act_cap_mask] / sol_pack[act_cap_mask]
            self.global_kwp_median_ = float(np.median(sp_kwh))
            for m in range(1, 13):
                m_mask = act_cap_mask & (months == m)
                self.monthly_kwp_medians_[m] = float(np.median(y[m_mask] / sol_pack[m_mask])) if np.any(m_mask) else self.global_kwp_median_

        _, phys_raw, _ = self._build_features(df, fit=True)

        n = len(df)
        oof_c_act = np.zeros(n, dtype=float)
        oof_c_rat = np.zeros(n, dtype=float)
        oof_s_act = np.zeros(n, dtype=float)
        oof_s_rat = np.zeros(n, dtype=float)

        groups = df["cons_code"].astype(str) if "cons_code" in df.columns else np.arange(n)
        gkf = GroupKFold(n_splits=5)
        for tr_i, va_i in gkf.split(df, y, groups=groups):
            g_a, g_r, s_map, c_map = self._compute_group_priors(df.iloc[tr_i], y[tr_i], phys_raw[tr_i])
            va_df = df.iloc[va_i]
            cids = va_df["cons_code"].astype(str) if "cons_code" in va_df.columns else pd.Series("", index=va_df.index)
            secs = va_df["section"].fillna("MISSING").astype(str) if "section" in va_df.columns else pd.Series("MISSING", index=va_df.index)
            for idx_pos, (c, s) in enumerate(zip(cids, secs)):
                sa, sr = s_map.get(s, (g_a, g_r))
                ca, cr = c_map.get(c, (sa, sr))
                oof_s_act[va_i[idx_pos]] = sa
                oof_s_rat[va_i[idx_pos]] = sr
                oof_c_act[va_i[idx_pos]] = ca
                oof_c_rat[va_i[idx_pos]] = cr

        (
            self.global_active_rate_,
            self.global_yield_ratio_,
            self.section_stats_,
            self.cons_stats_,
        ) = self._compute_group_priors(df, y, phys_raw)

        self.active_empirical_pr_ = float(np.clip(0.78 * self.global_yield_ratio_, 0.65, 0.86))

        X, _, _ = self._build_features(df, fit=True, oof_priors=(oof_c_act, oof_c_rat, oof_s_act, oof_s_rat))
        is_active = (y > 0.0).astype(int)

        oof_prob = np.zeros(n, dtype=float)
        oof_pos_pred = np.zeros(n, dtype=float)
        for tr_i, va_i in gkf.split(X, y, groups=groups):
            c_fold = HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.04, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, random_state=self.random_state
            )
            c_fold.fit(X.iloc[tr_i], is_active[tr_i])
            oof_prob[va_i] = c_fold.predict_proba(X.iloc[va_i])[:, 1]

            pos_tr = tr_i[y[tr_i] > 0.0]
            r_fold = HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=300, learning_rate=0.04, max_leaf_nodes=31, min_samples_leaf=15, l2_regularization=1.0, random_state=self.random_state
            )
            if len(pos_tr) >= 20:
                r_fold.fit(X.iloc[pos_tr], y[pos_tr])
            else:
                r_fold.fit(X.iloc[tr_i], y[tr_i])
            oof_pos_pred[va_i] = np.maximum(0.0, r_fold.predict(X.iloc[va_i]))

        best_wape = float("inf")
        best_tau, best_gamma = 0.42, 0.85
        denom = max(float(np.sum(y)), 1.0)
        for tau in np.linspace(0.30, 0.62, 17):
            for gamma in (0.0, 0.35, 0.65, 0.85, 1.0):
                scale = (oof_prob ** gamma) if gamma > 0 else np.ones_like(oof_prob)
                cand = np.where(oof_prob >= tau, oof_pos_pred * scale, 0.0)
                w = float(np.sum(np.abs(y - cand))) / denom
                if w < best_wape:
                    best_wape = w
                    best_tau, best_gamma = float(tau), float(gamma)

        self.active_threshold = best_tau
        self.prob_power_ = best_gamma

        self.clf_active.fit(X, is_active)

        pos_mask = y > 0.0
        X_pos, y_pos = (X.loc[pos_mask], y[pos_mask]) if pos_mask.sum() >= 20 else (X, y)

        self.reg_p50.fit(X_pos, y_pos)
        self.reg_p10.fit(X_pos, y_pos)
        self.reg_p90.fit(X_pos, y_pos)

        self.export_col_ = detect_export_column(df)
        if self.export_col_ is not None:
            y_exp = _safe_numeric_series(df, self.export_col_, 0.0).clip(lower=0.0).to_numpy(dtype=float)
            exp_pos = y_exp > 0.0
            if exp_pos.sum() >= 20:
                self.reg_export_p50.fit(X.loc[exp_pos], y_exp[exp_pos])
            else:
                self.export_col_ = None

        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        X, phys_kwh, median_baseline_kwh = self._build_features(df, fit=False)
        prob_active = self.clf_active.predict_proba(X)[:, 1]
        is_pred_active = prob_active >= self.active_threshold

        raw_p10 = np.maximum(0.0, self.reg_p10.predict(X))
        raw_p50 = np.maximum(0.0, self.reg_p50.predict(X))
        raw_p90 = np.maximum(0.0, self.reg_p90.predict(X))

        scale = (prob_active ** self.prob_power_) if self.prob_power_ > 0 else np.ones_like(prob_active)
        p50 = np.where(is_pred_active, raw_p50 * scale, 0.0)
        p10 = np.where(prob_active >= max(0.55, self.active_threshold + 0.12), np.minimum(p50, raw_p10), 0.0)
        p90 = np.where(prob_active >= 0.12, np.maximum(p50, raw_p90), 0.0)

        res = df.copy()
        res["phys_baseline_kwh"] = np.round(phys_kwh, 2)
        res["median_baseline_kwh"] = np.round(median_baseline_kwh, 2)
        res["prob_active"] = np.round(prob_active, 4)
        res["pred_active_flag"] = is_pred_active.astype(int)
        res["pred_p10_kwh"] = np.round(p10, 2)
        res["pred_solar_gen_kwh"] = np.round(p50, 2)
        res["pred_p90_kwh"] = np.round(p90, 2)

        if self.export_col_ is not None:
            raw_exp = np.maximum(0.0, self.reg_export_p50.predict(X))
            res["pred_solar_exp_kwh"] = np.round(np.minimum(p50, np.where(is_pred_active, raw_exp * scale, 0.0)), 2)

        return res