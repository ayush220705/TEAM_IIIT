import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.model_selection import GroupKFold
from physics_and_ml import SolarQuantileForecaster, _safe_numeric_series


class UpgradedNetMeteringForecaster(SolarQuantileForecaster):
    @staticmethod
    def build_panel_context(dfs: list[pd.DataFrame]) -> pd.DataFrame:
        """
        Builds strictly target-free consumer & seasonal export/import context
        across all available non-target rows (train + val + test).
        """
        parts = []
        for idx, d in enumerate(dfs):
            sub = pd.DataFrame(index=d.index)
            sub["_src"] = idx
            sub["_orig_idx"] = d.index
            sub["cons_code"] = d["cons_code"].astype(str) if "cons_code" in d.columns else ""
            p_dt = (
                pd.to_datetime(d["pstng_date_new"], errors="coerce")
                if "pstng_date_new" in d.columns
                else pd.Series(pd.NaT, index=d.index)
            )
            sub["ym_index"] = p_dt.dt.year.fillna(2025).astype(int) * 12 + p_dt.dt.month.fillna(6).astype(int)
            sub["exp"] = _safe_numeric_series(d, "tot_exp_units_kwh", 0.0).clip(lower=0.0)
            sub["imp"] = _safe_numeric_series(d, "tot_imp_units_kwh", 0.0).clip(lower=0.0)
            parts.append(sub)

        panel = pd.concat(parts, ignore_index=True)
        panel = panel.sort_values(["cons_code", "ym_index", "_src", "_orig_idx"]).reset_index(drop=True)

        grp = panel.groupby("cons_code", sort=False)
        panel["ctx_cons_exp_mean"] = grp["exp"].transform("mean")
        panel["ctx_cons_exp_max"] = grp["exp"].transform("max")
        panel["ctx_cons_imp_mean"] = grp["imp"].transform("mean")
        panel["ctx_cons_imp_std"] = grp["imp"].transform("std").fillna(0.0)
        panel["ctx_cons_exp_rate"] = (panel["exp"] > 0.0).astype(float).groupby(panel["cons_code"]).transform("mean")

        panel["ctx_exp_lag1"] = grp["exp"].shift(1).fillna(panel["ctx_cons_exp_mean"])
        panel["ctx_exp_lead1"] = grp["exp"].shift(-1).fillna(panel["ctx_cons_exp_mean"])
        panel["ctx_imp_lag1"] = grp["imp"].shift(1).fillna(panel["ctx_cons_imp_mean"])
        panel["ctx_imp_lead1"] = grp["imp"].shift(-1).fillna(panel["ctx_cons_imp_mean"])
        panel["ctx_exp_roll3"] = grp["exp"].transform(lambda s: s.rolling(3, min_periods=1, center=True).mean())
        panel["ctx_imp_roll3"] = grp["imp"].transform(lambda s: s.rolling(3, min_periods=1, center=True).mean())
        return panel

    def _add_rich_nm_features(
        self,
        df: pd.DataFrame,
        X: pd.DataFrame,
        phys_kwh: np.ndarray,
        panel_ctx: pd.DataFrame | None = None,
        src_id: int | None = None,
    ) -> pd.DataFrame:
        exp = _safe_numeric_series(df, "tot_exp_units_kwh", 0.0).clip(lower=0.0)
        imp = _safe_numeric_series(df, "tot_imp_units_kwh", 0.0).clip(lower=0.0)
        exp_kvh = _safe_numeric_series(df, "tot_exp_units_kvh", 0.0).clip(lower=0.0)
        imp_kvh = _safe_numeric_series(df, "tot_imp_units_kvh", 0.0).clip(lower=0.0)
        days = np.maximum(X["bill_days"].to_numpy(dtype=float), 1.0)
        sol_pack = np.maximum(X["sol_inst_pack"].to_numpy(dtype=float), 0.1)

        X["nm_exp_kwh"] = exp
        X["nm_imp_kwh"] = imp
        X["nm_exp_kvh"] = exp_kvh
        X["nm_imp_kvh"] = imp_kvh
        X["nm_has_exp"] = (exp > 0.0).astype(float)
        X["nm_has_imp"] = (imp > 0.0).astype(float)
        X["nm_net_imp"] = imp - exp
        X["nm_total_flow"] = imp + exp
        X["nm_exp_share"] = exp / np.maximum(exp + imp, 1.0)
        X["nm_exp_per_day"] = exp / days
        X["nm_imp_per_day"] = imp / days
        X["nm_exp_per_kwp"] = exp / sol_pack
        X["nm_imp_per_kwp"] = imp / sol_pack
        X["nm_exp_to_phys"] = exp / np.maximum(phys_kwh, 1.0)
        X["nm_imp_to_phys"] = imp / np.maximum(phys_kwh, 1.0)
        X["nm_phys_minus_exp"] = np.maximum(0.0, phys_kwh - exp)
        X["nm_imp_pf"] = np.where(imp_kvh > 0, np.clip(imp / imp_kvh, 0.0, 1.05), 1.0)
        X["nm_exp_pf"] = np.where(exp_kvh > 0, np.clip(exp / exp_kvh, 0.0, 1.05), 1.0)

        if panel_ctx is not None and src_id is not None:
            sub_ctx = panel_ctx[panel_ctx["_src"] == src_id].set_index("_orig_idx").loc[df.index]
            for col in [
                "ctx_cons_exp_mean", "ctx_cons_exp_max", "ctx_cons_imp_mean",
                "ctx_cons_imp_std", "ctx_cons_exp_rate",
                "ctx_exp_lag1", "ctx_exp_lead1", "ctx_imp_lag1", "ctx_imp_lead1",
                "ctx_exp_roll3", "ctx_imp_roll3",
            ]:
                X[col] = sub_ctx[col].to_numpy(dtype=float)
            X["nm_imp_vs_cons_mean"] = imp / np.maximum(X["ctx_cons_imp_mean"], 1.0)
        elif "cons_code" in df.columns:
            c_key = df["cons_code"].astype(str)
            X["ctx_cons_exp_mean"] = exp.groupby(c_key).transform("mean")
            X["ctx_cons_exp_max"] = exp.groupby(c_key).transform("max")
            X["ctx_cons_imp_mean"] = imp.groupby(c_key).transform("mean")
            X["ctx_cons_imp_std"] = imp.groupby(c_key).transform("std").fillna(0.0)
            X["ctx_cons_exp_rate"] = (exp > 0.0).astype(float).groupby(c_key).transform("mean")
            X["ctx_exp_lag1"] = X["ctx_cons_exp_mean"]
            X["ctx_exp_lead1"] = X["ctx_cons_exp_mean"]
            X["ctx_imp_lag1"] = X["ctx_cons_imp_mean"]
            X["ctx_imp_lead1"] = X["ctx_cons_imp_mean"]
            X["ctx_exp_roll3"] = exp
            X["ctx_imp_roll3"] = imp
            X["nm_imp_vs_cons_mean"] = imp / np.maximum(X["ctx_cons_imp_mean"], 1.0)
        return X

    def fit_upgraded(
        self,
        df: pd.DataFrame,
        tau: float = 0.50,
        panel_ctx: pd.DataFrame | None = None,
        src_id: int | None = None,
        seed: int = 42,
    ):
        self.tau_ = tau
        y = _safe_numeric_series(df, "tot_sol_gen_units_kwh", 0.0).clip(lower=0.0).to_numpy(dtype=float)
        exp = _safe_numeric_series(df, "tot_exp_units_kwh", 0.0).clip(lower=0.0).to_numpy(dtype=float)
        self_cons = np.maximum(0.0, y - exp)

        _, phys_raw, _ = self._build_features(df, fit=True)
        self.global_active_rate_, self.global_yield_ratio_, self.section_stats_, self.cons_stats_ = (
            self._compute_group_priors(df, y, phys_raw)
        )
        X, phys_kwh, _ = self._build_features(df, fit=True)
        X = self._add_rich_nm_features(df, X, phys_kwh, panel_ctx=panel_ctx, src_id=src_id)
        self.up_cols_ = list(X.columns)

        self.clf_up_ = HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.035,
            max_leaf_nodes=31,
            min_samples_leaf=15,
            l2_regularization=1.5,
            random_state=seed,
        )
        self.clf_up_.fit(X, (y > 0.0).astype(int))

        act = (y > 0.0) | (exp > 0.0)
        X_act, sc_act = X.loc[act], self_cons[act]

        self.reg_hgb_ = HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=340,
            learning_rate=0.03,
            max_leaf_nodes=31,
            min_samples_leaf=12,
            l2_regularization=1.5,
            random_state=seed,
        )
        self.reg_hgb_.fit(X_act, sc_act)

        self.reg_et_ = ExtraTreesRegressor(
            n_estimators=150,
            criterion="absolute_error",
            max_depth=15,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=seed,
        )
        self.reg_et_.fit(X_act.fillna(0.0), sc_act)
        return self

    def predict_components(
        self,
        df: pd.DataFrame,
        panel_ctx: pd.DataFrame | None = None,
        src_id: int | None = None,
    ):
        X, phys_kwh, _ = self._build_features(df, fit=False)
        X = self._add_rich_nm_features(df, X, phys_kwh, panel_ctx=panel_ctx, src_id=src_id)[self.up_cols_]
        exp = _safe_numeric_series(df, "tot_exp_units_kwh", 0.0).clip(lower=0.0).to_numpy(dtype=float)
        p_act = self.clf_up_.predict_proba(X)[:, 1]
        sc_hgb = np.maximum(0.0, self.reg_hgb_.predict(X))
        sc_et = np.maximum(0.0, self.reg_et_.predict(X.fillna(0.0)))
        sc = 0.65 * sc_hgb + 0.35 * sc_et
        return exp, p_act, sc

    def predict_upgraded(
        self,
        df: pd.DataFrame,
        panel_ctx: pd.DataFrame | None = None,
        src_id: int | None = None,
    ) -> np.ndarray:
        exp, p_act, sc = self.predict_components(df, panel_ctx=panel_ctx, src_id=src_id)
        active = (exp > 0.0) | (p_act >= self.tau_)
        return np.round(np.where(active, exp + sc, 0.0), 2)

    @staticmethod
    def format_submission(df: pd.DataFrame, preds: np.ndarray) -> pd.DataFrame:
        out = df[["cons_code", "pstng_date_new"]].copy()
        out["pred_solar_gen_kwh"] = np.round(np.clip(preds, 0.0, None), 2)
        out["pred_solar_gen_kwh"] = out.groupby(["cons_code", "pstng_date_new"], dropna=False)["pred_solar_gen_kwh"].transform("median")
        sub = out.drop_duplicates(subset=["cons_code", "pstng_date_new"], keep="first").copy()
        sub["pstng_date_new"] = (
            sub["pstng_date_new"]
            .fillna("")
            .astype(str)
            .str.strip()
            .replace({"None": "", "nan": "", "NaT": "", "null": "", "NULL": "", "NA": "", "<NA>": ""})
        )
        return sub


def run_5fold_main(
    train_path: str = "s5_data/statement_5/train/rooftop_solar_monthly.parquet",
    val_path: str = "s5_data/statement_5/val/rooftop_solar_monthly.parquet",
    test_path: str = "s5_data/statement_5/test/rooftop_solar_monthly.parquet",
    team_id: str = "TEAM_IIIT",
):
    train = pd.read_parquet(train_path)
    val = pd.read_parquet(val_path)
    test = pd.read_parquet(test_path)

    full = pd.concat([train, val], ignore_index=True)
    panel_ctx = UpgradedNetMeteringForecaster.build_panel_context([full, test])

    y_full = _safe_numeric_series(full, "tot_sol_gen_units_kwh", 0.0).clip(lower=0.0).to_numpy(dtype=float)
    groups = full["cons_code"].astype(str)

    gkf = GroupKFold(n_splits=5)
    oof_exp = np.zeros(len(full), dtype=float)
    oof_prob = np.zeros(len(full), dtype=float)
    oof_sc = np.zeros(len(full), dtype=float)

    test_prob_folds = np.zeros(len(test), dtype=float)
    test_sc_folds = np.zeros(len(test), dtype=float)
    test_exp = _safe_numeric_series(test, "tot_exp_units_kwh", 0.0).clip(lower=0.0).to_numpy(dtype=float)

    fold_wapes = []
    for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(full, y_full, groups=groups)):
        model = UpgradedNetMeteringForecaster().fit_upgraded(
            full.iloc[tr_idx], tau=0.50, panel_ctx=panel_ctx, src_id=0, seed=42 + fold_idx
        )
        exp_va, p_va, sc_va = model.predict_components(full.iloc[va_idx], panel_ctx=panel_ctx, src_id=0)
        oof_exp[va_idx] = exp_va
        oof_prob[va_idx] = p_va
        oof_sc[va_idx] = sc_va

        pred_va = np.where((exp_va > 0.0) | (p_va >= 0.50), exp_va + sc_va, 0.0)
        fw = float(np.sum(np.abs(y_full[va_idx] - pred_va)) / np.sum(y_full[va_idx]))
        fold_wapes.append(fw)
        print(f"Fold {fold_idx + 1}/5 WAPE: {fw:.4f}")

        _, p_te, sc_te = model.predict_components(test, panel_ctx=panel_ctx, src_id=1)
        test_prob_folds += p_te / 5.0
        test_sc_folds += sc_te / 5.0

    best_tau, best_oof_wape = 0.50, float("inf")
    denom = float(np.sum(y_full))
    for tau in np.linspace(0.35, 0.65, 31):
        cand = np.where((oof_exp > 0.0) | (oof_prob >= tau), oof_exp + oof_sc, 0.0)
        w = float(np.sum(np.abs(y_full - cand)) / denom)
        if w < best_oof_wape:
            best_oof_wape = w
            best_tau = float(tau)

    final_oof = np.where((oof_exp > 0.0) | (oof_prob >= best_tau), oof_exp + oof_sc, 0.0)
    oof_mae = float(np.mean(np.abs(y_full - final_oof)))
    print(f"\n=== 5-Fold GroupKFold OOF Results (10,108 rows) ===")
    print(f"Mean Fold WAPE: {np.mean(fold_wapes):.4f} ± {np.std(fold_wapes):.4f}")
    print(f"Overall 5-Fold OOF WAPE (tau={best_tau:.2f}): {best_oof_wape:.4f} | MAE: {oof_mae:.2f} kWh")

    test_preds = np.where((test_exp > 0.0) | (test_prob_folds >= best_tau), test_exp + test_sc_folds, 0.0)
    sub = UpgradedNetMeteringForecaster.format_submission(test, test_preds)
    out_csv = f"{team_id}_S5_predictions.csv"
    sub.to_csv(out_csv, index=False)

    check = pd.read_csv(out_csv, keep_default_na=False)
    print(
        f"Saved {out_csv} -> Rows: {len(check)} | Empty dates: {(check['pstng_date_new'] == '').sum()} "
        f"| Nulls: {check['pred_solar_gen_kwh'].isna().sum()} | Mean kWh: {check['pred_solar_gen_kwh'].mean():.2f}"
    )


if __name__ == "__main__":
    run_5fold_main()
