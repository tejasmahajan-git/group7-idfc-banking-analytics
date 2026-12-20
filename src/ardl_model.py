"""Part 2B: ARDL (Autoregressive Distributed Lag) & Bounds Testing for Cointegration.

Models the assigned bank (IDFC First Bank) against the 3 peer banks
(HDFC Bank, Axis Bank, ICICI Bank) on 1-Year, 2-Year, and 5-Year daily price data.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from statsmodels.tsa.ardl import ARDL, UECM, ardl_select_order
from statsmodels.tsa.stattools import adfuller, kpss

from config import GROUP_INFO

BANK_COLS = GROUP_INFO["all_4_banks"]


def stationarity_tests(prices: pd.DataFrame, cols: Optional[List[str]] = None) -> pd.DataFrame:
    """Run ADF and KPSS unit root tests on log-levels and first differences (log-returns)."""
    if cols is None:
        cols = BANK_COLS
    log_px = np.log(prices[cols].dropna())
    d_log_px = log_px.diff().dropna()

    rows = []
    for col in cols:
        lvl = log_px[col].dropna()
        diff = d_log_px[col].dropna()

        adf_l = adfuller(lvl, autolag="AIC")
        adf_d = adfuller(diff, autolag="AIC")

        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kpss_l = kpss(lvl, regression="c", nlags="auto")
            kpss_d = kpss(diff, regression="c", nlags="auto")

        order_int = "I(0)" if adf_l[1] < 0.05 else ("I(1)" if adf_d[1] < 0.05 else "I(2)+")
        rows.append({
            "Bank": col,
            "ADF_Level_Stat": round(float(adf_l[0]), 4),
            "ADF_Level_p": round(float(adf_l[1]), 4),
            "KPSS_Level_Stat": round(float(kpss_l[0]), 4),
            "KPSS_Level_p": round(float(kpss_l[1]), 4),
            "ADF_Diff_Stat": round(float(adf_d[0]), 4),
            "ADF_Diff_p": round(float(adf_d[1]), 4),
            "KPSS_Diff_Stat": round(float(kpss_d[0]), 4),
            "KPSS_Diff_p": round(float(kpss_d[1]), 4),
            "Integration_Order": order_int,
        })
    return pd.DataFrame(rows)


def _extract_dl_order(sel_model, exog_banks: List[str]) -> Tuple[int, Dict[str, int]]:
    ar_lags = list(sel_model.ar_lags or [])
    p_lag = max(ar_lags) if ar_lags else 1
    dl_lags = sel_model.dl_lags or {}
    q_order: Dict[str, int] = {}
    for col in exog_banks:
        lags_list = dl_lags.get(col, [])
        q_order[col] = max(lags_list) if lags_list else 0
    return p_lag, q_order


def run_ardl_analysis(
    prices: pd.DataFrame,
    dependent_bank: str = "IDFC First Bank",
    maxlag: int = 5,
    maxorder: int = 3,
    ic: str = "aic",
    use_log_prices: bool = True,
    holdout_days: int = 20,
) -> dict:
    """Fit optimal ARDL model, UECM, Pesaran Bounds Test, return-spillover ARDL & OOS forecast."""
    exog_banks = [b for b in BANK_COLS if b != dependent_bank]
    df_raw = prices[[dependent_bank] + exog_banks].dropna().copy()
    df_model = np.log(df_raw) if use_log_prices else df_raw.copy()

    dates = df_model.index
    df_num = df_model.reset_index(drop=True)

    train_df = df_num.iloc[:-holdout_days].copy() if len(df_num) > holdout_days + 40 else df_num.copy()
    test_df = df_num.iloc[-holdout_days:].copy() if len(df_num) > holdout_days + 40 else None

    endog = df_num[dependent_bank]
    exog = df_num[exog_banks]

    # Automatic lag selection via AIC or BIC
    sel_res = ardl_select_order(
        endog,
        maxlag=maxlag,
        exog=exog,
        maxorder=maxorder,
        ic=ic,
        trend="c",
    )
    ardl_fit = sel_res.model.fit()
    p_lag, q_order = _extract_dl_order(sel_res.model, exog_banks)
    order_tuple = (p_lag, *[q_order[b] for b in exog_banks])

    # Fit UECM for Pesaran-Shin-Smith Bounds Test & Long-Run Equilibrium
    bounds_df = pd.DataFrame()
    long_run_df = pd.DataFrame()
    ect_coef = np.nan
    ect_pval = np.nan
    cointegrated_5pct = False

    try:
        uecm_p = max(1, p_lag)
        uecm_q = {col: max(1, q_order[col]) for col in exog_banks}
        uecm_model = UECM(endog, lags=uecm_p, exog=exog, order=uecm_q, trend="c")
        uecm_fit = uecm_model.fit()

        bt = uecm_fit.bounds_test(case=3)
        f_stat = float(bt.stat)
        crit = bt.crit_vals
        bounds_rows = []
        for level in crit.index:
            i0 = float(crit.loc[level, "lower"])
            i1 = float(crit.loc[level, "upper"])
            lvl_f = float(level)
            sig_label = f"{int(round((100 - lvl_f) if lvl_f > 1 else lvl_f * 100))}% (Conf {lvl_f:g}%)"
            decision = (
                "Cointegrated (Reject H0)" if f_stat > i1
                else ("No Cointegration" if f_stat < i0 else "Inconclusive")
            )
            bounds_rows.append({
                "Significance": sig_label,
                "I(0)_Lower_Bound": round(i0, 4),
                "I(1)_Upper_Bound": round(i1, 4),
                "F_Statistic": round(f_stat, 4),
                "Decision": decision,
            })
            if abs(lvl_f - 95.0) < 1e-3 or abs(lvl_f - 0.05) < 1e-3:
                cointegrated_5pct = f_stat > i1
        bounds_df = pd.DataFrame(bounds_rows)

        lr_params = uecm_fit.ci_params
        lr_se = uecm_fit.ci_bse
        lr_t = uecm_fit.ci_tvalues
        lr_p = uecm_fit.ci_pvalues
        lr_rows = []
        for pname in lr_params.index:
            lr_rows.append({
                "Variable": pname,
                "Long_Run_Coef": round(float(lr_params[pname]), 5),
                "Std_Error": round(float(lr_se[pname]), 5),
                "t_Statistic": round(float(lr_t[pname]), 4),
                "p_Value": round(float(lr_p[pname]), 4),
                "Significant_5pct": bool(lr_p[pname] < 0.05) if pd.notna(lr_p[pname]) else False,
            })
        long_run_df = pd.DataFrame(lr_rows)

        ect_key = f"{dependent_bank}.L1"
        if ect_key in uecm_fit.params.index:
            ect_coef = float(uecm_fit.params[ect_key])
            ect_pval = float(uecm_fit.pvalues[ect_key])
    except Exception as exc:
        bounds_df = pd.DataFrame([{"Error": str(exc)}])

    # Short-run / ARDL parameters table
    sr_rows = []
    for pname in ardl_fit.params.index:
        sr_rows.append({
            "Term": pname,
            "Coefficient": round(float(ardl_fit.params[pname]), 5),
            "Std_Error": round(float(ardl_fit.bse[pname]), 5),
            "t_Statistic": round(float(ardl_fit.tvalues[pname]), 4),
            "p_Value": round(float(ardl_fit.pvalues[pname]), 4),
            "Significant_5pct": bool(ardl_fit.pvalues[pname] < 0.05),
        })
    short_run_df = pd.DataFrame(sr_rows)

    # Residual diagnostics
    resid = ardl_fit.resid.dropna()
    dw = float(durbin_watson(resid))
    try:
        lb = acorr_ljungbox(resid, lags=[min(10, max(2, len(resid) // 10))], return_df=True)
        lb_stat = float(lb["lb_stat"].iloc[-1])
        lb_p = float(lb["lb_pvalue"].iloc[-1])
    except Exception:
        lb_stat, lb_p = np.nan, np.nan
    try:
        arch_stat, arch_p, _, _ = het_arch(resid, nlags=min(5, max(2, len(resid) // 10)))
    except Exception:
        arch_stat, arch_p = np.nan, np.nan
    jb_stat, jb_p, _, _ = jarque_bera(resid)

    actual_y = endog.loc[resid.index]
    fitted_y = ardl_fit.fittedvalues.loc[resid.index]
    ss_res = float(np.sum((actual_y - fitted_y) ** 2))
    ss_tot = float(np.sum((actual_y - np.mean(actual_y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    n_obs = len(resid)
    k_params = len(ardl_fit.params)
    adj_r2 = 1.0 - (1.0 - r2) * (n_obs - 1) / max(n_obs - k_params - 1, 1)

    # Return-Spillover ARDL (first-differences / daily log-returns) for genuine short-run co-movement R2
    ret_df = np.log(df_raw).diff().dropna().reset_index(drop=True)
    ret_sel = ardl_select_order(
        ret_df[dependent_bank],
        maxlag=min(3, maxlag),
        exog=ret_df[exog_banks],
        maxorder=min(2, maxorder),
        ic=ic,
        trend="c",
    )
    ret_fit = ret_sel.model.fit()
    ret_resid = ret_fit.resid.dropna()
    ret_act = ret_df[dependent_bank].loc[ret_resid.index]
    ret_ss_res = float(np.sum(ret_resid ** 2))
    ret_ss_tot = float(np.sum((ret_act - np.mean(ret_act)) ** 2))
    ret_r2 = 1.0 - ret_ss_res / ret_ss_tot if ret_ss_tot > 0 else 0.0
    ret_p, ret_q = _extract_dl_order(ret_sel.model, exog_banks)

    ret_params_df = pd.DataFrame([
        {
            "Term": p,
            "Coefficient": round(float(ret_fit.params[p]), 5),
            "t_Statistic": round(float(ret_fit.tvalues[p]), 4),
            "p_Value": round(float(ret_fit.pvalues[p]), 4),
            "Significant_5pct": bool(ret_fit.pvalues[p] < 0.05),
        }
        for p in ret_fit.params.index
    ])

    # Out-of-sample holdout test
    oos_metrics = {}
    oos_series = pd.DataFrame()
    if test_df is not None:
        try:
            train_endog = train_df[dependent_bank]
            train_exog = train_df[exog_banks]
            tr_order = {col: int(q_order[col]) for col in exog_banks if q_order[col] > 0}
            tr_exog_used = train_exog[list(tr_order.keys())] if tr_order else None
            oos_exog_used = test_df[list(tr_order.keys())] if tr_order else None
            tr_model = ARDL(
                train_endog,
                lags=max(1, p_lag),
                exog=tr_exog_used,
                order=tr_order if tr_order else None,
                trend="c",
            ).fit()
            fcst = tr_model.predict(
                start=len(train_df),
                end=len(df_num) - 1,
                exog_oos=oos_exog_used,
            )
            act_px = np.exp(test_df[dependent_bank].values) if use_log_prices else test_df[dependent_bank].values
            pred_px = np.exp(fcst.values) if use_log_prices else fcst.values
            rmse = float(np.sqrt(np.mean((act_px - pred_px) ** 2)))
            mae = float(np.mean(np.abs(act_px - pred_px)))
            mape = float(np.mean(np.abs((act_px - pred_px) / act_px)) * 100.0)
            dir_acc = float(np.mean(np.sign(np.diff(act_px)) == np.sign(np.diff(pred_px))) * 100.0)
            oos_metrics = {
                "Holdout_Days": len(test_df),
                "RMSE_INR": round(rmse, 3),
                "MAE_INR": round(mae, 3),
                "MAPE_Pct": round(mape, 2),
                "Directional_Accuracy_Pct": round(dir_acc, 2),
            }
            oos_series = pd.DataFrame({
                "Date": dates[-len(test_df):],
                "Actual_Price": act_px,
                "ARDL_Predicted_Price": pred_px,
            }).set_index("Date")
        except Exception as exc:
            oos_metrics = {"Error": str(exc)}

    fitted_series = pd.DataFrame({
        "Date": dates[resid.index],
        "Actual": np.exp(actual_y.values) if use_log_prices else actual_y.values,
        "Fitted": np.exp(fitted_y.values) if use_log_prices else fitted_y.values,
        "Residual": resid.values,
    }).set_index("Date")

    summary_stats = {
        "Dependent_Bank": dependent_bank,
        "Exogenous_Peers": ", ".join(exog_banks),
        "N_Observations": int(n_obs),
        "ARDL_Order": f"ARDL{order_tuple}",
        "Selection_Criterion": ic.upper(),
        "R_Squared": round(r2, 5),
        "Adj_R_Squared": round(adj_r2, 5),
        "AIC": round(float(ardl_fit.aic), 3),
        "BIC": round(float(ardl_fit.bic), 3),
        "Durbin_Watson": round(dw, 4),
        "LjungBox_Stat": round(lb_stat, 4) if pd.notna(lb_stat) else np.nan,
        "LjungBox_p": round(lb_p, 4) if pd.notna(lb_p) else np.nan,
        "ARCH_LM_Stat": round(float(arch_stat), 4) if pd.notna(arch_stat) else np.nan,
        "ARCH_LM_p": round(float(arch_p), 4) if pd.notna(arch_p) else np.nan,
        "Jarque_Bera_Stat": round(float(jb_stat), 2),
        "Jarque_Bera_p": round(float(jb_p), 4),
        "ECT_Speed_of_Adjustment": round(ect_coef, 5) if pd.notna(ect_coef) else np.nan,
        "ECT_p_Value": round(ect_pval, 4) if pd.notna(ect_pval) else np.nan,
        "Cointegrated_5pct": cointegrated_5pct,
        "Return_ARDL_Order": f"ARDL({ret_p}, {', '.join(str(ret_q[b]) for b in exog_banks)})",
        "Return_ARDL_R2": round(ret_r2, 4),
    }

    return {
        "summary": summary_stats,
        "stationarity": stationarity_tests(df_raw),
        "short_run_params": short_run_df,
        "long_run_params": long_run_df,
        "return_spillover_params": ret_params_df,
        "bounds_test": bounds_df,
        "fitted_series": fitted_series,
        "oos_metrics": oos_metrics,
        "oos_series": oos_series,
    }


if __name__ == "__main__":
    from data_loader import load_stock_prices

    for h in ["1Y", "5Y"]:
        px = load_stock_prices(h)
        res = run_ardl_analysis(px, dependent_bank="IDFC First Bank")
        print(f"\n================ ARDL MODEL ({h}) ================")
        for k, v in res["summary"].items():
            print(f"  {k}: {v}")
        print("\nBounds Test:")
        print(res["bounds_test"].to_string(index=False))
        print("\nReturn-Spillover ARDL Parameters:")
        print(res["return_spillover_params"].to_string(index=False))
        print("\nHoldout OOS Metrics:", res["oos_metrics"])
