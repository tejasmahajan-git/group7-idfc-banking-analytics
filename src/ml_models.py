"""Part 1: Machine Learning Classification & Indicator Prominence Analysis.

Implements Logistic Regression, Decision Tree, and Random Forest on the Group 7
4-bank dataset (IDFC First, HDFC, Axis, ICICI) with optional 11-bank benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

# Human-readable labels for banking indicators
FEATURE_LABELS = {
    "ROA_Pct": "Return on Assets (ROA %)",
    "ROE_Pct": "Return on Equity (ROE %)",
    "NIM_Pct": "Net Interest Margin (NIM %)",
    "Cost_to_Income_Pct": "Cost-to-Income Ratio (%)",
    "GNPA_Pct": "Gross NPA (%)",
    "NNPA_Pct": "Net NPA (%)",
    "CRAR_Pct": "Capital Adequacy (CRAR %)",
    "CET1_Pct": "Common Equity Tier-1 (CET1 %)",
    "Loan_to_Deposit_Pct": "Loan-to-Deposit Ratio (%)",
    "LCR_Pct": "Liquidity Coverage Ratio (%)",
    "Log_Total_Assets": "Bank Scale (Log10 Total Assets)",
    "Deposit_to_Assets_Pct": "Deposits / Total Assets (%)",
    "PB_Ratio": "Price-to-Book Multiple (P/B x)",
    "NPA_Spread_Pct": "Provision Buffer (GNPA - NNPA %)",
    "Annual_Stock_Return_Pct": "Annual Stock Return (%)",
}

TARGET_DEFINITIONS = {
    "High_ROA_Regime": {
        "label": "High Profitability Regime (ROA >= 1.25%)",
        "description": "Classifies strong profitability banks (ROA >= 1.25%) from CAMELS balance-sheet, efficiency, asset-quality, capital & valuation indicators (profitability variables excluded to prevent leakage).",
        "features": [
            "NIM_Pct",
            "Cost_to_Income_Pct",
            "GNPA_Pct",
            "NNPA_Pct",
            "CRAR_Pct",
            "CET1_Pct",
            "Loan_to_Deposit_Pct",
            "LCR_Pct",
            "Log_Total_Assets",
            "Deposit_to_Assets_Pct",
            "PB_Ratio",
            "Annual_Stock_Return_Pct",
        ],
    },
    "Positive_Stock_Return": {
        "label": "Positive Annual Stock Return (> 0%)",
        "description": "Classifies whether a bank delivered positive annual equity return (>0%) using all 13 fundamental CAMELS & valuation indicators.",
        "features": [
            "ROA_Pct",
            "ROE_Pct",
            "NIM_Pct",
            "Cost_to_Income_Pct",
            "GNPA_Pct",
            "NNPA_Pct",
            "CRAR_Pct",
            "CET1_Pct",
            "Loan_to_Deposit_Pct",
            "LCR_Pct",
            "Log_Total_Assets",
            "Deposit_to_Assets_Pct",
            "PB_Ratio",
        ],
    },
    "Premium_Valuation_PB": {
        "label": "Premium Valuation Regime (P/B >= 2.0x)",
        "description": "Classifies whether market prices the bank at a premium valuation (P/B >= 2.0x) using profitability, efficiency, asset quality, capital & scale indicators.",
        "features": [
            "ROA_Pct",
            "ROE_Pct",
            "NIM_Pct",
            "Cost_to_Income_Pct",
            "GNPA_Pct",
            "NNPA_Pct",
            "CRAR_Pct",
            "CET1_Pct",
            "Loan_to_Deposit_Pct",
            "LCR_Pct",
            "Log_Total_Assets",
            "Deposit_to_Assets_Pct",
        ],
    },
}


def prepare_ml_dataset(df: pd.DataFrame, target_key: str = "High_ROA_Regime") -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    cfg = TARGET_DEFINITIONS[target_key]
    features = cfg["features"]
    work = df.copy()

    if target_key == "High_ROA_Regime":
        work = work.dropna(subset=["ROA_Pct"]).copy()
        y = (work["ROA_Pct"] >= 1.25).astype(int)
    elif target_key == "Positive_Stock_Return":
        work = work.dropna(subset=["Annual_Stock_Return_Pct"]).copy()
        y = (work["Annual_Stock_Return_Pct"] > 0.0).astype(int)
    elif target_key == "Premium_Valuation_PB":
        work = work.dropna(subset=["PB_Ratio"]).copy()
        y = (work["PB_Ratio"] >= 2.0).astype(int)
    else:
        raise ValueError(f"Unknown target_key: {target_key}")

    X = work[features].copy()
    meta = work[["Bank", "FY", "FY_Num"]].copy()
    return X, y.reset_index(drop=True), meta.reset_index(drop=True)


def run_ml_suite(
    df: pd.DataFrame,
    target_key: str = "High_ROA_Regime",
    test_size: float = 0.25,
    random_state: int = 42,
) -> dict:
    """Train & evaluate Logistic Regression, Decision Tree, and Random Forest."""
    X, y, meta = prepare_ml_dataset(df, target_key=target_key)
    features = list(X.columns)

    n_splits = min(5, int(y.value_counts().min()))
    n_splits = max(2, n_splits)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    models: Dict[str, Pipeline] = {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=2000, random_state=random_state)),
        ]),
        "Decision Tree": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", DecisionTreeClassifier(max_depth=3, min_samples_leaf=3, random_state=random_state)),
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=200,
                max_depth=4,
                min_samples_leaf=2,
                random_state=random_state,
            )),
        ]),
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    metrics_rows = []
    oof_results = {}
    roc_data = {}
    conf_matrices = {}
    fitted_models = {}
    importance_table = pd.DataFrame({"Feature": features, "Indicator": [FEATURE_LABELS.get(f, f) for f in features]})

    for name, pipe in models.items():
        # 1. Stratified K-Fold Out-Of-Fold predictions (honest full-sample evaluation)
        oof_pred = cross_val_predict(pipe, X, y, cv=cv, method="predict")
        oof_prob = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]

        # 2. Holdout split evaluation
        pipe.fit(X_train, y_train)
        test_pred = pipe.predict(X_test)
        test_prob = pipe.predict_proba(X_test)[:, 1]

        # 3. Full-sample fit for interpretability & export
        full_pipe = Pipeline(pipe.steps)
        full_pipe.fit(X, y)
        fitted_models[name] = full_pipe

        cv_acc = accuracy_score(y, oof_pred)
        cv_prec = precision_score(y, oof_pred, zero_division=0)
        cv_rec = recall_score(y, oof_pred, zero_division=0)
        cv_f1 = f1_score(y, oof_pred, zero_division=0)
        cv_auc = roc_auc_score(y, oof_prob)

        test_acc = accuracy_score(y_test, test_pred)
        test_f1 = f1_score(y_test, test_pred, zero_division=0)
        test_auc = roc_auc_score(y_test, test_prob)

        metrics_rows.append({
            "Model": name,
            "CV_Accuracy": round(cv_acc * 100, 2),
            "CV_Precision": round(cv_prec * 100, 2),
            "CV_Recall": round(cv_rec * 100, 2),
            "CV_F1": round(cv_f1 * 100, 2),
            "CV_ROC_AUC": round(cv_auc, 4),
            "Test_Accuracy": round(test_acc * 100, 2),
            "Test_F1": round(test_f1 * 100, 2),
            "Test_ROC_AUC": round(test_auc, 4),
        })

        oof_results[name] = {"pred": oof_pred, "prob": oof_prob}
        conf_matrices[name] = confusion_matrix(y, oof_pred)
        fpr, tpr, _ = roc_curve(y, oof_prob)
        roc_data[name] = {"fpr": fpr, "tpr": tpr, "auc": cv_auc}

        clf = full_pipe.named_steps["clf"]
        if name == "Logistic Regression":
            coefs = clf.coef_[0]
            importance_table["LogReg_Coef"] = np.round(coefs, 4)
            abs_c = np.abs(coefs)
            importance_table["LogReg_Norm_Pct"] = np.round(100.0 * abs_c / (abs_c.sum() or 1.0), 2)
        elif name == "Decision Tree":
            imp = clf.feature_importances_
            importance_table["DT_Importance_Pct"] = np.round(100.0 * imp, 2)
        elif name == "Random Forest":
            imp = clf.feature_importances_
            importance_table["RF_Gini_Pct"] = np.round(100.0 * imp, 2)
            # Permutation importance on holdout / full
            perm = permutation_importance(full_pipe, X, y, n_repeats=30, random_state=random_state, scoring="roc_auc")
            perm_pos = np.maximum(perm.importances_mean, 0.0)
            importance_table["RF_Perm_AUC_Drop"] = np.round(perm.importances_mean, 4)
            importance_table["RF_Perm_Norm_Pct"] = np.round(100.0 * perm_pos / (perm_pos.sum() or 1.0), 2)

    # Consensus prominence score across all 3 models
    importance_table["Consensus_Score"] = np.round(
        (
            importance_table["LogReg_Norm_Pct"]
            + importance_table["DT_Importance_Pct"]
            + importance_table["RF_Gini_Pct"]
            + importance_table["RF_Perm_Norm_Pct"]
        ) / 4.0,
        2,
    )
    importance_table = importance_table.sort_values("Consensus_Score", ascending=False).reset_index(drop=True)
    importance_table["Rank"] = np.arange(1, len(importance_table) + 1)

    # Classify Prominent vs Moderate vs Non-Prominent
    def _tier(row):
        if row["Rank"] <= 4 or row["Consensus_Score"] >= 10.0:
            return "Prominent"
        if row["Consensus_Score"] >= 4.0:
            return "Moderate"
        return "Non-Prominent"

    importance_table["Prominence_Tier"] = importance_table.apply(_tier, axis=1)

    # Decision tree rules text
    dt_rules = export_text(fitted_models["Decision Tree"].named_steps["clf"], feature_names=features)

    # Sparse indicators audit (excluded due to >50% missingness)
    sparse_cols = ["Stock_Volatility_Pct", "Customer_Complaints", "Fraud_Cases", "Fraud_Amount_Cr"]
    sparse_audit = []
    for c in sparse_cols:
        if c in df.columns:
            miss_pct = round(df[c].isna().mean() * 100, 1)
            sparse_audit.append({
                "Indicator": c,
                "Missing_Pct": miss_pct,
                "Status": "Excluded from core ML (Non-Prominent / Sparse Reporting)",
            })

    # Prediction table per bank-year
    pred_table = meta.copy()
    pred_table["Actual"] = y.values
    for name in models:
        pred_table[f"{name}_Prob"] = np.round(oof_results[name]["prob"], 3)
        pred_table[f"{name}_Pred"] = oof_results[name]["pred"]

    return {
        "target_key": target_key,
        "target_label": TARGET_DEFINITIONS[target_key]["label"],
        "target_description": TARGET_DEFINITIONS[target_key]["description"],
        "n_samples": len(X),
        "n_features": len(features),
        "class_balance": {"class_0": int((y == 0).sum()), "class_1": int((y == 1).sum())},
        "metrics": pd.DataFrame(metrics_rows),
        "importance": importance_table,
        "confusion_matrices": conf_matrices,
        "roc_data": roc_data,
        "dt_rules": dt_rules,
        "fitted_models": fitted_models,
        "features": features,
        "predictions": pred_table,
        "sparse_audit": pd.DataFrame(sparse_audit),
        "feature_medians": X.median().to_dict(),
    }


if __name__ == "__main__":
    from data_loader import load_clean_fundamentals

    df4 = load_clean_fundamentals(four_banks_only=True)
    for t in ["High_ROA_Regime", "Positive_Stock_Return"]:
        res = run_ml_suite(df4, target_key=t)
        print(f"\n================ {t} (N={res['n_samples']}, bal={res['class_balance']}) ================")
        print(res["metrics"].to_string(index=False))
        print("\nTop & Bottom Indicators:")
        print(res["importance"][["Rank", "Feature", "LogReg_Coef", "DT_Importance_Pct", "RF_Gini_Pct", "Consensus_Score", "Prominence_Tier"]].to_string(index=False))
