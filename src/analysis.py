"""用户流失预测与留存分析 / Customer churn prediction & retention analysis.

Run from the project root:
    python src/analysis.py

Pipeline
--------
1. Load the public IBM Telco Customer Churn sample (auto-downloads the raw
   CSV via src/download_data.py logic if it is missing).
2. Clean: TotalCharges blank strings -> numeric; the 11 blanks are all
   tenure=0 new customers, so TotalCharges is filled with 0 and flagged.
3. EDA + segment churn rates (contract, internet, payment, tenure band...).
4. Feature engineering: service_count, is_new_customer, has_internet.
   customerID (identifier) and raw TotalCharges (cumulative charge, almost
   tenure x MonthlyCharges, i.e. redundant / leakage-prone) are excluded
   from the model features.
5. Stratified train / validation / test split (60/20/20, seed=42).
   Thresholds are chosen on the validation set only; the test set is
   touched once for final reporting.
6. Logistic regression (class_weight='balanced') vs random forest
   (class_weight='balanced_subsample'): ROC-AUC, PR-AUC, precision /
   recall / F1, confusion matrix, Brier score, calibration table,
   coefficients (odds ratios) and permutation-free impurity importance.

All outputs are written to outputs/ as UTF-8 CSV / JSON / SVG.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_data import RAW_PATH, download  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = PROJECT_ROOT / "outputs"
SEED = 42

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Noto Sans CJK SC", "Microsoft YaHei", "SimHei",
                        "PingFang SC", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 120,
})
COLORS = {"lr": "#2563eb", "rf": "#dc2626", "bar": "#3b82f6", "grey": "#9ca3af"}


# ----------------------------------------------------------------------
# 1. Load & clean
# ----------------------------------------------------------------------
def load_and_clean() -> tuple[pd.DataFrame, dict]:
    if not RAW_PATH.exists():
        download(RAW_PATH)
    raw = pd.read_csv(RAW_PATH, dtype={"TotalCharges": str})
    log: dict = {"raw_rows": int(len(raw)), "raw_columns": int(raw.shape[1])}

    df = raw.copy()
    # TotalCharges arrives as text with blank strings (" ") for new customers.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip(), errors="coerce")
    n_blank = int(df["TotalCharges"].isna().sum())
    blank_tenure0 = int((df.loc[df["TotalCharges"].isna(), "tenure"] == 0).sum())
    # All blanks are tenure=0 (just joined, nothing billed yet) -> fill 0,
    # keep a flag so the choice is auditable instead of silently dropping rows.
    df["total_charges_was_blank"] = df["TotalCharges"].isna().astype(int)
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    log.update({
        "total_charges_blank": n_blank,
        "total_charges_blank_with_tenure_0": blank_tenure0,
        "duplicate_customer_id": int(df["customerID"].duplicated().sum()),
        "missing_after_cleaning": int(df.isna().sum().sum()),
    })

    df["churn"] = (df["Churn"] == "Yes").astype(int)
    log["churn_rate"] = round(float(df["churn"].mean()), 4)
    log["churn_yes"] = int(df["churn"].sum())
    log["churn_no"] = int((1 - df["churn"]).sum())
    return df, log


# ----------------------------------------------------------------------
# 2. Feature engineering
# ----------------------------------------------------------------------
ADDON_SERVICES = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                  "TechSupport", "StreamingTV", "StreamingMovies"]
NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "SeniorCitizen",
                    "service_count", "is_new_customer", "has_internet",
                    "total_charges_was_blank"]
CATEGORICAL_FEATURES = ["gender", "Partner", "Dependents", "PhoneService",
                        "MultipleLines", "InternetService", "OnlineSecurity",
                        "OnlineBackup", "DeviceProtection", "TechSupport",
                        "StreamingTV", "StreamingMovies", "Contract",
                        "PaperlessBilling", "PaymentMethod"]
# Excluded on purpose: customerID (identifier, no signal / leakage),
# TotalCharges raw (cumulative ~= tenure x MonthlyCharges; redundant and
# would dominate coefficients), Churn (target).


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["service_count"] = (df[ADDON_SERVICES] == "Yes").sum(axis=1)
    df["is_new_customer"] = (df["tenure"] <= 6).astype(int)
    df["has_internet"] = (df["InternetService"] != "No").astype(int)
    df["tenure_group"] = pd.cut(
        df["tenure"], bins=[-1, 6, 12, 24, 48, 72],
        labels=["0-6个月", "7-12个月", "13-24个月", "25-48个月", "49-72个月"])
    df["monthly_charges_group"] = pd.qcut(
        df["MonthlyCharges"], q=4,
        labels=["月费Q1(低)", "月费Q2", "月费Q3", "月费Q4(高)"])
    return df


# ----------------------------------------------------------------------
# 3. EDA / segments
# ----------------------------------------------------------------------
def segment_table(df: pd.DataFrame) -> pd.DataFrame:
    dims = ["Contract", "InternetService", "PaymentMethod", "PaperlessBilling",
            "SeniorCitizen", "Partner", "Dependents", "tenure_group",
            "monthly_charges_group", "service_count", "is_new_customer"]
    overall = df["churn"].mean()
    rows = []
    for dim in dims:
        g = df.groupby(dim, observed=True)["churn"].agg(["count", "sum", "mean"])
        for level, r in g.iterrows():
            rows.append({
                "dimension": dim, "segment": str(level),
                "customers": int(r["count"]),
                "share_of_customers": round(r["count"] / len(df), 4),
                "churned": int(r["sum"]),
                "churn_rate": round(float(r["mean"]), 4),
                "lift_vs_overall": round(float(r["mean"] / overall), 2),
            })
    return pd.DataFrame(rows)


def numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["tenure", "MonthlyCharges", "TotalCharges", "service_count"]
    out = df.groupby("churn")[cols].agg(["mean", "median", "std"]).round(2)
    out.index = ["未流失(0)", "已流失(1)"]
    return out


# ----------------------------------------------------------------------
# 4. Modelling
# ----------------------------------------------------------------------
def make_pipeline(model) -> Pipeline:
    pre = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"),
         CATEGORICAL_FEATURES),
    ])
    return Pipeline([("preprocess", pre), ("model", model)])


def metrics_at(y_true, proba, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "threshold": round(float(threshold), 3),
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, proba)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "accuracy": round(float((pred == y_true).mean()), 4),
        "brier": round(float(brier_score_loss(y_true, proba)), 4),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "predicted_positive": int(pred.sum()),
    }


def best_f1_threshold(y_true, proba) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(
        precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.argmax(f1))])


def calibration_table(y_true, proba, model_name: str, bins: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({"y": y_true, "p": proba})
    df["bin"] = pd.cut(df["p"], bins=np.linspace(0, 1, bins + 1),
                       include_lowest=True)
    g = df.groupby("bin", observed=True).agg(
        customers=("y", "size"), mean_predicted=("p", "mean"),
        observed_churn_rate=("y", "mean"))
    g = g.reset_index()
    g.insert(0, "model", model_name)
    g["bin"] = g["bin"].astype(str)
    return g.round(4)


def feature_names(pipe: Pipeline) -> list[str]:
    return list(pipe.named_steps["preprocess"].get_feature_names_out())


# ----------------------------------------------------------------------
# 5. Figures (SVG, text-friendly for git)
# ----------------------------------------------------------------------
def save_fig(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUTPUTS / name, format="svg")
    plt.close(fig)
    print(f"  figure: outputs/{name}")


def fig_segment_churn(seg: pd.DataFrame) -> None:
    dims = [("Contract", "按合同类型"), ("tenure_group", "按在网时长"),
            ("InternetService", "按上网服务"), ("PaymentMethod", "按付款方式")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, (dim, title) in zip(axes.ravel(), dims):
        sub = seg[seg["dimension"] == dim].sort_values("churn_rate")
        ax.barh(sub["segment"], sub["churn_rate"] * 100, color=COLORS["bar"])
        for i, (rate, n) in enumerate(zip(sub["churn_rate"], sub["customers"])):
            ax.text(rate * 100 + 0.6, i, f"{rate:.1%} (n={n})", va="center", fontsize=9)
        ax.set_xlim(0, max(sub["churn_rate"]) * 100 * 1.35)
        ax.set_xlabel("Churn rate (%)")
        ax.set_title(title)
    fig.suptitle("Churn rate by segment: shorter contract / tenure, higher churn", fontsize=13)
    save_fig(fig, "fig1_segment_churn_rates.svg")


def fig_roc_pr(y_test, probas: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, p):.3f})",
                     color=COLORS["lr"] if "逻辑" in name else COLORS["rf"])
        prec, rec, _ = precision_recall_curve(y_test, p)
        axes[1].plot(rec, prec,
                     label=f"{name} (PR-AUC={average_precision_score(y_test, p):.3f})",
                     color=COLORS["lr"] if "逻辑" in name else COLORS["rf"])
    axes[0].plot([0, 1], [0, 1], "--", color=COLORS["grey"], label="Chance")
    axes[1].axhline(y_test.mean(), ls="--", color=COLORS["grey"],
                    label=f"Prevalence baseline ({y_test.mean():.3f})")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate (recall)", title="ROC curve (test set)")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve (test set)")
    for ax in axes:
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
    save_fig(fig, "fig2_roc_pr_curves.svg")


def fig_calibration(cal: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot([0, 1], [0, 1], "--", color=COLORS["grey"], label="Perfect calibration")
    for name, sub in cal.groupby("model"):
        ax.plot(sub["mean_predicted"], sub["observed_churn_rate"], "o-",
                label=name, color=COLORS["lr"] if "逻辑" in name else COLORS["rf"])
    ax.set(xlabel="Mean predicted churn probability (bin)", ylabel="Observed churn rate",
           title="校准曲线（测试集，10 分箱）", xlim=(0, 1), ylim=(0, 1))
    ax.legend()
    ax.grid(alpha=0.3)
    save_fig(fig, "fig3_calibration.svg")


def fig_importance(importance: pd.DataFrame, coef: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    top = importance.head(12).iloc[::-1]
    axes[0].barh(top["feature"], top["importance"], color=COLORS["rf"])
    axes[0].set(xlabel="Importance (impurity decrease)", title="Random forest feature importance (top 12)")
    top_c = pd.concat([coef.head(6), coef.tail(6)]).sort_values("coefficient")
    axes[1].barh(top_c["feature"], top_c["coefficient"],
                 color=[COLORS["rf"] if v > 0 else COLORS["lr"]
                        for v in top_c["coefficient"]])
    axes[1].axvline(0, color="black", lw=0.8)
    axes[1].set(xlabel="Logistic regression coefficient (standardised)",
                title="逻辑回归系数：正=更易流失，负=更不易流失")
    save_fig(fig, "fig4_feature_importance.svg")


def fig_threshold(thresholds_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name, sub in thresholds_df.groupby("model"):
        color = COLORS["lr"] if "逻辑" in name else COLORS["rf"]
        ax.plot(sub["threshold"], sub["precision"], "--", color=color,
                label=f"{name} Precision")
        ax.plot(sub["threshold"], sub["recall"], "-", color=color,
                label=f"{name} Recall")
        ax.plot(sub["threshold"], sub["f1"], ":", lw=2, color=color,
                label=f"{name} F1")
    ax.set(xlabel="Decision threshold", ylabel="Metric value", title="Threshold sensitivity (validation set)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    save_fig(fig, "fig5_threshold_tradeoff.svg")


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def bootstrap_auc_ci(y_true, proba, n_boot=1000, seed=SEED):
    """Percentile bootstrap 95% CIs for ROC-AUC / PR-AUC on the test set.

    Resamples test customers with replacement; quantifies sampling
    uncertainty of headline metrics (models are NOT refitted, so this
    does not include training variability).
    """
    y = np.asarray(y_true); p = np.asarray(proba); rng = np.random.default_rng(seed)
    rocs, prs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() in (0, len(y)):
            continue
        rocs.append(roc_auc_score(y[idx], p[idx]))
        prs.append(average_precision_score(y[idx], p[idx]))
    q = lambda v: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
    return {"roc_auc_ci95_bootstrap": q(rocs), "pr_auc_ci95_bootstrap": q(prs),
            "n_bootstrap": len(rocs)}

def expected_calibration_error(y_true, proba, n_bins=10):
    """ECE: weighted mean |mean predicted - observed rate| over equal-width bins."""
    y = np.asarray(y_true, float); p = np.asarray(proba, float); ece = 0.0
    edges = np.linspace(0, 1, n_bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
        if m.sum():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return round(float(ece), 4)


def main() -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    df, log = load_and_clean()
    df = add_features(df)
    print(f"Loaded {log['raw_rows']} rows, churn rate {log['churn_rate']:.2%}")

    # EDA outputs
    seg = segment_table(df)
    seg.to_csv(OUTPUTS / "segment_churn_rates.csv", index=False, encoding="utf-8")
    numeric_summary(df).to_csv(OUTPUTS / "eda_numeric_summary.csv", encoding="utf-8")
    # Small cleaned sample that is safe to commit (no customerID).
    sample_cols = [c for c in df.columns if c not in ("customerID", "Churn")]
    (df[sample_cols].sample(n=200, random_state=SEED)
       .sort_index()
       .to_csv(OUTPUTS / "cleaned_sample_200.csv", index=False, encoding="utf-8"))

    # Split: stratified 60/20/20, fixed seed. Thresholds chosen on validation.
    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X, y = df[features], df["churn"]
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=SEED)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SEED)
    split_info = {
        "train": int(len(X_train)), "validation": int(len(X_val)),
        "test": int(len(X_test)),
        "train_churn_rate": round(float(y_train.mean()), 4),
        "validation_churn_rate": round(float(y_val.mean()), 4),
        "test_churn_rate": round(float(y_test.mean()), 4),
    }

    models = {
        "逻辑回归": make_pipeline(LogisticRegression(
            class_weight="balanced", C=1.0, max_iter=1000, random_state=SEED)),
        "随机森林": make_pipeline(RandomForestClassifier(
            n_estimators=500, max_depth=12, min_samples_leaf=5,
            class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    metric_rows, confusion_rows, threshold_rows, cal_frames = [], [], [], []
    probas_test, summary_models = {}, {}

    for name, pipe in models.items():
        cv_res = cross_validate(
            pipe, X_train, y_train, cv=cv,
            scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"})
        pipe.fit(X_train, y_train)
        p_val = pipe.predict_proba(X_val)[:, 1]
        p_test = pipe.predict_proba(X_test)[:, 1]
        probas_test[name] = p_test

        thr = best_f1_threshold(y_val, p_val)
        for label, t in [("默认阈值0.5", 0.5), ("验证集最优F1阈值", thr)]:
            m = metrics_at(y_test, p_test, t)
            metric_rows.append({"model": name, "threshold_rule": label, **m})
            confusion_rows.append({
                "model": name, "threshold_rule": label,
                "threshold": m["threshold"],
                "TN_真阴性": m["tn"], "FP_假阳性": m["fp"],
                "FN_假阴性": m["fn"], "TP_真阳性": m["tp"]})
        for t in np.arange(0.10, 0.91, 0.05):
            m = metrics_at(y_val, p_val, float(t))
            threshold_rows.append({"model": name, **{k: m[k] for k in
                                   ("threshold", "precision", "recall", "f1",
                                    "predicted_positive")}})
        cal_frames.append(calibration_table(y_test, p_test, name))
        summary_models[name] = {
            "cv_roc_auc_mean": round(float(cv_res["test_roc_auc"].mean()), 4),
            "cv_roc_auc_std": round(float(cv_res["test_roc_auc"].std()), 4),
            "cv_pr_auc_mean": round(float(cv_res["test_pr_auc"].mean()), 4),
            "cv_pr_auc_std": round(float(cv_res["test_pr_auc"].std()), 4),
            "validation_best_f1_threshold": round(float(thr), 3),
            "test_at_0.5": metrics_at(y_test, p_test, 0.5),
            "test_at_validation_threshold": metrics_at(y_test, p_test, thr),
            **bootstrap_auc_ci(y_test, p_test),
            "ece_test": expected_calibration_error(y_test, p_test),
        }
        print(f"{name}: test ROC-AUC={summary_models[name]['test_at_0.5']['roc_auc']}, "
              f"PR-AUC={summary_models[name]['test_at_0.5']['pr_auc']}, "
              f"val threshold={thr:.3f}")

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(OUTPUTS / "model_metrics.csv", index=False, encoding="utf-8")
    pd.DataFrame(confusion_rows).to_csv(
        OUTPUTS / "confusion_matrix.csv", index=False, encoding="utf-8")
    thresholds_df = pd.DataFrame(threshold_rows)
    thresholds_df.to_csv(OUTPUTS / "threshold_analysis.csv",
                         index=False, encoding="utf-8")
    cal_df = pd.concat(cal_frames, ignore_index=True)
    cal_df.to_csv(OUTPUTS / "calibration.csv", index=False, encoding="utf-8")

    # Interpretability
    lr_pipe, rf_pipe = models["逻辑回归"], models["随机森林"]
    names = [n.split("__", 1)[-1] for n in feature_names(lr_pipe)]
    coef = pd.DataFrame({
        "feature": names,
        "coefficient": lr_pipe.named_steps["model"].coef_[0],
    })
    coef["odds_ratio"] = np.exp(coef["coefficient"])
    coef = coef.sort_values("coefficient", ascending=False).round(4)
    coef.to_csv(OUTPUTS / "logistic_coefficients.csv", index=False, encoding="utf-8")

    importance = pd.DataFrame({
        "feature": names,
        "importance": rf_pipe.named_steps["model"].feature_importances_,
    }).sort_values("importance", ascending=False).round(4)
    importance.to_csv(OUTPUTS / "feature_importance_rf.csv",
                      index=False, encoding="utf-8")

    # High-risk profile on the test set (for retention discussion, not a
    # production targeting list): top decile by RF score vs the rest.
    risk = pd.DataFrame({"y": y_test.values, "p_rf": probas_test["随机森林"],
                         "p_lr": probas_test["逻辑回归"]})
    cutoff = risk["p_rf"].quantile(0.9)
    top_decile = risk[risk["p_rf"] >= cutoff]
    risk_profile = {
        "rf_top_decile_cutoff": round(float(cutoff), 3),
        "rf_top_decile_customers": int(len(top_decile)),
        "rf_top_decile_actual_churn_rate": round(float(top_decile["y"].mean()), 4),
        "rf_top_decile_share_of_all_churners": round(
            float(top_decile["y"].sum() / risk["y"].sum()), 4),
    }

    # Figures
    fig_segment_churn(seg)
    fig_roc_pr(y_test, probas_test)
    fig_calibration(cal_df)
    fig_importance(importance, coef)
    fig_threshold(thresholds_df)

    summary = {
        "dataset": "IBM Telco Customer Churn (public sample)",
        "source_url": "https://github.com/IBM/telco-customer-churn-on-icp4d",
        "raw_csv_url": "https://raw.githubusercontent.com/IBM/"
                       "telco-customer-churn-on-icp4d/master/data/"
                       "Telco-Customer-Churn.csv",
        "cleaning": log,
        "split": split_info,
        "baseline": {
            "majority_class_accuracy": round(float(1 - y_test.mean()), 4),
            "pr_auc_baseline_prevalence": round(float(y_test.mean()), 4),
        },
        "models": summary_models,
        "risk_profile": risk_profile,
        "top_rf_features": importance.head(10).to_dict("records"),
        "top_lr_positive_coefficients": coef.head(8).to_dict("records"),
        "top_lr_negative_coefficients": coef.tail(8).to_dict("records"),
    }
    (OUTPUTS / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Done. Outputs in {OUTPUTS}")


if __name__ == "__main__":
    main()
