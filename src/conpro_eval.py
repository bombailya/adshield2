"""Анализ реальных баннерных и нативных рекламных сетей — ConPro '20.

Источник: Eric Zeng et al., "Bad News: Clickbait and Deceptive Ads on News
and Misinformation Websites" (IEEE ConPro '20). 2 421 реальное объявление
из Google Ads, Taboola, Zergnet, RevContent, Outbrain.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.url_security import (
    URL_FEATURE_NAMES,
    extract_host,
    extract_registered_domain,
    extract_url_features,
)

SEED = 42
RAW_PATH = Path("data/raw/conpro_bad_ads.csv")
FIG_DIR = Path("reports/figures")

DECEPTIVE_LABELS = {
    "Content Farm",
    "Supplements",
    "Product Advertorial",
    "Potentially Unwanted Software",
    "Sponsored Search",
}
BENIGN_LABELS = {
    "Product",
    "Charities and PSAs",
    "Self-Link",
    "Insurance",
    "Mortgage",
    "Political Campaign",
    "Political Poll",
    "Sponsored Editorial",
}


def run_conpro_eval() -> dict[str, Any]:
    print("=== [ConPro '20] Анализ реальной баннерной/нативной рекламы ===", flush=True)
    df = pd.read_csv(RAW_PATH)
    df = df.dropna(subset=["name", "landing_url"]).copy()
    valid = DECEPTIVE_LABELS | BENIGN_LABELS
    df = df[df["name"].isin(valid)].reset_index(drop=True)
    df["is_deceptive"] = df["name"].isin(DECEPTIVE_LABELS).astype(int)
    df["ad_platform"] = df["ad_platform"].fillna("Unknown").astype(str)
    df["ad_platform_type"] = df["ad_platform_type"].fillna("Unknown").astype(str)

    # Статистика по рекламным сетям (оставляем сети с >= 10 объявлений)
    plat_stats = (
        df.groupby("ad_platform")
        .agg(total=("is_deceptive", "size"), deceptive=("is_deceptive", "sum"),
             deceptive_rate=("is_deceptive", "mean"))
        .sort_values("total", ascending=False)
    )
    plat_stats = plat_stats[plat_stats["total"] >= 10].copy()
    plat_summary = {
        idx: {
            "total": int(r["total"]),
            "deceptive": int(r["deceptive"]),
            "deceptive_rate": round(float(r["deceptive_rate"]), 4),
        }
        for idx, r in plat_stats.iterrows()
    }

    # График доли проблемной/обманчивой рекламы по сетям
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    labels = [f"{p} (n={v['total']})" for p, v in plat_summary.items()]
    rates = [v["deceptive_rate"] * 100 for v in plat_summary.values()]
    bar_colors = ["#DC2626" if r >= 50 else "#F59E0B" if r >= 25 else "#16A34A" for r in rates]
    ax.barh(labels[::-1], rates[::-1], color=bar_colors[::-1])
    for i, r in enumerate(rates[::-1]):
        ax.text(r + 1.2, i, f"{r:.1f}%", va="center", fontsize=9)
    ax.set(
        xlim=(0, 108),
        xlabel="Доля проблемной/децептивной рекламы, %",
        title="ConPro '20: доля кликбейта/БАДов/контент-ферм по рекламным сетям",
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "conpro_platforms.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Признаки landing_url + метаданные рекламной сети (domain-grouped split)
    feat_rows = [extract_url_features(str(u)) for u in df["landing_url"]]
    X = pd.DataFrame(feat_rows)
    X["ad_platform"] = df["ad_platform"].values
    X["ad_platform_type"] = df["ad_platform_type"].values
    groups = df["landing_url"].map(lambda u: extract_registered_domain(extract_host(str(u))) or str(u)).to_numpy()
    y = df["is_deceptive"].to_numpy()

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    tr_idx, te_idx = next(splitter.split(X, y, groups))
    X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
    y_tr, y_te = y[tr_idx], y[te_idx]

    prep = ColumnTransformer([
        ("num", StandardScaler(), URL_FEATURE_NAMES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["ad_platform", "ad_platform_type"]),
    ], sparse_threshold=0.0)

    models = {
        "LogReg (ConPro)": Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=1000))]),
        "CatBoost (ConPro)": Pipeline([
            ("prep", prep),
            ("clf", CatBoostClassifier(
                iterations=250, depth=5, learning_rate=0.06,
                random_seed=SEED, verbose=False, allow_writing_files=False, thread_count=4,
            )),
        ]),
    }

    cls_results = {}
    for name, pipe in models.items():
        pipe.fit(X_tr, y_tr)
        p = pipe.predict_proba(X_te)[:, 1]
        cls_results[name] = {
            "f1": round(float(f1_score(y_te, p >= 0.5, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_te, p)), 4),
            "pr_auc": round(float(average_precision_score(y_te, p)), 4),
        }
        print(f"  {name}: {cls_results[name]}", flush=True)

    return {
        "dataset": "eric-zeng/conpro-bad-ads-data (IEEE ConPro '20)",
        "total_analyzed": int(len(df)),
        "deceptive_count": int(y.sum()),
        "deceptive_share": round(float(y.mean()), 4),
        "by_platform": plat_summary,
        "by_type": {
            str(t): round(float(g["is_deceptive"].mean()), 4)
            for t, g in df.groupby("ad_platform_type")
        },
        "models": cls_results,
    }


if __name__ == "__main__":
    run_conpro_eval()
