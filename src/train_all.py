"""Единый пайплайн: загрузка реальных датасетов, обучение всех моделей и отчёт.

Запуск: python -m src.train_all
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.ad_text_model import train_ad_text_model
from src.analyzer import analyze_ad, load_bundle
from src.conpro_eval import run_conpro_eval
from src.download_data import ensure_all_datasets
from src.job_model import train_job_model
from src.url_model import train_url_model

REPORTS_DIR = Path("reports")
FIG_DIR = REPORTS_DIR / "figures"
KZ_BENCH_PATH = Path("data/kz_ad_benchmark.csv")


def evaluate_kz_benchmark() -> dict[str, Any]:
    print("=== [KZ Benchmark] Независимая оценка на 60 реальных кейсах RU/KZ/EN ===", flush=True)
    bundle = load_bundle(".")
    df = pd.read_csv(KZ_BENCH_PATH)
    probs, preds, url_s, txt_s, b_mis = [], [], [], [], []
    thr = 0.50
    for row in df.to_dict("records"):
        res = analyze_ad(
            bundle,
            text=str(row.get("text", "") if pd.notna(row.get("text")) else ""),
            url=str(row.get("url", "") if pd.notna(row.get("url")) else ""),
            advertiser=str(row.get("advertiser", "") if pd.notna(row.get("advertiser")) else ""),
            platform=str(row.get("platform", "") if pd.notna(row.get("platform")) else ""),
        )
        p = res["risk_score"]
        probs.append(round(p, 4))
        preds.append(int(p >= thr))
        url_s.append(res["subscores"]["url_risk"])
        txt_s.append(res["subscores"]["text_risk"])
        b_mis.append(int(res["brand_check"]["mismatch"]))

    df_out = df.copy()
    df_out["risk_score"] = probs
    df_out["predicted"] = preds
    df_out["url_risk"] = url_s
    df_out["text_risk"] = txt_s
    df_out["brand_mismatch"] = b_mis
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(REPORTS_DIR / "kz_benchmark_predictions.csv", index=False, encoding="utf-8-sig")

    y = df["label"].to_numpy()
    p_arr = np.array(probs)
    y_hat = np.array(preds)
    cm = confusion_matrix(y, y_hat)

    by_lang = {}
    for lang, grp in df_out.groupby("language"):
        by_lang[str(lang)] = {
            "count": int(len(grp)),
            "f1": round(float(f1_score(grp["label"], grp["predicted"], zero_division=0)), 4),
            "precision": round(float(precision_score(grp["label"], grp["predicted"], zero_division=0)), 4),
            "recall": round(float(recall_score(grp["label"], grp["predicted"], zero_division=0)), 4),
        }

    # Матрица ошибок KZ Benchmark
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    ax.imshow(cm, cmap="Greens")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(int(v)), ha="center", va="center", fontsize=16,
                color="white" if v > cm.max() / 2 else "#0F172A")
    ax.set(
        xticks=[0, 1], yticks=[0, 1],
        xticklabels=["Легитимная", "Скам-реклама"],
        yticklabels=["Легитимная", "Скам-реклама"],
        xlabel="Предсказание AdShield KZ", ylabel="Истина",
        title="Матрица ошибок (KZ/RU/EN benchmark, n=60)",
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "kz_benchmark_cm.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    overall = {
        "n": int(len(df)),
        "threshold": thr,
        "accuracy": round(float(accuracy_score(y, y_hat)), 4),
        "precision": round(float(precision_score(y, y_hat, zero_division=0)), 4),
        "recall": round(float(recall_score(y, y_hat, zero_division=0)), 4),
        "f1": round(float(f1_score(y, y_hat, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y, p_arr)), 4),
        "pr_auc": round(float(average_precision_score(y, p_arr)), 4),
        "confusion_matrix": cm.tolist(),
        "by_language": by_lang,
        "errors": df_out[df_out["label"] != df_out["predicted"]][
            ["id", "language", "scheme", "label", "predicted", "risk_score", "advertiser"]
        ].to_dict("records"),
    }
    print(f"  KZ Benchmark: F1={overall['f1']} | Acc={overall['accuracy']} | AUC={overall['roc_auc']}", flush=True)
    if overall["errors"]:
        print(f"  Ошибки ({len(overall['errors'])}): {overall['errors']}", flush=True)
    return overall


def main() -> None:
    manifest = ensure_all_datasets()
    url_report = train_url_model()
    job_report = train_job_model()
    conpro_report = run_conpro_eval()
    text_report = train_ad_text_model()
    kz_report = evaluate_kz_benchmark()

    metrics = {
        "project": "AdShield KZ",
        "topic": "Detection of Fraudulent Online Advertisements",
        "datasets_manifest": {k: v["bytes"] for k, v in manifest.items()},
        "url_model": url_report,
        "job_model": job_report,
        "conpro_eval": conpro_report,
        "ad_text_model": text_report,
        "kz_benchmark": kz_report,
    }
    out_path = REPORTS_DIR / "metrics.json"
    out_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== ВСЕ МОДЕЛИ ОБУЧЕНЫ. Метрики сохранены в {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
