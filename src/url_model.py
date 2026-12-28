"""ML-модель детекции фишинговых и malvertising URL (ответственный: Илья).

Данные: pirocheto/phishing-url (11 430 реальных URL, 50/50).
Критически важно: мы НЕ используем готовые HTML/WHOIS-колонки из датасета —
только сырые URL, из которых наш src/url_security.py безопасно считает 25 признаков
без сетевых запросов. Разбиение STRICTLY по registered_domain (GroupShuffleSplit),
чтобы один и тот же домен не попал одновременно в train и test.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.url_security import (
    FEATURE_LABELS_RU,
    URL_FEATURE_NAMES,
    extract_host,
    extract_registered_domain,
    extract_url_features,
    normalize_url_input,
)

SEED = 42
RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
FIG_DIR = Path("reports/figures")
MODEL_PATH = Path("models/url_model.joblib")


def build_url_dataframe(urls: list[str]) -> pd.DataFrame:
    """Строит таблицу признаков для списка URL (одинаково для обучения и инференса)."""
    rows = []
    for raw in urls:
        norm = normalize_url_input(str(raw))
        feats = extract_url_features(norm)
        host = extract_host(norm)
        # Убираем схему, чтобы char n-gram не переобучался на http/https только из-за датасета
        url_text = norm.lower().removeprefix("https://").removeprefix("http://")
        feats["url_text"] = url_text
        feats["registered_domain"] = extract_registered_domain(host) or host or norm.lower()
        rows.append(feats)
    return pd.DataFrame(rows)


def _make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", StandardScaler(), URL_FEATURE_NAMES),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=1500,
                    min_df=3,
                    sublinear_tf=True,
                ),
                "url_text",
            ),
        ],
        sparse_threshold=0.0,
    )


def _build_candidates() -> dict[str, Pipeline]:
    return {
        "LogReg (URL)": Pipeline([
            ("prep", _make_preprocessor()),
            ("clf", LogisticRegression(max_iter=2000, C=1.5)),
        ]),
        "RandomForest (URL)": Pipeline([
            ("prep", _make_preprocessor()),
            ("clf", RandomForestClassifier(
                n_estimators=200, max_depth=18, random_state=SEED, n_jobs=-1
            )),
        ]),
        "CatBoost (URL)": Pipeline([
            ("prep", _make_preprocessor()),
            ("clf", CatBoostClassifier(
                iterations=400,
                depth=6,
                learning_rate=0.06,
                random_seed=SEED,
                verbose=False,
                allow_writing_files=False,
                thread_count=4,
            )),
        ]),
    }


def _metrics(y_true: np.ndarray, proba: np.ndarray, thr: float) -> dict[str, float]:
    pred = (proba >= thr).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, proba)), 4),
    }


def _best_threshold(y_true: np.ndarray, oof_proba: np.ndarray) -> float:
    grid = np.arange(0.20, 0.81, 0.01)
    best_idx = int(np.argmax([f1_score(y_true, oof_proba >= t, zero_division=0) for t in grid]))
    return round(float(grid[best_idx]), 2)


def _save_plots(
    y_test: np.ndarray,
    roc_curves: dict[str, np.ndarray],
    cm: np.ndarray,
    top_importance: list[tuple[str, float]],
) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # ROC curve
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    colors = ["#94A3B8", "#F59E0B", "#2563EB"]
    for (name, p), color in zip(roc_curves.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, p)
        auc = roc_auc_score(y_test, p)
        ax.plot(fpr, tpr, lw=2, color=color, label=f"{name}: AUC={auc:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="#CBD5E1")
    ax.set(
        xlabel="False Positive Rate (ложные тревоги)",
        ylabel="True Positive Rate (найденный фишинг)",
        title="ROC-кривые моделей URL (тест на новых доменах)",
    )
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "url_roc.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(int(v)), ha="center", va="center", fontsize=16,
                color="white" if v > cm.max() / 2 else "#0F172A")
    ax.set(
        xticks=[0, 1], yticks=[0, 1],
        xticklabels=["Легитимный", "Фишинг"],
        yticklabels=["Легитимный", "Фишинг"],
        xlabel="Предсказание", ylabel="Истина",
        title="Матрица ошибок URL-модели",
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "url_cm.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Top numeric/security feature importances
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    items = top_importance[::-1]
    labels = [FEATURE_LABELS_RU.get(k, k) for k, _ in items]
    vals = [v for _, v in items]
    ax.barh(labels, vals, color="#2563EB")
    ax.set(xlabel="Важность признака, %", title="Топ ИБ-признаков URL (CatBoost)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "url_importance.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def train_url_model() -> dict[str, Any]:
    print("=== [URL Model] Загрузка pirocheto/phishing-url ===", flush=True)
    df_tr = pd.read_parquet(RAW_DIR / "phishing_url_train.parquet")[["url", "status"]]
    df_te = pd.read_parquet(RAW_DIR / "phishing_url_test.parquet")[["url", "status"]]
    raw_df = pd.concat([df_tr, df_te], ignore_index=True)
    raw_df = raw_df.dropna(subset=["url", "status"]).drop_duplicates(subset=["url"]).reset_index(drop=True)
    raw_df["label"] = (raw_df["status"].astype(str).str.lower() == "phishing").astype(int)

    X_all = build_url_dataframe(raw_df["url"].tolist())
    y_all = raw_df["label"].to_numpy()
    groups_all = X_all["registered_domain"].to_numpy()

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    train_idx, test_idx = next(splitter.split(X_all, y_all, groups_all))

    X_train, X_test = X_all.iloc[train_idx].reset_index(drop=True), X_all.iloc[test_idx].reset_index(drop=True)
    y_train, y_test = y_all[train_idx], y_all[test_idx]
    groups_train = groups_all[train_idx]

    domain_overlap = len(set(X_train["registered_domain"]) & set(X_test["registered_domain"]))
    assert domain_overlap == 0, f"Domain leakage detected: {domain_overlap}"

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat([
        raw_df.iloc[train_idx][["url", "label"]].assign(split="train", domain=groups_all[train_idx]),
        raw_df.iloc[test_idx][["url", "label"]].assign(split="test", domain=groups_all[test_idx]),
    ], ignore_index=True).to_csv(PROCESSED_DIR / "phishing_urls_split.csv", index=False)

    gkf = GroupKFold(n_splits=5)
    results: dict[str, dict[str, Any]] = {}
    fitted: dict[str, Pipeline] = {}
    thresholds: dict[str, float] = {}
    roc_curves: dict[str, np.ndarray] = {}

    for name, pipe in _build_candidates().items():
        print(f"  Обучение {name} (5-fold GroupKFold) ...", flush=True)
        oof = cross_val_predict(
            pipe, X_train, y_train, groups=groups_train, cv=gkf, method="predict_proba", n_jobs=1
        )[:, 1]
        thr = _best_threshold(y_train, oof)
        pipe.fit(X_train, y_train)
        p_test = pipe.predict_proba(X_test)[:, 1]

        results[name] = {
            "threshold": thr,
            "cv": _metrics(y_train, oof, thr),
            "test": _metrics(y_test, p_test, thr),
        }
        fitted[name] = pipe
        thresholds[name] = thr
        roc_curves[name] = p_test
        print(f"    test: {results[name]['test']} (thr={thr})", flush=True)

    # Выбираем CatBoost (или лучшую по test ROC-AUC / F1)
    best_name = max(results.keys(), key=lambda n: (results[n]["cv"]["f1"], results[n]["cv"]["roc_auc"]))
    best_model = fitted[best_name]
    best_thr = thresholds[best_name]
    best_proba = roc_curves[best_name]
    cm = confusion_matrix(y_test, (best_proba >= best_thr).astype(int))

    # Важность числовых ИБ-признаков (из CatBoost модели для наглядности)
    cb_model = fitted["CatBoost (URL)"]
    feat_names = cb_model.named_steps["prep"].get_feature_names_out()
    cb_imp = cb_model.named_steps["clf"].get_feature_importance()
    num_imp = [
        (n.split("__", 1)[1], float(v))
        for n, v in zip(feat_names, cb_imp)
        if n.startswith("num__")
    ]
    num_imp = sorted(num_imp, key=lambda x: -x[1])[:12]

    # OOD 1: свежий фид OpenPhish (только реальные активные фишинговые ссылки)
    openphish_path = RAW_DIR / "openphish_feed.txt"
    openphish_urls = [
        line.strip()
        for line in openphish_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if line.strip().startswith("http")
    ]
    # Убираем точные совпадения доменов с обучением для честности
    train_domains = set(X_train["registered_domain"])
    openphish_unseen = [
        u for u in openphish_urls
        if extract_registered_domain(extract_host(u)) not in train_domains
    ]
    if openphish_unseen:
        X_op = build_url_dataframe(openphish_unseen)
        p_op = best_model.predict_proba(X_op)[:, 1]
        op_recall = round(float((p_op >= best_thr).mean()), 4)
        op_mean_risk = round(float(p_op.mean()), 4)
    else:
        op_recall, op_mean_risk = 0.0, 0.0

    # OOD 2: легитимные Product-лендинги из ConPro '20
    conpro_df = pd.read_csv(RAW_DIR / "conpro_bad_ads.csv")
    benign_landings = (
        conpro_df.loc[conpro_df["name"] == "Product", "landing_url"]
        .dropna()
        .astype(str)
        .drop_duplicates()
        .tolist()[:500]
    )
    if benign_landings:
        X_cp = build_url_dataframe(benign_landings)
        p_cp = best_model.predict_proba(X_cp)[:, 1]
        conpro_fp_rate = round(float((p_cp >= best_thr).mean()), 4)
    else:
        conpro_fp_rate = 0.0

    _save_plots(y_test, roc_curves, cm, num_imp)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "threshold": best_thr,
            "feature_names": URL_FEATURE_NAMES,
        },
        MODEL_PATH,
    )

    report = {
        "dataset": "pirocheto/phishing-url",
        "total_urls": int(len(raw_df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "unique_train_domains": int(X_train["registered_domain"].nunique()),
        "unique_test_domains": int(X_test["registered_domain"].nunique()),
        "domain_overlap": domain_overlap,
        "selected_model": best_name,
        "threshold": best_thr,
        "candidates": results,
        "confusion_matrix": cm.tolist(),
        "top_numeric_importance": [[k, round(v, 2)] for k, v in num_imp],
        "ood_openphish": {
            "total_feed": len(openphish_urls),
            "unseen_domains_tested": len(openphish_unseen),
            "recall": op_recall,
            "mean_risk": op_mean_risk,
        },
        "ood_conpro_product_fpr": {
            "tested": len(benign_landings),
            "false_positive_rate": conpro_fp_rate,
        },
    }
    print(f"=== [URL Model] Готово. Выбрана: {best_name} | OpenPhish recall={op_recall} ===", flush=True)
    return report


if __name__ == "__main__":
    train_url_model()
