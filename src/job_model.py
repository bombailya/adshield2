"""ML-модель детекции мошеннических рекламных вакансий (ответственный: Илья).

Данные: EMSCAD (17 880 реальных вакансий, 866 мошеннических = 4.84%).
Из-за сильного дисбаланса основная метрика — PR-AUC (Average Precision) и F1,
а не обманчивый Accuracy.
"""
from __future__ import annotations

import re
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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
RAW_PATH = Path("data/raw/emscad_jobs.csv")
FIG_DIR = Path("reports/figures")
MODEL_PATH = Path("models/job_model.joblib")

JOB_NUMERIC = [
    "has_company_logo",
    "has_questions",
    "telecommuting",
    "has_salary",
    "has_company_profile",
    "text_len",
    "exclamation_count",
    "has_url",
    "money_mention",
]

JOB_FEATURE_LABELS_RU = {
    "has_company_logo": "Указан логотип компании",
    "has_questions": "Есть контрольные вопросы",
    "telecommuting": "Удалённая работа",
    "has_salary": "Указана вилка зарплаты",
    "has_company_profile": "Есть описание компании",
    "text_len": "Длина текста вакансии",
    "exclamation_count": "Количество восклицательных знаков",
    "has_url": "Внешняя ссылка в тексте",
    "money_mention": "Упоминания быстрого заработка / сумм",
}

_URL_RE = re.compile(r"https?://|www\.|#URL_", re.I)
_MONEY_RE = re.compile(
    r"\$\s*\d+|\d+\s*(?:k|usd|eur|₸|тенге|тг|\$)|earn\s+\d+|per\s+day|weekly\s+pay|fast\s+cash|заработ|доход|выплат",
    re.I,
)


def prepare_job_df(df: pd.DataFrame) -> pd.DataFrame:
    """Формирует текстовое поле и 9 структурированных признаков (для train и UI)."""
    out = pd.DataFrame(index=df.index)
    text_cols = ["title", "company_profile", "description", "requirements", "benefits"]
    parts = [df.get(c, pd.Series("", index=df.index)).fillna("").astype(str) for c in text_cols]
    out["text"] = (
        parts[0] + " " + parts[1] + " " + parts[2] + " " + parts[3] + " " + parts[4]
    ).str.strip()

    def _bin(col: str) -> pd.Series:
        return pd.to_numeric(df.get(col, 0), errors="coerce").fillna(0).clip(0, 1).astype(float)

    out["has_company_logo"] = _bin("has_company_logo")
    out["has_questions"] = _bin("has_questions")
    out["telecommuting"] = _bin("telecommuting")

    sal = df.get("salary_range", pd.Series("", index=df.index)).fillna("").astype(str).str.strip()
    out["has_salary"] = (sal.str.len() > 0).astype(float)
    prof = df.get("company_profile", pd.Series("", index=df.index)).fillna("").astype(str).str.strip()
    out["has_company_profile"] = (prof.str.len() > 10).astype(float)
    out["text_len"] = out["text"].str.len().astype(float)
    out["exclamation_count"] = out["text"].str.count("!").astype(float)
    out["has_url"] = out["text"].map(lambda t: float(bool(_URL_RE.search(t))))
    out["money_mention"] = out["text"].map(lambda t: float(bool(_MONEY_RE.search(t))))
    return out


def _make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", StandardScaler(), JOB_NUMERIC),
            (
                "txt",
                TfidfVectorizer(
                    max_features=2500,
                    ngram_range=(1, 2),
                    min_df=5,
                    sublinear_tf=True,
                ),
                "text",
            ),
        ],
        sparse_threshold=0.0,
    )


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
    grid = np.arange(0.15, 0.90, 0.01)
    best_idx = int(np.argmax([f1_score(y_true, oof_proba >= t, zero_division=0) for t in grid]))
    return round(float(grid[best_idx]), 2)


def _save_plots(y_test: np.ndarray, curves: dict[str, np.ndarray], cm: np.ndarray) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    fig, ax = plt.subplots(1, 2, figsize=(10.2, 4.0))
    colors = ["#94A3B8", "#DC2626"]
    for (name, p), color in zip(curves.items(), colors):
        prec, rec, _ = precision_recall_curve(y_test, p)
        ap = average_precision_score(y_test, p)
        ax[0].plot(rec, prec, lw=2, color=color, label=f"{name}: PR-AUC={ap:.3f}")
        fpr, tpr, _ = roc_curve(y_test, p)
        auc = roc_auc_score(y_test, p)
        ax[1].plot(fpr, tpr, lw=2, color=color, label=f"{name}: ROC-AUC={auc:.3f}")
    ax[0].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall (EMSCAD, 4.8% фрода)")
    ax[0].legend(frameon=False, fontsize=9)
    ax[1].plot([0, 1], [0, 1], "--", color="#CBD5E1")
    ax[1].set(xlabel="FPR", ylabel="TPR", title="ROC-кривые (EMSCAD)")
    ax[1].legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "job_pr_roc.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    ax.imshow(cm, cmap="Oranges")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(int(v)), ha="center", va="center", fontsize=16,
                color="white" if v > cm.max() / 2 else "#0F172A")
    ax.set(
        xticks=[0, 1], yticks=[0, 1],
        xticklabels=["Честная", "Фейк-вакансия"],
        yticklabels=["Честная", "Фейк-вакансия"],
        xlabel="Предсказание", ylabel="Истина",
        title="Матрица ошибок (EMSCAD)",
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "job_cm.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def train_job_model() -> dict[str, Any]:
    print("=== [Job Model] Загрузка EMSCAD (fake_job_postings.csv) ===", flush=True)
    raw = pd.read_csv(RAW_PATH)
    raw = raw.dropna(subset=["fraudulent"]).reset_index(drop=True)
    y_all = raw["fraudulent"].astype(int).to_numpy()
    X_all = prepare_job_df(raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all, test_size=0.20, stratify=y_all, random_state=SEED
    )

    candidates = {
        "LogReg (EMSCAD)": Pipeline([
            ("prep", _make_preprocessor()),
            ("clf", LogisticRegression(max_iter=2000, C=2.0, class_weight="balanced")),
        ]),
        "CatBoost (EMSCAD)": Pipeline([
            ("prep", _make_preprocessor()),
            ("clf", CatBoostClassifier(
                iterations=350,
                depth=6,
                learning_rate=0.07,
                auto_class_weights="Balanced",
                random_seed=SEED,
                verbose=False,
                allow_writing_files=False,
                thread_count=4,
            )),
        ]),
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results: dict[str, dict[str, Any]] = {}
    fitted: dict[str, Pipeline] = {}
    thresholds: dict[str, float] = {}
    curves: dict[str, np.ndarray] = {}

    for name, pipe in candidates.items():
        print(f"  Обучение {name} (5-fold StratifiedKFold) ...", flush=True)
        oof = cross_val_predict(
            pipe, X_train, y_train, cv=skf, method="predict_proba", n_jobs=1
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
        curves[name] = p_test
        print(f"    test: {results[name]['test']} (thr={thr})", flush=True)

    best_name = max(results.keys(), key=lambda n: results[n]["cv"]["pr_auc"])
    best_model = fitted[best_name]
    best_thr = thresholds[best_name]
    best_proba = curves[best_name]
    cm = confusion_matrix(y_test, (best_proba >= best_thr).astype(int))
    _save_plots(y_test, curves, cm)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "threshold": best_thr,
            "numeric_features": JOB_NUMERIC,
        },
        MODEL_PATH,
    )

    report = {
        "dataset": "EMSCAD (victor/real-or-fake-fake-jobposting-prediction)",
        "total_jobs": int(len(raw)),
        "fraud_count": int(y_all.sum()),
        "fraud_share": round(float(y_all.mean()), 4),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "selected_model": best_name,
        "threshold": best_thr,
        "candidates": results,
        "confusion_matrix": cm.tolist(),
    }
    print(f"=== [Job Model] Готово. Выбрана: {best_name} | PR-AUC={results[best_name]['test']['pr_auc']} ===", flush=True)
    return report


if __name__ == "__main__":
    train_job_model()
