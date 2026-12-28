"""Единый движок анализа AdShield KZ (ответственный: Аян).

Объединяет три независимых движка:
  1) URL Security + ML phishing model (url_security.py + url_model.joblib);
  2) Multilingual MiniLM semantic text + SE tactics (ad_text_model.joblib);
  3) Brand-vs-Domain Mismatch инвариант;
плюс специализированную модель фейковых вакансий EMSCAD (job_model.joblib).
"""
from __future__ import annotations

import gc
import html
import re
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import torch
from catboost import Pool
from sentence_transformers import SentenceTransformer

from src.ad_text_model import MODEL_HF_NAME, score_ad_text
from src.job_model import JOB_FEATURE_LABELS_RU, prepare_job_df
from src.url_model import build_url_dataframe
from src.url_security import (
    FEATURE_LABELS_RU,
    URL_FEATURE_NAMES,
    detect_brand_mismatch,
    extract_urls,
    inspect_url,
)

ADVICE_MAP: dict[str, str] = {
    "homoglyph": "Не переходите по ссылке: в домене подменены символы (кириллица / IDN / punycode).",
    "brand_spoof": "Домен имитирует известный бренд. Введите официальный адрес сайта вручную в браузере.",
    "brand_mismatch": "В рекламе заявлен крупный бренд, но ссылка ведёт на сторонний домен — типичный признак таргет-скама.",
    "url_ml": "Ссылка по структуре похожа на фишинговую страницу. Не вводите там логин, ИИН или данные карты.",
    "shortener": "Сокращённая ссылка или бот скрывают конечный адрес. Не отправляйте деньги и личные данные вслепую.",
    "card_harvest": "Настоящие банки, eGov и службы доставки не запрашивают CVV, пароль или SMS-код через рекламу.",
    "unrealistic_profit": "Гарантированный высокий пассивный доход «без риска» — классический маркер финансовой пирамиды.",
    "fake_gov_payout": "Проверяйте любые госвыплаты и пособия только напрямую на официальном портале egov.kz.",
    "upfront_fee": "Не оплачивайте комиссию, страховку или взнос вперёд за приз, кредит или трудоустройство.",
    "scare_urgency": "Не принимайте решение в спешке: мошенники специально давят срочностью или угрозой блокировки.",
    "offplatform_bot": "Переход в закрытого Telegram-бота лишает вас защиты площадки — будьте особенно осторожны.",
    "miracle_claim": "Нереалистичные обещания мгновенного излечения или «конфиската за копейки» типичны для скам-рекламы.",
}


def load_bundle(base_dir: str | Path = ".") -> dict[str, Any]:
    """Загружает модели: локальный models/minilm/ (оффлайн) или HF Hub (Streamlit Cloud)."""
    torch.set_num_threads(2)
    base = Path(base_dir)
    ad_text = joblib.load(base / "models" / "ad_text_model.joblib")
    minilm_path = base / "models" / "minilm"
    if (minilm_path / "config.json").exists():
        encoder = SentenceTransformer(str(minilm_path), local_files_only=True)
    else:
        encoder = SentenceTransformer(MODEL_HF_NAME)
    encoder.max_seq_length = 128
    gc.collect()
    return {
        "url_bundle": joblib.load(base / "models" / "url_model.joblib"),
        "job_bundle": joblib.load(base / "models" / "job_model.joblib"),
        "ad_text_bundle": ad_text,
        "encoder": encoder,
    }


def _verdict(score: float) -> tuple[str, str]:
    if score >= 0.65:
        return "Высокий риск мошенничества", "high"
    if score >= 0.35:
        return "Подозрительно — нужна проверка", "medium"
    return "Низкий риск", "low"


def _numeric_url_shap(url_bundle: dict[str, Any], df_one: pd.DataFrame) -> list[tuple[str, float]]:
    """Возвращает вклад только понятных числовых ИБ-признаков URL (без шума n-грамм)."""
    pipe = url_bundle["model"]
    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    if not hasattr(clf, "get_feature_importance"):
        return []
    X_tr = prep.transform(df_one)
    shap = clf.get_feature_importance(Pool(X_tr), type="ShapValues")[0][:-1]
    names = prep.get_feature_names_out()
    out = []
    for n, val in zip(names, shap):
        if n.startswith("num__"):
            key = n.split("__", 1)[1]
            out.append((FEATURE_LABELS_RU.get(key, key), round(float(val), 4)))
    out.sort(key=lambda x: -abs(x[1]))
    return out[:8]


def analyze_url_only(bundle: dict[str, Any], raw_url: str) -> dict[str, Any]:
    """Глубокий ИБ + ML разбор одной рекламной ссылки."""
    clean_url = str(raw_url or "").strip()
    if not clean_url:
        return {"error": "Введите URL для проверки."}

    audit = inspect_url(clean_url)
    df_one = build_url_dataframe([clean_url])
    url_bundle = bundle["url_bundle"]
    ml_proba = float(url_bundle["model"].predict_proba(df_one)[0, 1])

    # Жёсткие ИБ-инварианты усиливают ML-оценку
    effective_risk = ml_proba
    if audit["homoglyph"]["has_homoglyph"]:
        effective_risk = max(effective_risk, 0.90)
    if audit["brand_spoof"]["spoofed"]:
        effective_risk = max(effective_risk, 0.88)
    if audit["features"]["has_ip"] and audit["features"]["phish_token_count"] >= 1:
        effective_risk = max(effective_risk, 0.82)
    if audit["is_official"] and not audit["homoglyph"]["has_homoglyph"]:
        effective_risk = min(effective_risk, 0.08)

    label, level = _verdict(effective_risk)
    shap_items = _numeric_url_shap(url_bundle, df_one)
    return {
        "url": clean_url,
        "ml_probability": round(ml_proba, 4),
        "risk_score": round(effective_risk, 4),
        "verdict": label,
        "level": level,
        "audit": audit,
        "shap_features": shap_items,
    }


def _merge_spans(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Объединяет/отфильтровывает пересекающиеся спаны подсветки."""
    priority = {"critical": 3, "high": 2, "medium": 1}
    ordered = sorted(spans, key=lambda s: (-priority.get(s["severity"], 0), s["start"], -(s["end"] - s["start"])))
    accepted: list[dict[str, Any]] = []
    for sp in ordered:
        if any(not (sp["end"] <= a["start"] or sp["start"] >= a["end"]) for a in accepted):
            continue
        accepted.append(sp)
    return sorted(accepted, key=lambda s: s["start"])


def render_highlighted_html(text: str, spans: list[dict[str, Any]]) -> str:
    """XSS-безопасная подсветка опасных фрагментов внутри текста рекламы."""
    raw = str(text or "")
    if not raw:
        return ""
    colors = {
        "critical": ("#FEE2E2", "#991B1B", "#EF4444"),
        "high": ("#FFEDD5", "#9A3412", "#F97316"),
        "medium": ("#FEF9C3", "#854D0E", "#EAB308"),
    }
    merged = _merge_spans(spans)
    pieces: list[str] = []
    cursor = 0
    for sp in merged:
        s, e = max(0, sp["start"]), min(len(raw), sp["end"])
        if s < cursor or s >= e:
            continue
        if s > cursor:
            pieces.append(html.escape(raw[cursor:s]))
        bg, fg, bd = colors.get(sp["severity"], colors["medium"])
        tip = html.escape(sp["label"], quote=True)
        seg = html.escape(raw[s:e])
        pieces.append(
            f'<mark title="{tip}" style="background:{bg};color:{fg};'
            f'border-bottom:2px solid {bd};padding:1px 4px;border-radius:4px;">{seg}</mark>'
        )
        cursor = e
    if cursor < len(raw):
        pieces.append(html.escape(raw[cursor:]))
    return "".join(pieces).replace("\n", "<br>")


def analyze_ad(
    bundle: dict[str, Any],
    text: str,
    url: str = "",
    advertiser: str = "",
    platform: str = "Instagram / Meta Ads",
) -> dict[str, Any]:
    """Полный 3-движковый анализ онлайн-рекламы."""
    clean_text = str(text or "").strip()
    explicit_url = str(url or "").strip()
    if pd.isna(url):
        explicit_url = ""
    if pd.isna(advertiser):
        advertiser = ""
    if pd.isna(text):
        clean_text = ""

    urls_in_text = extract_urls(clean_text)
    all_urls: list[str] = []
    seen_low: set[str] = set()
    for u in ([explicit_url] if explicit_url else []) + urls_in_text:
        u_clean = u.strip()
        if u_clean and u_clean.lower() not in seen_low:
            seen_low.add(u_clean.lower())
            all_urls.append(u_clean)

    # Движок 1: URL Security + ML phishing
    url_results = [analyze_url_only(bundle, u) for u in all_urls]
    url_risk = max((r["risk_score"] for r in url_results), default=0.0)
    any_homoglyph = any(r["audit"]["homoglyph"]["has_homoglyph"] for r in url_results)
    any_spoof = any(r["audit"]["brand_spoof"]["spoofed"] for r in url_results)
    any_shortener = any(r["audit"]["features"]["is_shortener"] for r in url_results)
    any_official_url = any(r["audit"]["is_official"] for r in url_results)

    # Движок 2: MiniLM + архетипы + тактики соц. инженерии
    text_res = score_ad_text(bundle["encoder"], bundle["ad_text_bundle"], clean_text)
    text_risk = float(text_res["combined_text_risk"])

    # Движок 3: Brand-vs-Domain Mismatch
    mismatch = detect_brand_mismatch(clean_text, all_urls, str(advertiser or ""))
    brand_risk = 0.92 if mismatch["mismatch"] else 0.0

    # Сборка причин с числовым вкладом (только реальные сработавшие сигналы!)
    factors: list[dict[str, Any]] = []
    advice_keys: list[str] = []

    if mismatch["mismatch"]:
        for d in mismatch["details"]:
            factors.append({"label": d, "impact": 0.45, "severity": "critical", "source": "Brand Check"})
        advice_keys.append("brand_mismatch")
    if any_homoglyph:
        factors.append({
            "label": "Обнаружены гомоглифы / punycode в адресе ссылки",
            "impact": 0.42, "severity": "critical", "source": "URL Security",
        })
        advice_keys.append("homoglyph")
    if any_spoof:
        for r in url_results:
            if r["audit"]["brand_spoof"]["spoofed"]:
                factors.append({
                    "label": f"Подмена бренда: {r['audit']['brand_spoof']['reason']}",
                    "impact": 0.40, "severity": "critical", "source": "URL Security",
                })
        advice_keys.append("brand_spoof")
    if url_results:
        max_url = max(url_results, key=lambda r: r["ml_probability"])
        if max_url["ml_probability"] >= 0.45 and not max_url["audit"]["is_official"]:
            factors.append({
                "label": f"ML-модель URL: высокий риск фишинга ({max_url['ml_probability']:.0%}) для {max_url['audit']['registered_domain']}",
                "impact": round(0.32 * max_url["ml_probability"], 3),
                "severity": "high" if max_url["ml_probability"] >= 0.65 else "medium",
                "source": "URL ML",
            })
            advice_keys.append("url_ml")
        if any_shortener:
            factors.append({
                "label": "Используется сокращатель ссылки или редирект в мессенджер",
                "impact": 0.16, "severity": "medium", "source": "URL Security",
            })
            advice_keys.append("shortener")

    for tac in text_res["unique_tactics"]:
        imp = {"critical": 0.38, "high": 0.24, "medium": 0.13}.get(tac["severity"], 0.12)
        factors.append({
            "label": f"Тактика в тексте: {tac['label']}",
            "impact": imp,
            "severity": tac["severity"],
            "source": "SE Tactics",
        })
        advice_keys.append(tac["code"])

    if text_res["prototype_risk"] >= 0.60 and text_res["scam_similarity"] >= 0.48:
        factors.append({
            "label": (
                f"Семантика MiniLM близка к схеме «{text_res['matched_scam_archetype']}» "
                f"(сходство {text_res['scam_similarity']:.2f} vs честное {text_res['benign_similarity']:.2f})"
            ),
            "impact": round(0.28 * text_res["prototype_risk"], 3),
            "severity": "high" if text_res["prototype_risk"] >= 0.75 else "medium",
            "source": "MiniLM NLP",
        })

    if mismatch["official_match"] and not mismatch["mismatch"] and not any_homoglyph and not any_spoof:
        factors.append({
            "label": f"Домен подтверждает заявленный бренд: {', '.join(mismatch['brands_mentioned'])}",
            "impact": -0.35,
            "severity": "safe",
            "source": "Brand Check",
        })
    elif any_official_url and not mismatch["mismatch"] and not any_homoglyph and not any_spoof:
        factors.append({
            "label": "Ссылка ведёт на подтверждённый официальный домен",
            "impact": -0.25,
            "severity": "safe",
            "source": "URL Security",
        })

    # Итоговое слияние рисков
    has_critical_tactic = any(t["severity"] == "critical" for t in text_res["unique_tactics"])
    has_high_tactic = any(t["severity"] == "high" for t in text_res["unique_tactics"])

    if not all_urls:
        final_score = text_risk
    else:
        final_score = max(
            0.50 * url_risk + 0.50 * text_risk,
            0.88 * brand_risk if mismatch["mismatch"] else 0.0,
            0.90 if (any_homoglyph or any_spoof) else 0.0,
            0.82 * text_risk if has_critical_tactic else 0.0,
        )
        # Если ссылка точно ведёт на официальный домен бренда и нет фишинг-триггеров (CVV/пароль/выплата)
        if (
            mismatch["official_match"]
            and not mismatch["mismatch"]
            and not any_homoglyph
            and not any_spoof
            and not has_critical_tactic
            and not has_high_tactic
        ):
            final_score = min(final_score, 0.22)
        # Если бренд-несоответствие + подозрительный текст или сокращатель — гарантированно высокий риск
        elif mismatch["mismatch"] and (text_risk >= 0.40 or any_shortener or url_risk >= 0.45):
            final_score = max(final_score, 0.85)
        elif any_shortener and text_risk >= 0.55:
            final_score = max(final_score, 0.78)

    final_score = float(max(0.0, min(1.0, final_score)))
    verdict, level = _verdict(final_score)

    # Спаны подсветки в тексте (SE-тактики + подозрительные URL внутри текста)
    spans: list[dict[str, Any]] = [
        {"start": t["start"], "end": t["end"], "severity": t["severity"], "label": t["label"]}
        for t in text_res["tactics"]
    ]
    for r in url_results:
        if r["risk_score"] >= 0.45 or r["audit"]["homoglyph"]["has_homoglyph"] or r["audit"]["brand_spoof"]["spoofed"]:
            u_raw = r["url"]
            for m in re.finditer(re.escape(u_raw), clean_text, flags=re.I):
                spans.append({
                    "start": m.start(),
                    "end": m.end(),
                    "severity": "critical" if (r["audit"]["homoglyph"]["has_homoglyph"] or r["audit"]["brand_spoof"]["spoofed"]) else "high",
                    "label": f"Опасная ссылка ({r['risk_score']:.0%} риска)",
                })

    seen_adv: set[str] = set()
    advice: list[str] = []
    for k in advice_keys:
        if k in ADVICE_MAP and k not in seen_adv:
            seen_adv.add(k)
            advice.append(ADVICE_MAP[k])

    factors_sorted = sorted(factors, key=lambda x: -abs(x["impact"]))
    return {
        "platform": platform,
        "risk_score": round(final_score, 4),
        "verdict": verdict,
        "level": level,
        "subscores": {
            "url_risk": round(url_risk, 4),
            "text_risk": round(text_risk, 4),
            "brand_risk": round(brand_risk, 4),
        },
        "urls": all_urls,
        "url_results": url_results,
        "text_analysis": text_res,
        "brand_check": mismatch,
        "factors": factors_sorted,
        "spans": spans,
        "highlighted_html": render_highlighted_html(clean_text, spans),
        "advice": advice[:5],
    }


def analyze_job_ad(bundle: dict[str, Any], job: dict[str, Any]) -> dict[str, Any]:
    """Проверка рекламной вакансии обученной EMSCAD-моделью."""
    job_bundle = bundle["job_bundle"]
    pipe = job_bundle["model"]
    df_one = prepare_job_df(pd.DataFrame([job]))
    proba = float(pipe.predict_proba(df_one)[0, 1])
    thr = float(job_bundle["threshold"])

    if proba >= max(thr, 0.50):
        verdict, level = "Высокий риск фейковой вакансии", "high"
    elif proba >= thr * 0.6:
        verdict, level = "Подозрительно — нужна проверка работодателя", "medium"
    else:
        verdict, level = "Низкий риск", "low"

    shap_reasons: list[tuple[str, float]] = []
    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    if hasattr(clf, "get_feature_importance"):
        X_tr = prep.transform(df_one)
        shap = clf.get_feature_importance(Pool(X_tr), type="ShapValues")[0][:-1]
        for n, val in zip(prep.get_feature_names_out(), shap):
            if n.startswith("num__"):
                k = n.split("__", 1)[1]
                shap_reasons.append((JOB_FEATURE_LABELS_RU.get(k, k), round(float(val), 4)))
        shap_reasons.sort(key=lambda x: -abs(x[1]))

    return {
        "probability": round(proba, 4),
        "threshold": thr,
        "verdict": verdict,
        "level": level,
        "shap_features": shap_reasons[:8],
    }


def analyze_batch_df(bundle: dict[str, Any], df: pd.DataFrame) -> pd.DataFrame:
    """Безопасная пакетная проверка CSV (не падает на NaN, пустых URL и отсутствующих опц. колонках)."""
    out = df.copy()
    verdicts, scores, url_scores, text_scores, brand_flags = [], [], [], [], []
    for row in out.to_dict("records"):
        res = analyze_ad(
            bundle,
            text="" if pd.isna(row.get("text", "")) else str(row.get("text", "")),
            url="" if pd.isna(row.get("url", "")) else str(row.get("url", "")),
            advertiser="" if pd.isna(row.get("advertiser", "")) else str(row.get("advertiser", "")),
            platform="" if pd.isna(row.get("platform", "")) else str(row.get("platform", "")),
        )
        verdicts.append(res["verdict"])
        scores.append(round(res["risk_score"] * 100, 1))
        url_scores.append(round(res["subscores"]["url_risk"] * 100, 1))
        text_scores.append(round(res["subscores"]["text_risk"] * 100, 1))
        brand_flags.append("Да" if res["brand_check"]["mismatch"] else "Нет")

    out.insert(0, "Вердикт", verdicts)
    out.insert(1, "Риск, %", scores)
    out.insert(2, "URL, %", url_scores)
    out.insert(3, "Текст, %", text_scores)
    out.insert(4, "Подмена бренда", brand_flags)
    return out
