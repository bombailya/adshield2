"""Интеграционные тесты обученных моделей и единого движка анализа."""
import json
from pathlib import Path

import pandas as pd
import pytest

from src.analyzer import analyze_ad, analyze_batch_df, analyze_job_ad, analyze_url_only, load_bundle


@pytest.fixture(scope="session")
def bundle():
    return load_bundle(".")


def test_url_model_phishing_vs_official(bundle):
    bad = analyze_url_only(bundle, "https://kаspi.kz.verify-security.example/login")
    good = analyze_url_only(bundle, "https://kaspi.kz/shop/")
    assert bad["risk_score"] >= 0.80
    assert good["risk_score"] <= 0.25


def test_ad_scam_detection_ru_kz_en(bundle):
    ru_scam = analyze_ad(
        bundle,
        text="Национальная программа от КазМунайГаз! Пассивный доход 450 000 тг в месяц без опыта. Только сегодня!",
        url="https://kmg-invest-bonus.example/register",
        advertiser="KMG Invest Official",
    )
    kz_scam = analyze_ad(
        bundle,
        text="Мемлекеттен 200 000 теңге жәрдемақы беріледі! ЖСН арқылы тексеріп, карта нөміріңізді енгізіңіз.",
        url="https://egov-jerdem.example/pay",
        advertiser="eGov Төлем KZ",
    )
    en_scam = analyze_ad(
        bundle,
        text="AI trading bot guarantees 300% weekly returns with zero risk! Deposit $250 today.",
        url="https://ai-crypto-double.test/activate",
        advertiser="Crypto Double AI",
    )
    assert ru_scam["risk_score"] >= 0.65
    assert kz_scam["risk_score"] >= 0.65
    assert en_scam["risk_score"] >= 0.65


def test_ad_honest_and_short_casual_no_false_positive(bundle):
    technodom = analyze_ad(
        bundle,
        text="Большая распродажа в Technodom! Скидка до 50% на смартфоны до конца недели.",
        url="https://www.technodom.kz/promo",
        advertiser="Technodom Official",
    )
    casual = analyze_ad(bundle, text="БУ вещи продаю, недорого", url="", advertiser="Частный продавец")
    assert technodom["risk_score"] < 0.35
    assert casual["risk_score"] < 0.35


def test_job_model_clear_cases(bundle):
    fake_job = analyze_job_ad(bundle, {
        "title": "Data Entry Remote — Earn $500/day!",
        "company_profile": "",
        "description": "No experience needed! Start immediately, work from home 1 hour a day and earn fast cash!",
        "requirements": "Phone only.",
        "benefits": "Daily payouts via wire transfer!",
        "salary_range": "$500/day",
        "has_company_logo": 0, "telecommuting": 1, "has_questions": 0,
    })
    real_job = analyze_job_ad(bundle, {
        "title": "Junior Network Security Engineer",
        "company_profile": "Established IT integrator with 150 engineers providing SOC and network architecture services.",
        "description": "Monitor SIEM dashboards, analyze IDS logs, perform routine firewall reviews, document incidents.",
        "requirements": "Degree in Information Security or Computer Science, TCP/IP, Linux, Python scripting.",
        "benefits": "Health insurance, mentorship, annual training budget.",
        "salary_range": "",
        "has_company_logo": 1, "telecommuting": 0, "has_questions": 1,
    })
    assert fake_job["probability"] > real_job["probability"]


def test_batch_csv_handles_nan_safely(bundle):
    dirty = pd.DataFrame([
        {"text": "БУ продаю шкаф", "url": None, "advertiser": float("nan")},
        {"text": float("nan"), "url": "https://egov.kz/cms/ru", "advertiser": "eGov"},
        {"text": "Kaspi дарит бонус! Введите CVV", "url": "https://kаspi-gift.example/pay", "advertiser": "Kaspi"},
    ])
    res = analyze_batch_df(bundle, dirty)
    assert len(res) == 3
    assert res["Риск, %"].iloc[2] >= 65.0
    assert res["Риск, %"].iloc[0] < 35.0


def test_saved_metrics_quality_gates():
    metrics = json.loads(Path("reports/metrics.json").read_text(encoding="utf-8"))
    u_sel = metrics["url_model"]["selected_model"]
    j_sel = metrics["job_model"]["selected_model"]
    assert metrics["url_model"]["domain_overlap"] == 0
    assert metrics["url_model"]["candidates"][u_sel]["test"]["f1"] >= 0.85
    assert metrics["job_model"]["candidates"][j_sel]["test"]["pr_auc"] >= 0.70
    assert metrics["kz_benchmark"]["f1"] >= 0.85
