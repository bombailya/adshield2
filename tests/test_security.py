"""Тесты ИБ-модуля src/url_security.py и защиты от XSS (ответственный: Анна)."""
import pytest

from src.analyzer import render_highlighted_html
from src.url_security import (
    check_brand_spoofing,
    damerau_levenshtein,
    detect_brand_mismatch,
    detect_homoglyph,
    extract_registered_domain,
    extract_urls,
    inspect_url,
    is_official_domain,
)


def test_homoglyph_cyrillic_kaspi():
    # 'а' в kаspi.kz — кириллическая U+0430!
    fake_host = "kаspi.kz"
    res = detect_homoglyph(fake_host)
    assert res["has_homoglyph"] is True
    assert res["mixed_script"] is True
    assert "а" in res["confusable_chars"]
    assert not is_official_domain(fake_host, "Kaspi")
    spoof = check_brand_spoofing(fake_host)
    assert spoof["spoofed"] is True and spoof["brand"] == "Kaspi"


def test_punycode_detection():
    res = detect_homoglyph("xn--kaspi-8ve.kz")
    assert res["has_punycode"] is True
    assert res["has_homoglyph"] is True


@pytest.mark.parametrize("domain,expected_brand", [
    ("0lx-dostavka-prize.example", "OLX KZ"),
    ("egov-vyplata2026.example", "eGov KZ"),
    ("kaspi-profit-kz.example", "Kaspi"),
    ("kasp1.kz", "Kaspi"),
    ("halyk-invest-pro.test", "Halyk Bank"),
    ("kazatomprom-dividends.test", "Казатомпром"),
])
def test_brand_spoofing_detected(domain, expected_brand):
    res = check_brand_spoofing(domain)
    assert res["spoofed"] is True
    assert res["brand"] == expected_brand


@pytest.mark.parametrize("domain", [
    "kaspi.kz", "www.kaspi.kz", "halykbank.kz", "egov.kz", "technodom.kz", "airastana.com", "post.kz",
])
def test_official_domains_are_clean(domain):
    assert is_official_domain(domain) is True
    assert check_brand_spoofing(domain)["spoofed"] is False


def test_registered_domain_multipart_tld():
    assert extract_registered_domain("login.bank.com.kz") == "bank.com.kz"
    assert extract_registered_domain("sub.example.co.uk") == "example.co.uk"
    assert extract_registered_domain("www.technodom.kz") == "technodom.kz"


def test_damerau_levenshtein_transposition():
    assert damerau_levenshtein("kaspi", "kapsi") == 1
    assert damerau_levenshtein("egov", "egov") == 0


def test_brand_mismatch_and_official_match():
    bad = detect_brand_mismatch(
        "Национальная программа от КазМунайГаз! Доход 500 000 тг.",
        ["https://kmg-invest-bonus.example/register"],
        advertiser="KMG Invest",
    )
    assert bad["mismatch"] is True

    good = detect_brand_mismatch(
        "Большая распродажа в Technodom! Скидка до 50% до конца недели.",
        ["https://www.technodom.kz/promo"],
        advertiser="Technodom Official",
    )
    assert good["mismatch"] is False
    assert good["official_match"] is True

    # Регрессионный тест: упоминание "Kaspi.kz" в тексте не должно скрывать фишинговый URL!
    bypass = detect_brand_mismatch(
        "Ваш аккаунт Kaspi.kz заблокирован, подтвердите карту.",
        ["https://kаspi.kz.verify-security.example/login", "Kaspi.kz"],
        advertiser="Kaspi Поддержка",
    )
    assert bypass["mismatch"] is True


def test_extract_urls_edge_cases():
    assert extract_urls("телефон новый.звоните завтра") == []
    assert extract_urls("Версия 2.5 и скидка 10.5%!") == []
    found = extract_urls("Переходите на https://kаspi.kz.example/pay или bit.ly/abc123")
    assert len(found) == 2


def test_inspect_url_ip_and_shortener():
    ip_res = inspect_url("http://185.220.101.1/login/verify")
    assert ip_res["features"]["has_ip"] == 1.0
    sh_res = inspect_url("https://bit.ly/fast-cash")
    assert sh_res["features"]["is_shortener"] == 1.0


def test_highlighted_html_escapes_xss():
    raw = '<script>alert(1)</script> введите CVV'
    html_out = render_highlighted_html(
        raw, [{"start": 27, "end": 39, "severity": "critical", "label": "CVV"}]
    )
    assert "<script>" not in html_out
    assert "&lt;script&gt;" in html_out
    assert "<mark " in html_out
