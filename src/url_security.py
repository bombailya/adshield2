"""Модуль кибербезопасности URL и бренд-спуфинга (ответственный: Анна).

Полностью детерминированный и безопасный: ссылки НЕ открываются и не делают
сетевых запросов. Выявляет:
  - IDN / кириллические и греческие гомоглифы и punycode (`xn--`);
  - typosquatting по расстоянию Дамерау-Левенштейна к брендам РК и мира;
  - Brand-vs-Domain Mismatch (в тексте рекламы заявлен бренд, но ссылка чужая);
  - сокращатели, IP-адреса, подозрительные TLD, энтропию и фишинг-токены.
"""
from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from typing import Any
from urllib.parse import urlparse

# Реестр защищаемых брендов Казахстана и популярных международных площадок
PROTECTED_BRANDS: dict[str, dict[str, Any]] = {
    "Kaspi": {
        "official": ("kaspi.kz",),
        "tokens": ("kaspi", "каспи"),
        "labels": ("kaspi",),
    },
    "Halyk Bank": {
        "official": ("halykbank.kz", "homebank.kz"),
        "tokens": ("halyk", "халык", "халық", "homebank"),
        "labels": ("halykbank", "halyk", "homebank"),
    },
    "eGov KZ": {
        "official": ("egov.kz",),
        "tokens": ("egov", "e-gov", "егове", "егов", "электронное правительство", "электрондық үкімет"),
        "labels": ("egov",),
    },
    "КазМунайГаз": {
        "official": ("kmg.kz",),
        "tokens": ("казмунайгаз", "қазмұнайгаз", "kazmunaygas", "kmg"),
        "labels": ("kmg", "kazmunaygas"),
    },
    "Казатомпром": {
        "official": ("kazatomprom.kz",),
        "tokens": ("казатомпром", "қазатомөнеркәсіп", "kazatomprom"),
        "labels": ("kazatomprom",),
    },
    "Freedom Finance": {
        "official": ("ffin.kz", "freedom24.com", "bankffin.kz"),
        "tokens": ("freedom finance", "freedom bank", "фридом финанс", "фридом банк"),
        "labels": ("ffin", "freedom24", "freedomfinance", "bankffin"),
    },
    "ForteBank": {
        "official": ("forte.kz", "fortebank.com"),
        "tokens": ("fortebank", "forte bank", "форте банк", "фортебанк", "forte"),
        "labels": ("fortebank", "forte"),
    },
    "Казпочта": {
        "official": ("post.kz", "kazpost.kz"),
        "tokens": ("казпочт", "қазпошт", "kazpost"),
        "labels": ("kazpost", "post"),
    },
    "OLX KZ": {
        "official": ("olx.kz",),
        "tokens": ("olx", "олх"),
        "labels": ("olx",),
    },
    "Kolesa.kz": {
        "official": ("kolesa.kz",),
        "tokens": ("kolesa", "колеса"),
        "labels": ("kolesa",),
    },
    "Krisha.kz": {
        "official": ("krisha.kz",),
        "tokens": ("krisha", "крыша"),
        "labels": ("krisha",),
    },
    "Technodom": {
        "official": ("technodom.kz",),
        "tokens": ("technodom", "технодом"),
        "labels": ("technodom",),
    },
    "Sulpak": {
        "official": ("sulpak.kz",),
        "tokens": ("sulpak", "сулпак"),
        "labels": ("sulpak",),
    },
    "Wildberries": {
        "official": ("wildberries.ru", "wildberries.kz"),
        "tokens": ("wildberries", "вайлдберриз"),
        "labels": ("wildberries",),
    },
    "Ozon": {
        "official": ("ozon.ru", "ozon.kz"),
        "tokens": ("ozon", "озон"),
        "labels": ("ozon",),
    },
    "Air Astana": {
        "official": ("airastana.com",),
        "tokens": ("air astana", "эйр астана", "airastana"),
        "labels": ("airastana",),
    },
    "Meta / Instagram": {
        "official": ("meta.com", "facebook.com", "instagram.com"),
        "tokens": ("meta business", "instagram support", "facebook support"),
        "labels": ("facebook", "instagram", "meta"),
    },
}

# Символы-двойники (кириллица и греческий -> латинский ASCII)
CONFUSABLES: dict[str, str] = {
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "у": "y",
    "і": "i", "ї": "i", "ј": "j", "к": "k", "м": "m", "н": "h", "т": "t",
    "в": "b", "ѕ": "s", "ԁ": "d", "ɡ": "g", "ӏ": "l", "ԝ": "w", "ү": "y",
    "α": "a", "β": "b", "ε": "e", "η": "n", "ι": "i", "κ": "k", "μ": "m",
    "ν": "v", "ο": "o", "ρ": "p", "τ": "t", "υ": "y", "χ": "x",
}

SHORTENERS = {
    "bit.ly", "tinyurl.com", "clck.ru", "t.co", "goo.gl", "cutt.ly",
    "is.gd", "rb.gy", "shorturl.at", "vk.cc", "t.me", "wa.me", "linktr.ee",
    "tiny.cc", "surl.li", "rebrand.ly", "ow.ly", "buff.ly",
}

SUSPICIOUS_TLDS = {
    "xyz", "top", "click", "cfd", "icu", "vip", "shop", "buzz", "sbs",
    "rest", "tk", "ml", "ga", "cf", "gq", "work", "support", "loan",
    "quest", "win", "bid", "stream", "download", "zip", "mov", "example", "test",
}

MULTI_PART_TLDS = {
    "com.kz", "gov.kz", "org.kz", "edu.kz", "net.kz", "mil.kz",
    "co.uk", "org.uk", "gov.uk", "ac.uk",
    "com.au", "net.au", "org.au", "co.jp", "co.kr", "ac.th", "com.br",
    "com.ua", "com.tr", "com.cn", "co.in", "co.za", "co.nz",
}

PHISH_TOKENS = (
    "login", "signin", "verify", "verification", "secure", "security",
    "update", "confirm", "account", "wallet", "bonus", "prize", "gift",
    "claim", "pay", "payment", "oplata", "vyplata", "jerdem", "syilyq",
    "bonusy", "invest", "profit", "trade", "crypto", "dostavka", "refund",
    "appeal", "billing", "support", "password", "auth", "bank", "card",
    "customs", "parcel", "delivery", "promo-win", "free-ticket", "clean",
    "tabys", "aktiv", "dividend", "auction", "liquidation", "stok",
)

URL_FEATURE_NAMES = [
    "url_len", "host_len", "path_len", "query_len", "host_entropy",
    "path_entropy", "num_dots", "num_hyphens", "num_digits", "digit_ratio_url",
    "digit_ratio_host", "num_subdomains", "num_slashes", "num_params",
    "has_at", "has_ip", "is_https", "https_in_host", "has_punycode",
    "has_homoglyph", "is_shortener", "is_suspicious_tld", "brand_spoof_flag",
    "min_brand_distance", "phish_token_count",
]

FEATURE_LABELS_RU: dict[str, str] = {
    "url_len": "Длина URL",
    "host_len": "Длина домена",
    "path_len": "Длина пути",
    "query_len": "Длина query-параметров",
    "host_entropy": "Энтропия домена (случайность)",
    "path_entropy": "Энтропия пути",
    "num_dots": "Количество точек",
    "num_hyphens": "Количество дефисов",
    "num_digits": "Количество цифр в URL",
    "digit_ratio_url": "Доля цифр в URL",
    "digit_ratio_host": "Доля цифр в домене",
    "num_subdomains": "Глубина поддоменов",
    "num_slashes": "Количество слэшей",
    "num_params": "Количество GET-параметров",
    "has_at": "Символ @ в URL",
    "has_ip": "IP-адрес вместо домена",
    "is_https": "Использование HTTPS",
    "https_in_host": "Слово https внутри домена",
    "has_punycode": "Punycode (xn--)",
    "has_homoglyph": "Гомоглифы / смешанные алфавиты",
    "is_shortener": "Сервис сокращения / мессенджер-редирект",
    "is_suspicious_tld": "Рискованная доменная зона (TLD)",
    "brand_spoof_flag": "Имитация известного бренда",
    "min_brand_distance": "Мин. дистанция до бренда",
    "phish_token_count": "Фишинг-токены в URL",
}

_VALID_TLD_RE = re.compile(r"^[a-z]{2,15}$")
_COMMON_BARE_TLDS = {
    "kz", "ru", "com", "org", "net", "io", "info", "biz", "me", "ly", "co",
    "xyz", "top", "click", "cfd", "icu", "vip", "shop", "buzz", "sbs",
    "test", "example", "app", "dev", "ai", "pro", "site", "online", "live",
    "store", "tech", "bank", "gov", "edu", "uk", "de", "fr", "tr", "ua",
}
_URL_CANDIDATE_RE = re.compile(
    r"(?:https?://[^\s<>\"')\]}]+|www\.[^\s<>\"')\]}]+|"
    r"(?<![@\w/])(?:[a-zA-Zа-яА-ЯёЁіІғҒқҚңҢөӨұҰүҮһҺ0-9-]+\.)+[a-zA-Z]{2,15}(?:/[^\s<>\"')\]}]*)?)",
    re.UNICODE,
)


def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def normalize_url_input(url: str) -> str:
    u = str(url or "").strip().strip(".,;:!?\"'()[]{}")
    if not u:
        return ""
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", u):
        u = "http://" + u
    return u


def _safe_parse(url: str):
    norm = normalize_url_input(url)
    if not norm:
        return "", None
    parsed = urlparse(norm)
    return norm, parsed


def extract_host(url: str) -> str:
    _, parsed = _safe_parse(url)
    if not parsed:
        return ""
    host = (parsed.hostname or "").lower().rstrip(".")
    return host.removeprefix("www.")


def extract_registered_domain(host: str) -> str:
    """Офлайн-извлечение eTLD+1 с поддержкой составных зон (.com.kz, .co.uk и др.)."""
    h = (host or "").lower().strip(".").removeprefix("www.")
    if not h:
        return ""
    try:
        ipaddress.ip_address(h)
        return h
    except ValueError:
        pass
    parts = [p for p in h.split(".") if p]
    if len(parts) <= 2:
        return h
    tail2 = ".".join(parts[-2:])
    if tail2 in MULTI_PART_TLDS and len(parts) >= 3:
        return ".".join(parts[-3:])
    return tail2


def normalize_confusables(text: str) -> str:
    """Заменяет кириллические и греческие гомоглифы и leet-цифры на базовую латиницу."""
    out = []
    for ch in text.lower():
        if ch in CONFUSABLES:
            out.append(CONFUSABLES[ch])
        else:
            out.append(ch)
    return "".join(out)


def _leet_normalize(label: str) -> str:
    return (
        label.replace("0", "o")
        .replace("1", "l")
        .replace("3", "e")
        .replace("4", "a")
        .replace("5", "s")
        .replace("8", "b")
    )


def detect_homoglyph(host: str) -> dict[str, Any]:
    """Проверяет домен на punycode, кириллицу/греческие гомоглифы и смешанные алфавиты."""
    h = (host or "").lower()
    has_punycode = "xn--" in h
    has_latin = bool(re.search(r"[a-z]", h))
    non_ascii_letters = [ch for ch in h if ord(ch) > 127 and ch.isalpha()]
    confusable_chars = [ch for ch in non_ascii_letters if ch in CONFUSABLES]
    mixed_script = has_latin and bool(non_ascii_letters)
    detected = has_punycode or bool(non_ascii_letters) or mixed_script
    return {
        "has_homoglyph": bool(detected),
        "has_punycode": bool(has_punycode),
        "mixed_script": bool(mixed_script),
        "confusable_chars": sorted(set(confusable_chars)),
        "normalized_host": normalize_confusables(h),
    }


def damerau_levenshtein(a: str, b: str) -> int:
    """Оптимальное выравнивание Дамерау-Левенштейна (вставка, удаление, замена, транспозиция)."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    d = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        d[i][0] = i
    for j in range(lb + 1):
        d[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(
                d[i - 1][j] + 1,
                d[i][j - 1] + 1,
                d[i - 1][j - 1] + cost,
            )
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + cost)
    return d[la][lb]


def is_official_domain(host: str, brand_name: str | None = None) -> bool:
    """Проверяет, принадлежит ли домен официальному списку (с защитой от гомоглифов)."""
    h = (host or "").lower().rstrip(".")
    if not h or any(ord(c) > 127 for c in h) or "xn--" in h:
        return False
    brands = [brand_name] if brand_name else list(PROTECTED_BRANDS.keys())
    for name in brands:
        info = PROTECTED_BRANDS.get(name)
        if not info:
            continue
        for official in info["official"]:
            if h == official or h.endswith("." + official):
                return True
    return False


def check_brand_spoofing(host: str) -> dict[str, Any]:
    """Определяет, имитирует ли домен защищаемый бренд через подстроку, leet или typosquatting."""
    h = (host or "").lower().rstrip(".").removeprefix("www.")
    if not h:
        return {"spoofed": False, "brand": None, "reason": None, "min_distance": 10}

    reg_domain = extract_registered_domain(h)
    homo = detect_homoglyph(h)
    norm_host = homo["normalized_host"]
    norm_reg = extract_registered_domain(norm_host)
    norm_parts = [p for p in re.split(r"[.-]+", norm_host) if p and len(p) >= 2]
    reg_main = norm_reg.split(".")[0] if norm_reg else ""
    reg_leet = _leet_normalize(reg_main)

    # Проверяем, является ли домен полностью официальным (без гомоглифов!)
    if not homo["has_homoglyph"] and is_official_domain(h):
        return {"spoofed": False, "brand": None, "reason": None, "min_distance": 0}

    min_dist = 10
    spoof_brand = None
    spoof_reason = None

    for brand_name, info in PROTECTED_BRANDS.items():
        # 1) Гомоглифная копия официального домена (например, kаspi.kz)
        if homo["has_homoglyph"] and any(
            norm_host == off or norm_host.endswith("." + off) for off in info["official"]
        ):
            return {
                "spoofed": True,
                "brand": brand_name,
                "reason": f"гомоглифная подмена официального домена {info['official'][0]}",
                "min_distance": 0,
            }

        # 2) Официальный бренд внутри чужого домена или поддомена
        for lbl in info["labels"]:
            # Считаем минимальную дистанцию до основного имени домена и его фрагментов
            d_main = damerau_levenshtein(reg_main, lbl)
            d_leet = damerau_levenshtein(reg_leet, lbl)
            best_d = min(d_main, d_leet)
            if len(lbl) >= 4:
                for p in norm_parts:
                    best_d = min(best_d, damerau_levenshtein(_leet_normalize(p), lbl))
            min_dist = min(min_dist, best_d)

            if len(lbl) >= 4 and (lbl in norm_host or lbl in _leet_normalize(norm_host)):
                if not is_official_domain(h, brand_name):
                    spoof_brand = brand_name
                    spoof_reason = f"бренд «{brand_name}» встроен в неофициальный домен {h}"
                    return {
                        "spoofed": True,
                        "brand": spoof_brand,
                        "reason": spoof_reason,
                        "min_distance": min(best_d, 1),
                    }
            # Точное совпадение для коротких брендов (olx, kmg)
            elif len(lbl) == 3:
                leet_parts = {_leet_normalize(p) for p in norm_parts}
                if lbl in leet_parts and not is_official_domain(h, brand_name):
                    return {
                        "spoofed": True,
                        "brand": brand_name,
                        "reason": f"бренд «{brand_name}» использован в неофициальном домене {h}",
                        "min_distance": 0,
                    }
                if best_d == 1 and reg_leet in {lbl, _leet_normalize(lbl)}:
                    pass

            # 3) Typosquatting по расстоянию Дамерау-Левенштейна
            threshold = 1 if len(lbl) <= 5 else 2
            if 0 < best_d <= threshold and not is_official_domain(h, brand_name):
                # Не путаем короткие обычные слова вроде "post"/"host" или "forte"/"force"
                if lbl == "post" and best_d == 1 and reg_main != "kazpost":
                    continue
                if lbl == "forte" and reg_main in {"force", "forth", "form", "forms", "forex"}:
                    continue
                if lbl == "ozon" and reg_main in {"zone", "open", "icon", "iron"}:
                    continue
                if lbl == "kmg" and reg_main not in {"kmg", "krng"}:
                    continue
                if spoof_brand is None:
                    spoof_brand = brand_name
                    spoof_reason = (
                        f"возможный typosquatting бренда «{brand_name}» "
                        f"(дистанция Дамерау-Левенштейна: {best_d})"
                    )

    return {
        "spoofed": spoof_brand is not None,
        "brand": spoof_brand,
        "reason": spoof_reason,
        "min_distance": int(min_dist),
    }


def extract_urls(text: str) -> list[str]:
    """Извлекает URL и голые домены (включая смешанные кириллические/латинские двойники).

    Игнорирует числа вида 2.5 и склейки кириллических слов без пробела (телефон.звоните).
    """
    if not text:
        return []
    found: list[str] = []
    seen: set[str] = set()
    for match in _URL_CANDIDATE_RE.finditer(text):
        raw = match.group(0).rstrip(".,;:!?\"')]}»")
        low = raw.lower()
        # Отсекаем обычные десятичные/версии и кириллицу без латинского TLD
        host = extract_host(raw)
        if not host or "." not in host:
            continue
        tld = host.rsplit(".", 1)[-1]
        if not _VALID_TLD_RE.match(tld):
            continue
        has_scheme = low.startswith(("http://", "https://", "www."))
        has_path = "/" in raw.removeprefix("http://").removeprefix("https://")
        if not has_scheme and not has_path:
            # Для голых доменов требуем известный TLD (и не чисто кириллический хост)
            if tld not in _COMMON_BARE_TLDS:
                continue
            if not re.search(r"[a-z]", host):
                # Если весь хост из кириллицы без схемы — это почти наверняка опечатка в предложении
                continue
        if low not in seen:
            seen.add(low)
            found.append(raw)
    return found


def find_mentioned_brands(text: str, advertiser: str = "") -> list[str]:
    """Ищет упоминания защищаемых брендов в тексте рекламы и имени рекламодателя."""
    combined = f"{advertiser or ''} {text or ''}".lower()
    mentioned = []
    for brand_name, info in PROTECTED_BRANDS.items():
        for tok in info["tokens"]:
            if len(tok) <= 4:
                if re.search(rf"(?<![\wа-яё]){re.escape(tok)}(?![\wа-яё])", combined):
                    mentioned.append(brand_name)
                    break
            elif tok in combined:
                mentioned.append(brand_name)
                break
    return mentioned


def detect_brand_mismatch(
    text: str,
    urls: list[str],
    advertiser: str = "",
) -> dict[str, Any]:
    """Проверяет несоответствие между заявленным брендом и доменами ссылок."""
    brands = find_mentioned_brands(text, advertiser)
    if not brands or not urls:
        return {
            "brands_mentioned": brands,
            "status": "none",
            "mismatch": False,
            "official_match": False,
            "details": [],
        }

    official_matches: list[str] = []
    mismatches: list[str] = []
    hosts = [extract_host(u) for u in urls if extract_host(u)]
    for brand in brands:
        info = PROTECTED_BRANDS[brand]
        # Нельзя маскировать фишинговый URL упоминанием официального домена в тексте:
        # проверяем, есть ли ХОТЯ БЫ ОДИН неофициальный хост!
        brand_official_hosts = [h for h in hosts if is_official_domain(h, brand)]
        suspicious_hosts = [h for h in hosts if not is_official_domain(h, brand)]
        # Если другой хост — официальный домен другого крупного бренда (напр. technodom.kz упоминает Kaspi),
        # и бренд не указан как имя рекламодателя — пропускаем.
        non_official_other = [
            h for h in suspicious_hosts
            if not (is_official_domain(h) and brand not in find_mentioned_brands("", advertiser))
        ]
        if non_official_other:
            bad_hosts = ", ".join(sorted(set(non_official_other)))
            mismatches.append(
                f"Заявлен бренд «{brand}» (официальный: {info['official'][0]}), "
                f"но ссылка ведёт на: {bad_hosts}"
            )
        elif brand_official_hosts:
            official_matches.append(brand)

    if mismatches:
        return {
            "brands_mentioned": brands,
            "status": "mismatch",
            "mismatch": True,
            "official_match": bool(official_matches),
            "details": mismatches,
        }
    if official_matches:
        return {
            "brands_mentioned": brands,
            "status": "official_match",
            "mismatch": False,
            "official_match": True,
            "details": [f"Домен подтверждает бренд: {', '.join(official_matches)}"],
        }
    return {
        "brands_mentioned": brands,
        "status": "none",
        "mismatch": False,
        "official_match": False,
        "details": [],
    }


def extract_url_features(url: str) -> dict[str, float]:
    """Вычисляет 25 лексических и ИБ-признаков URL без сетевых запросов."""
    norm, parsed = _safe_parse(url)
    if not parsed:
        return {name: 0.0 for name in URL_FEATURE_NAMES}

    host = (parsed.hostname or "").lower().rstrip(".")
    host_clean = host.removeprefix("www.")
    path = parsed.path or ""
    query = parsed.query or ""
    low_url = norm.lower()

    homo = detect_homoglyph(host_clean)
    spoof = check_brand_spoofing(host_clean)
    reg_domain = extract_registered_domain(homo["normalized_host"])

    has_ip = 0
    try:
        ipaddress.ip_address(host_clean)
        has_ip = 1
    except ValueError:
        pass

    tld = host_clean.rsplit(".", 1)[-1] if "." in host_clean else ""
    num_subdomains = 0
    if not has_ip and host_clean and reg_domain:
        prefix = host_clean[: -(len(reg_domain) + 1)] if host_clean.endswith("." + reg_domain) else ""
        num_subdomains = len([p for p in prefix.split(".") if p]) if prefix else 0

    digits_url = sum(c.isdigit() for c in norm)
    digits_host = sum(c.isdigit() for c in host_clean)
    norm_no_scheme = re.sub(r"^https?://", "", homo["normalized_host"] + path + ("?" + query if query else ""))
    phish_hits = sum(1 for tok in PHISH_TOKENS if tok in norm_no_scheme.lower())

    return {
        "url_len": float(len(norm)),
        "host_len": float(len(host_clean)),
        "path_len": float(len(path)),
        "query_len": float(len(query)),
        "host_entropy": round(_shannon_entropy(host_clean), 4),
        "path_entropy": round(_shannon_entropy(path), 4),
        "num_dots": float(norm.count(".")),
        "num_hyphens": float(norm.count("-")),
        "num_digits": float(digits_url),
        "digit_ratio_url": round(digits_url / max(1, len(norm)), 4),
        "digit_ratio_host": round(digits_host / max(1, len(host_clean)), 4),
        "num_subdomains": float(num_subdomains),
        "num_slashes": float(norm.count("/")),
        "num_params": float(len([p for p in query.split("&") if p])) if query else 0.0,
        "has_at": float("@" in norm),
        "has_ip": float(has_ip),
        "is_https": float(low_url.startswith("https://")),
        "https_in_host": float("https" in host_clean or "http" in host_clean),
        "has_punycode": float(homo["has_punycode"]),
        "has_homoglyph": float(homo["has_homoglyph"]),
        "is_shortener": float(reg_domain in SHORTENERS or host_clean in SHORTENERS),
        "is_suspicious_tld": float(tld in SUSPICIOUS_TLDS),
        "brand_spoof_flag": float(spoof["spoofed"]),
        "min_brand_distance": float(spoof["min_distance"]),
        "phish_token_count": float(phish_hits),
    }


def inspect_url(url: str) -> dict[str, Any]:
    """Полный человекочитаемый ИБ-аудит одной ссылки."""
    norm, parsed = _safe_parse(url)
    host = extract_host(norm)
    reg_domain = extract_registered_domain(host)
    homo = detect_homoglyph(host)
    spoof = check_brand_spoofing(host)
    feats = extract_url_features(norm)
    official = (not homo["has_homoglyph"]) and is_official_domain(host)

    findings: list[dict[str, str]] = []
    if homo["has_homoglyph"]:
        chars = ", ".join(homo["confusable_chars"]) if homo["confusable_chars"] else "punycode/IDN"
        findings.append({
            "severity": "critical",
            "title": "Подмена символов (гомоглифы / IDN)",
            "detail": f"В домене «{host}» обнаружены нелатинские или punycode-символы ({chars}).",
        })
    if spoof["spoofed"]:
        findings.append({
            "severity": "critical",
            "title": f"Имитация бренда «{spoof['brand']}»",
            "detail": str(spoof["reason"]),
        })
    if feats["has_ip"]:
        findings.append({
            "severity": "high",
            "title": "IP-адрес вместо домена",
            "detail": f"Ссылка ведёт напрямую на IP ({host}), что нетипично для легитимной рекламы.",
        })
    if feats["has_at"]:
        findings.append({
            "severity": "high",
            "title": "Обфускация через символ @",
            "detail": "Часть URL до «@» маскирует реальный домен перехода.",
        })
    if feats["is_shortener"]:
        findings.append({
            "severity": "medium",
            "title": "Сокращатель ссылки / редирект в мессенджер",
            "detail": f"Сервис «{reg_domain}» скрывает конечную посадочную страницу.",
        })
    if feats["is_suspicious_tld"]:
        tld = host.rsplit(".", 1)[-1] if "." in host else ""
        findings.append({
            "severity": "medium",
            "title": f"Рискованная доменная зона .{tld}",
            "detail": "Эта зона часто используется для однодневных рекламных фишинг-кампаний.",
        })
    if feats["https_in_host"]:
        findings.append({
            "severity": "high",
            "title": "Ложный токен «http/https» в имени домена",
            "detail": "Приём социальной инженерии для имитации защищённого соединения.",
        })
    if feats["num_subdomains"] >= 3:
        findings.append({
            "severity": "medium",
            "title": "Глубокая вложенность поддоменов",
            "detail": f"Обнаружено поддоменов: {int(feats['num_subdomains'])}.",
        })
    if feats["phish_token_count"] >= 2:
        findings.append({
            "severity": "medium",
            "title": "Фишинг-ключевые слова в адресе",
            "detail": f"В URL найдено подозрительных токенов: {int(feats['phish_token_count'])}.",
        })
    if official:
        findings.append({
            "severity": "safe",
            "title": "Официальный домен из реестра",
            "detail": f"Домен «{reg_domain}» подтверждён как официальный (гомоглифов нет).",
        })

    return {
        "url": url,
        "normalized_url": norm,
        "host": host,
        "registered_domain": reg_domain,
        "is_official": official,
        "homoglyph": homo,
        "brand_spoof": spoof,
        "features": feats,
        "findings": findings,
    }
