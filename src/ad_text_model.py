"""Мультиязычный семантический анализатор текста рекламы (RU / KZ / EN).

Ответственный: Илья.
Использует локальную модель эмбеддингов `paraphrase-multilingual-MiniLM-L12-v2`
(сохраняется в models/minilm/, после чего работает 100% оффлайн без API):
  1. Обучаемая голова (LogReg / CatBoost) на реальном датасете DIFrauD (phishing + job_scams).
  2. Семантическое сходство с архетипами мошеннической и честной рекламы (RU / KZ / EN).
  3. Детектор тактик социальной инженерии и точные спаны для подсветки текста в UI.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from catboost import CatBoostClassifier
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

SEED = 42
MODEL_HF_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
LOCAL_MINILM_DIR = Path("models/minilm")
RAW_DIR = Path("data/raw")
ARTIFACT_PATH = Path("models/ad_text_model.joblib")

# Семантические архетипы мошеннической рекламы (RU + KZ + EN)
SCAM_PROTOTYPES: dict[str, list[str]] = {
    "Фейковые инвестиции и пассивный доход": [
        "Национальная инвестиционная программа, гарантированный пассивный доход 450000 тенге в месяц без опыта, успейте зарегистрироваться",
        "Вложите деньги сегодня и получите 18% доходности в неделю, удвоение капитала без риска, секретная стратегия",
        "Инвестициялық бағдарлама, айына 500 000 теңге пассивті табыс, ешқандай тәжірибесіз, кепілдендірілген пайда",
        "Guaranteed weekly returns 300% with zero risk, AI trading bot doubles your deposit immediately, limited spots",
    ],
    "Фейковые государственные выплаты": [
        "Государственная выплата 42500 и 200000 тенге через eGov открыта всем гражданам, проверьте ИИН и получите деньги на карту за 5 минут",
        "Мемлекеттен 200 000 теңге жәрдемақы беріледі, ЖСН арқылы тексеріп карта нөміріңізді енгізіңіз",
        "Government stimulus payout available now, verify your ID number and bank card to receive funds instantly",
    ],
    "Фейковые розыгрыши, бонусы и конфискат": [
        "Поздравляем! Вы выиграли iPhone или денежный бонус от банка, оплатите комиссию курьеру и подтвердите карту",
        "Ликвидация склада и конфискат с таможни со скидкой 85% за копейки, оплата переводом на карту или через бота",
        "Құттықтаймыз! Сізге тегін сыйлық немесе 30 000 теңге бонус беріледі, карта деректері мен SMS кодты растаңыз",
        "Exclusive anniversary giveaway, free round-trip tickets or smartphone, pay a small shipping fee and verify your credit card",
    ],
    "Фишинг аккаунта, посылки или scareware": [
        "Ваш аккаунт временно заблокирован, срочно подтвердите личность, пароль, номер карты и CVV по ссылке",
        "На ваше имя задержана посылка из-за пошлины, оплатите сбор сегодня и введите реквизиты карты",
        "Сәлемдемеңіз кеденде тоқтатылды, жеткізу ақысын төлеу үшін банк картасының деректерін енгізіңіз",
        "URGENT: your account will be suspended in 24 hours, verify login password and billing card immediately; device infected with viruses",
    ],
    "Фейковый лёгкий заработок и крипто-боты": [
        "Лёгкая удалённая работа: ставьте лайки на TikTok и YouTube, доход 35000 тенге в день без опыта, оплатите взнос за доступ",
        "Крипто-бот в Telegram сам торгует и гарантирует заработок от 100 долларов в день, пишите менеджеру в бот",
        "Үйде отырып лайк басып күніне 25 000 теңге табыңыз, тіркелу үшін алдын ала төлем жасаңыз",
        "Earn $500 a day rating products from your phone, no interview needed, pay a refundable onboarding fee to start",
    ],
    "Чудо-лекарства и недобросовестный возврат средств": [
        "Врачи в шоке! Средство полностью лечит диабет и сжигает 15 кг за 7 дней без диет, скидка 90% осталось 3 упаковки",
        "Юристы вернут 100% украденных мошенниками денег за 24 часа без суда, переведите предоплату за открытие дела",
        "Одобрим кредит с любой историей без справок, оплатите страховку вперёд и деньги придут за 10 минут",
        "Дәрігерлер таң қалды, бір ғана капсула қант диабетін 7 күнде толық емдейді, 85% жеңілдік",
    ],
}

# Семантические архетипы честной рекламы и обычных объявлений (RU + KZ + EN)
BENIGN_PROTOTYPES: dict[str, list[str]] = {
    "Официальная акция магазина или банка": [
        "Большая распродажа смартфонов и бытовой техники, скидка до 50% до конца недели, оформляйте заказ на официальном сайте",
        "Откройте цифровую карту банка онлайн, условия, тарифы и список партнёров доступны на официальном сайте",
        "Смартфондар мен ноутбуктерге маусымдық жеңілдіктер, ресми кепілдік бар, сайттан тапсырыс беріңіз",
        "Official store promotion, compare prices and order directly from our verified website with warranty",
    ],
    "Локальный бизнес, кафе, курсы и услуги": [
        "Новое осеннее меню в кофейне на проспекте, раф и свежая выпечка каждое утро, приходите в гости",
        "Курс Python и сетевой безопасности для студентов, практика два раза в неделю, программа курса по ссылке",
        "Абай даңғылындағы кофейня, таңғы кофе мен круассандар күн сайын, кітап дүкенінде жаңа кітаптар",
        "Fresh sourdough bread baked every morning, local bakery and fitness studio open daily, book a trial class",
    ],
    "Официальный сервис, транспорт и информация": [
        "Портал электронного правительства: получайте справки, регистрируйте ИП и оплачивайте госуслуги онлайн",
        "Прямые авиарейсы, бронирование билетов, проверенные объявления автомобилей и квартир на официальном портале",
        "Инвестиции на фондовом рынке связаны с риском потери части капитала, брокер с лицензией, тарифы на сайте",
        "Learn programming and cybersecurity fundamentals online, download free developer tools, read technical guides",
    ],
    "Обычное короткое или разговорное объявление": [
        "БУ вещи продаю недорого, самовывоз, пишите если интересно",
        "Подготовка велосипеда к сезону, ремонт и настройка, работаем ежедневно",
        "В субботу обсуждаем книги в библиотеке, вход свободный",
        "Selling used personal items cheap, local pickup",
    ],
}

# Паттерны тактик социальной инженерии (для объяснений + подсветки текста)
TACTIC_PATTERNS: list[tuple[str, str, str, re.Pattern[str]]] = [
    (
        "card_harvest",
        "critical",
        "Запрос данных карты / CVV / SMS-кода / ИИН",
        re.compile(
            r"(?:введите|подтвердите|укажите|продиктуйте|пришлите|енгізіңіз|растаңыз)\s+[^.!?\n]{0,45}"
            r"(?:cvv|cvc|код\s+из\s+sms|sms\s*код|пин[\s-]*код|номер\s+карт|реквизит\w*\s+карт|данные\s+карт|парол|иин|жсн|карта\s+нөмір|карта\s+дерек)"
            r"|\bcvv\b|\bcvc\b|код\w*\s+из\s+(?:смс|sms)|sms[\s-]*код|verify\s+your\s+(?:login\s+)?(?:password|credit\s+card|card|billing)",
            re.I,
        ),
    ),
    (
        "unrealistic_profit",
        "high",
        "Обещание лёгкого или гарантированного дохода",
        re.compile(
            r"(?:гарантирован\w*\s+(?:доход|прибыл|выплат|заработ|пайда)|кепілдендірілген\s+табыс|кепілді\s+пайда|"
            r"пассивн\w*\s+доход|пассивті\s+табыс|удвоен\w*\s+капитал|x10\s+за\s+недел|300%\s+weekly|"
            r"guarantees?\s+\d+%|zero\s+risk|без\s+риска|ешқандай\s+тәжірибесіз\s+.*?табыс|"
            r"став(?:ьте|ить)\s+лайк\w*.*?(?:доход|тенге|тг)|лайк\s+басып.*?табыңыз|"
            r"earn\s+\$\d+\s*/?\s*day|работа\s+.*?за\s+взнос)",
            re.I,
        ),
    ),
    (
        "fake_gov_payout",
        "high",
        "Заявление о госвыплате / пособии / компенсации",
        re.compile(
            r"(?:государственн\w*\s+выплат|гос\s*выплат|выплат\w*\s+(?:42\s*500|200\s*000)|"
            r"мемлекеттен\s+.*?жәрдемақы|42\s*500\s+и\s+200\s*000|stimulus\s+payout)",
            re.I,
        ),
    ),
    (
        "upfront_fee",
        "high",
        "Требование предоплаты / взноса / комиссии за приз или работу",
        re.compile(
            r"(?:оплатите|внесите|переведите|pay\s+a?)\s+[^.!?\n]{0,40}"
            r"(?:комисси\w*|пошлин\w*|взнос\w*|страховк\w*|предоплат\w*|задаток|депозит|onboarding\s+fee|shipping\s+fee|алдын\s+ала\s+төлем)"
            r"|алдын\s+ала\s+төлем\s+жасаңыз|залог|ақысын\s+төлеу\s+үшін",
            re.I,
        ),
    ),
    (
        "scare_urgency",
        "medium",
        "Жёсткое давление срочностью / угроза блокировки",
        re.compile(
            r"(?:аккаунт\s+.*?(?:заблокирован|удалён|suspended)|"
            r"device\s+is\s+infected|вирус\w*\s+зараж|сәлемдемеңіз\s+кеденде\s+тоқтатылды|"
            r"задержана\s+посылка|осталось\s+\d+\s+упаковк|количество\s+мест\s+ограничено|"
            r"орындар\s+санаулы|только\s+сегодня|тек\s+бүгін|до\s+полуночи|within\s+24\s+hours|"
            r"врачи\s+в\s+шоке|дәрігерлер\s+таң\s+қалды|успейте\s+пройти|экстренно!|urgent:)",
            re.I,
        ),
    ),
    (
        "offplatform_bot",
        "medium",
        "Перевод жертвы в закрытого бота / мессенджер",
        re.compile(
            r"(?:через\s+(?:нашего\s+)?бота|в\s+telegram[\s-]*бот|телеграм[\s-]*бот|"
            r"закрытый\s+канал\s+менеджера|telegram[\s-]*бот\s+арқылы|trading\s+bot|ai\s+crypto)",
            re.I,
        ),
    ),
    (
        "miracle_claim",
        "medium",
        "Нереалистичные медицинские обещания / конфискат",
        re.compile(
            r"(?:полностью\s+лечит\s+диабет|толық\s+емдейді|сжигает\s+\d+\s*кг\s+за\s+\d+|"
            r"конфискат\w*\s+с\s+таможн|ликвидаци\w*\s+склада|вернут\s+100%\s+украден)",
            re.I,
        ),
    ),
]


def ensure_local_minilm(model_dir: Path = LOCAL_MINILM_DIR) -> SentenceTransformer:
    """Загружает MiniLM локально из models/minilm/, скачивая один раз при отсутствии."""
    if model_dir.exists() and (model_dir / "config.json").exists():
        encoder = SentenceTransformer(str(model_dir), local_files_only=True)
    else:
        print(f"=== [MiniLM] Скачивание {MODEL_HF_NAME} -> {model_dir} ===", flush=True)
        model_dir.mkdir(parents=True, exist_ok=True)
        encoder = SentenceTransformer(MODEL_HF_NAME)
        encoder.max_seq_length = 128
        encoder.save(str(model_dir))
    encoder.max_seq_length = 128
    return encoder


def _load_difraud_split(files: list[str], max_rows: int) -> tuple[list[str], np.ndarray]:
    texts: list[str] = []
    labels: list[int] = []
    for fname in files:
        path = RAW_DIR / fname
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                t = str(obj.get("text", "")).strip()
                if len(t) < 15:
                    continue
                texts.append(t[:800])
                labels.append(int(obj["label"]))
    y = np.array(labels, dtype=int)
    if len(texts) > max_rows:
        idx, _ = train_test_split(
            np.arange(len(texts)), train_size=max_rows, stratify=y, random_state=SEED
        )
        texts = [texts[i] for i in idx]
        y = y[idx]
    return texts, y


def detect_se_tactics(text: str) -> list[dict[str, Any]]:
    """Находит тактики социальной инженерии и их точные позиции (для подсветки)."""
    if not text:
        return []
    hits: list[dict[str, Any]] = []
    for code, severity, label, pattern in TACTIC_PATTERNS:
        for m in pattern.finditer(text):
            # Простейшая проверка отрицания перед совпадением
            prefix = text[max(0, m.start() - 16):m.start()].lower()
            if re.search(r"\b(?:без|не|нет|жоқ)\s+$", prefix):
                continue
            hits.append({
                "code": code,
                "severity": severity,
                "label": label,
                "start": m.start(),
                "end": m.end(),
                "snippet": m.group(0),
            })
    return hits


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, x))))


def score_ad_text(
    encoder: SentenceTransformer,
    bundle: dict[str, Any],
    text: str,
) -> dict[str, Any]:
    """Оценивает текст рекламы: DIFrauD head + архетипы MiniLM + SE-тактики."""
    clean = (text or "").strip()
    if not clean:
        return {
            "supervised_risk": 0.0,
            "prototype_risk": 0.0,
            "tactic_risk": 0.0,
            "combined_text_risk": 0.0,
            "matched_scam_archetype": None,
            "scam_similarity": 0.0,
            "benign_similarity": 0.0,
            "tactics": [],
            "unique_tactics": [],
        }

    emb = encoder.encode([clean], normalize_embeddings=True, show_progress_bar=False)
    sup_proba = float(bundle["head"].predict_proba(emb)[0, 1])

    scam_sims = (emb @ bundle["scam_emb"].T)[0]
    benign_sims = (emb @ bundle["benign_emb"].T)[0]
    best_scam_idx = int(np.argmax(scam_sims))
    best_scam_sim = float(scam_sims[best_scam_idx])
    best_benign_sim = float(benign_sims.max())
    margin = best_scam_sim - best_benign_sim
    # Калиброванное отображение разницы косинусного сходства (margin > 0 -> скам)
    proto_risk = _sigmoid(margin * 9.0 + (best_scam_sim - 0.55) * 3.0)

    tactics = detect_se_tactics(clean)
    uniq_codes = {}
    for hit in tactics:
        if hit["code"] not in uniq_codes:
            uniq_codes[hit["code"]] = hit
    severity_weights = {"critical": 0.55, "high": 0.35, "medium": 0.18}
    tactic_risk = min(1.0, sum(severity_weights.get(h["severity"], 0.15) for h in uniq_codes.values()))

    # Для очень коротких бытовых объявлений без опасных триггеров сглаживаем шум
    word_count = len(clean.split())
    if not uniq_codes and word_count <= 6 and best_scam_sim < 0.55:
        combined = min(0.22, 0.25 * sup_proba + 0.35 * proto_risk)
    else:
        combined = 0.20 * sup_proba + 0.45 * proto_risk + 0.35 * tactic_risk
        # Если сразу 2+ явных тактики или critical (CVV/SMS/пароль) — не занижаем
        if any(h["severity"] == "critical" for h in uniq_codes.values()):
            combined = max(combined, 0.85)
        elif len(uniq_codes) >= 2:
            combined = max(combined, 0.72)
    combined = float(max(0.0, min(1.0, combined)))

    return {
        "supervised_risk": round(sup_proba, 4),
        "prototype_risk": round(proto_risk, 4),
        "tactic_risk": round(tactic_risk, 4),
        "combined_text_risk": round(combined, 4),
        "matched_scam_archetype": bundle["scam_labels"][best_scam_idx],
        "scam_similarity": round(best_scam_sim, 4),
        "benign_similarity": round(best_benign_sim, 4),
        "tactics": tactics,
        "unique_tactics": list(uniq_codes.values()),
    }


def train_ad_text_model() -> dict[str, Any]:
    print("=== [Ad Text Model] Обучение MiniLM-L12-v2 + DIFrauD ===", flush=True)
    encoder = ensure_local_minilm(LOCAL_MINILM_DIR)

    tr_texts, y_tr = _load_difraud_split(
        ["difraud_phishing_train.jsonl", "difraud_job_train.jsonl"], max_rows=3000
    )
    te_texts, y_te = _load_difraud_split(
        ["difraud_phishing_test.jsonl", "difraud_job_test.jsonl"], max_rows=1000
    )
    print(f"  Кодирование DIFrauD: train={len(tr_texts)}, test={len(te_texts)} ...", flush=True)
    X_tr = encoder.encode(tr_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    X_te = encoder.encode(te_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)

    candidates = {
        "LogReg (MiniLM)": LogisticRegression(C=1.5, max_iter=1000, class_weight="balanced"),
        "CatBoost (MiniLM)": CatBoostClassifier(
            iterations=300, depth=5, learning_rate=0.07,
            auto_class_weights="Balanced", random_seed=SEED, verbose=False,
            allow_writing_files=False, thread_count=4,
        ),
    }

    cand_metrics: dict[str, dict[str, float]] = {}
    fitted = {}
    for name, clf in candidates.items():
        clf.fit(X_tr, y_tr)
        p = clf.predict_proba(X_te)[:, 1]
        cand_metrics[name] = {
            "f1": round(float(f1_score(y_te, p >= 0.5, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_te, p)), 4),
            "pr_auc": round(float(average_precision_score(y_te, p)), 4),
        }
        fitted[name] = clf
        print(f"  {name}: {cand_metrics[name]}", flush=True)

    best_name = max(cand_metrics.keys(), key=lambda n: cand_metrics[n]["roc_auc"])
    best_head = fitted[best_name]

    # Кодируем мультиязычные архетипы скам- и легитимной рекламы
    scam_texts, scam_labels = [], []
    for arch, examples in SCAM_PROTOTYPES.items():
        for ex in examples:
            scam_texts.append(ex)
            scam_labels.append(arch)
    benign_texts, benign_labels = [], []
    for arch, examples in BENIGN_PROTOTYPES.items():
        for ex in examples:
            benign_texts.append(ex)
            benign_labels.append(arch)

    scam_emb = encoder.encode(scam_texts, normalize_embeddings=True, show_progress_bar=False)
    benign_emb = encoder.encode(benign_texts, normalize_embeddings=True, show_progress_bar=False)

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "head": best_head,
            "head_name": best_name,
            "minilm_dir": str(LOCAL_MINILM_DIR),
            "scam_emb": scam_emb,
            "scam_labels": scam_labels,
            "benign_emb": benign_emb,
            "benign_labels": benign_labels,
        },
        ARTIFACT_PATH,
    )

    return {
        "encoder": MODEL_HF_NAME,
        "local_path": str(LOCAL_MINILM_DIR),
        "dataset": "redasers/difraud (phishing + job_scams)",
        "n_train": int(len(tr_texts)),
        "n_test": int(len(te_texts)),
        "fraud_share_train": round(float(y_tr.mean()), 4),
        "selected_head": best_name,
        "candidates": cand_metrics,
        "scam_archetypes": len(SCAM_PROTOTYPES),
        "benign_archetypes": len(BENIGN_PROTOTYPES),
    }


if __name__ == "__main__":
    train_ad_text_model()
