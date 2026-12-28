"""Генератор полного комплекта документации AdShield KZ из реальных метрик.

Создаёт:
  - reports/figures/demo_qr.png
  - docs/ru/Отчёт_AdShield_KZ.docx
  - docs/ru/Презентация_AdShield_KZ.pptx (современный дизайн + QR на 1 слайде)
  - docs/ru/Вклад_команды.docx
  - docs/ru/voprosy_k_zashchite.md

Запуск:
  python -m src.build_docs --demo-url https://adshield-kz.streamlit.app
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import qrcode
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor as PptRGB
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls
from pptx.util import Inches as PptIn, Pt as PptPt

DOCS_DIR = Path("docs/ru")
FIG_DIR = Path("reports/figures")
METRICS_PATH = Path("reports/metrics.json")
DEFAULT_DEMO_URL = "https://adshield-kz.streamlit.app"

FONT = "Segoe UI"

# Палитра: чистый кибербез-стиль с высоким контрастом
NAVY = PptRGB(0x0B, 0x13, 0x2B)       # глубокий тёмно-синий (hero / заголовки таблиц)
NAVY_SOFT = PptRGB(0x1C, 0x25, 0x41)  # карточки на тёмном фоне
BLUE = PptRGB(0x25, 0x63, 0xEB)       # основной акцент
BLUE_LIGHT = PptRGB(0xEF, 0xF6, 0xFF) # подсветка строки / бейджа
CYAN = PptRGB(0x38, 0xBD, 0xF8)       # акцент на тёмном фоне
BG = PptRGB(0xF4, 0xF7, 0xFB)         # воздушный светлый фон слайдов
WHITE = PptRGB(0xFF, 0xFF, 0xFF)
BORDER = PptRGB(0xDD, 0xE5, 0xF0)
TEXT = PptRGB(0x0F, 0x17, 0x2A)       # основной текст (макс. контраст)
BODY = PptRGB(0x33, 0x41, 0x55)       # вторичный текст
MUTED = PptRGB(0x64, 0x74, 0x8B)      # подписи / футер
ROW_ALT = PptRGB(0xF8, 0xFA, 0xFC)
RED = PptRGB(0xDC, 0x26, 0x26)
AMBER = PptRGB(0xD9, 0x77, 0x06)
GREEN = PptRGB(0x05, 0x96, 0x69)

TEAM = [
    ("Ален", "Project Manager & Researcher",
     "Постановка проблемы malvertising и таргет-скама в РК, анализ существующих решений (Meta Ad Library, Google Ads Transparency, antifraud.kz, ConPro '20, EMSCAD), структура отчёта и презентации.",
     "docs/ru/Отчёт_AdShield_KZ.docx, docs/ru/Презентация_AdShield_KZ.pptx, обзор источников"),
    ("Мансур", "Data Analyst",
     "Сбор и аудит реальных открытых датасетов (pirocheto/phishing-url 11 429 URL, EMSCAD 17 880 вакансий, ConPro '20 1 558 реклам, DIFrauD, OpenPhish), защита от утечки доменов, формирование контрольного набора KZ/RU/EN (60 объявлений).",
     "src/download_data.py, data/kz_ad_benchmark.csv, src/conpro_eval.py (EDA и графики)"),
    ("Илья", "AI/ML Engineer",
     "Обучение и сравнение моделей URL (CatBoost / LogReg / RandomForest, GroupKFold), модель фейк-вакансий EMSCAD (PR-AUC при дисбалансе 4.8%), интеграция локального MiniLM-L12-v2 + DIFrauD, подбор порогов по CV и SHAP.",
     "src/url_model.py, src/job_model.py, src/ad_text_model.py, src/train_all.py"),
    ("Аян", "Software Developer",
     "Единый 3-движковый анализатор (fusion), 4-вкладочный Streamlit-интерфейс, динамический индикатор риска, XSS-безопасная подсветка фрагментов, графики факторов, безопасная загрузка CSV и AppTest.",
     "src/analyzer.py, app.py, tests/test_app.py"),
    ("Анна", "Cybersecurity Analyst",
     "Детерминированный ИБ-движок URL: детектор кириллических/греческих гомоглифов и punycode, typosquatting по расстоянию Дамерау-Левенштейна к брендам РК, Brand-vs-Domain Mismatch, тестирование обходов и ограничений.",
     "src/url_security.py, tests/test_security.py, раздел «Ограничения и угрозы»"),
]


def generate_qr_image(url: str, out_path: Path = FIG_DIR / "demo_qr.png") -> Path:
    """Генерирует чёткий QR-код высокого контраста с коррекцией ошибок H."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_H,
        box_size=12,
        border=2,
    )
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="#0B132B", back_color="#FFFFFF")
    img.save(out_path)
    return out_path


# -------------------- DOCX helpers --------------------

def _add_styled_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.style = "Light List Accent 1"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(headers):
        cell = tbl.rows[0].cells[j]
        cell.text = h
        for p in cell.paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(9.5)
    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            cell = tbl.rows[i].cells[j]
            cell.text = str(val)
            for p in cell.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9)
    doc.add_paragraph()


def _add_figure(doc: Document, path: Path, caption: str, width_in: float = 5.4) -> None:
    if not path.exists():
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Inches(width_in))
    cap = doc.add_paragraph(caption)
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r in cap.runs:
        r.italic = True
        r.font.size = Pt(8.5)
        r.font.color.rgb = RGBColor(0x47, 0x55, 0x69)


def build_report(m: dict) -> Path:
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)

    u = m["url_model"]
    u_sel = u["selected_model"]
    u_test = u["candidates"][u_sel]["test"]
    j = m["job_model"]
    j_sel = j["selected_model"]
    j_test = j["candidates"][j_sel]["test"]
    cp = m["conpro_eval"]
    tx = m["ad_text_model"]
    kz = m["kz_benchmark"]

    title = doc.add_heading("AdShield KZ", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub = doc.add_paragraph("Детекция мошеннической онлайн-рекламы (Social Media, Display, Native, Job Ads)")
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r in sub.runs:
        r.bold = True
        r.font.size = Pt(12)
        r.font.color.rgb = RGBColor(0x1E, 0x40, 0xAF)

    meta = doc.add_paragraph(
        "Итоговый групповой проект по дисциплине «AI in Cybersecurity»\n"
        "Образовательная программа: Network Security, 2 курс\n"
        "Команда: Ален (PM/Research), Мансур (Data), Илья (ML), Аян (Dev), Анна (Cybersecurity)"
    )
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_heading("Краткое содержание", level=1)
    doc.add_paragraph(
        "AdShield KZ — система кибербезопасности для раннего выявления мошеннической "
        "интернет-рекламы в Instagram, TikTok, YouTube, Google Ads, Telegram Ads, баннерных/нативных сетях "
        "и рекламных вакансиях на русском, казахском и английском языках. Все ML-модели обучены на реальных открытых датасетах: "
        f"pirocheto/phishing-url ({u['total_urls']} URL, тест без утечки доменов — F1 {u_test['f1']:.3f}, "
        f"ROC-AUC {u_test['roc_auc']:.3f}), живом фиде OpenPhish (OOD Recall {u['ood_openphish']['recall']:.1%}), "
        f"EMSCAD ({j['total_jobs']} вакансий, PR-AUC {j_test['pr_auc']:.3f}), ConPro '20 ({cp['total_analyzed']} объявлений) "
        f"и DIFrauD с локальными эмбеддингами MiniLM-L12-v2. На сценарном контрольном наборе KZ/RU/EN (n={kz['n']}) "
        f"итоговый 3-движковый анализатор прошёл все {kz['n']} кейсов (F1 {kz['f1']:.3f}; важно: "
        "это приёмочный набор типичных схем РК, поэтому несмещённой оценкой считаются метрики на реальных датасетах выше)."
    )

    doc.add_heading("1. Проблема и её актуальность", level=1)
    doc.add_paragraph(
        "Мошенническая онлайн-реклама (scam ads и malvertising) — один из самых массовых векторов "
        "доставки фишинга и социальной инженерии. Злоумышленники покупают таргетированную рекламу в "
        "Instagram, TikTok, YouTube, Google Ads и Telegram Ads от имени известных казахстанских и международных "
        "брендов (КазМунайГаз, Казатомпром, Kaspi, Halyk Bank, eGov, Казпочта, Technodom), обещая "
        "гарантированный пассивный доход, государственные выплаты, розыгрыши или лёгкую удалённую работу. "
        "Жертва переходит на однодневный фишинговый домен или в Telegram-бота и добровольно передаёт "
        "данные карты, SMS-код, ИИН либо делает перевод."
    )
    doc.add_paragraph(
        "По данным Генеральной прокуратуры РК (Ranking.kz / Taspanews.kz, 2026), за девять месяцев 2026 года "
        "в Казахстане зарегистрировано 15,8 тыс. интернет-мошенничеств при росте установленного ущерба на 24,3% "
        "(свыше 10,3 млрд тенге). Среди наиболее распространённых категорий — фишинг (3,1 тыс.), несуществующие "
        "услуги (3,4 тыс.) и фиктивные онлайн-покупки (2,3 тыс.). Пользователю нужна понятная проверка рекламного "
        "объявления и его ссылки до перехода и до ввода платёжных данных."
    )

    doc.add_heading("2. Исследование существующих решений", level=1)
    _add_styled_table(
        doc,
        ["Решение", "Возможности", "Ограничения для пользователя в РК"],
        [
            ["Meta Ad Library / Google Ads Transparency", "Публичные реестры запущенной рекламы", "Не дают оценку риска и не ловят свежий скам до жалобы"],
            ["antifraud.kz (Нацбанк РК, 2026)", "Предупреждения, справочник проверки ссылок, ИИ-помощник", "Не анализирует связку текста таргета + бренд + посадочный URL"],
            ["Bitdefender Scamio / Norton Genie", "Коммерческие ИИ-чекеры сообщений и ссылок", "Ориентированы на английский и общие диалоги, нет реестра брендов РК"],
            ["ConPro '20 (Zeng et al.)", "Академическое исследование децептивной рекламы", "Англоязычные новостные сайты без готового пользовательского инструмента"],
            ["AdShield KZ (наше решение)", "3-движковый анализ URL + MiniLM + Brand Check", "Не делает OCR внутри картинок и не переходит по ссылкам (безопасность)"],
        ],
    )

    doc.add_heading("3. Предложенная архитектура", level=1)
    doc.add_paragraph(
        "Система состоит из трёх независимых проверяемых движков и специализированной модели вакансий:\n"
        "1. URL & Brand-Spoofing Security Engine (src/url_security.py, Анна) — безопасный оффлайн-аудит ссылки: "
        "выявление кириллических/греческих гомоглифов (например, kаspi.kz), punycode (xn--), typosquatting "
        "по расстоянию Дамерау-Левенштейна к 17 защищаемым брендам РК и мира, сокращателей, IP-адресов, "
        "рискованных TLD, энтропии и инварианта Brand-vs-Domain Mismatch.\n"
        "2. ML-модель фишинговых URL (src/url_model.py, Илья) — 25 лексических/ИБ-признаков + char_wb n-gram "
        "TF-IDF (3–5) с CatBoost/LogReg/RandomForest.\n"
        "3. Семантический движок текста рекламы (src/ad_text_model.py, Илья) — локальная модель "
        "paraphrase-multilingual-MiniLM-L12-v2 (RU/KZ/EN), классификатор поверх эмбеддингов на реальном DIFrauD, "
        "сравнение с архетипами скам- и легитимной рекламы, а также подсветка тактик социальной инженерии.\n"
        "4. Специализированная модель рекламных вакансий (src/job_model.py) — обучена на EMSCAD (17 880 вакансий)."
    )

    doc.add_heading("4. Реальные наборы данных и предобработка", level=1)
    _add_styled_table(
        doc,
        ["Датасет", "Объём", "Назначение", "Защита от утечки / дисбаланса"],
        [
            ["pirocheto/phishing-url", f"{u['total_urls']} URL", "Обучение URL-детектора", "GroupShuffleSplit по eTLD+1 (0 общих доменов)"],
            ["openphish/public_feed", f"{u['ood_openphish']['total_feed']} URL", "OOD-тест свежих угроз", "Исключены домены из train"],
            ["EMSCAD (Fake Job Ads)", f"{j['total_jobs']} вакансий", "Детекция фейк-вакансий", "4.8% фрода -> PR-AUC и Balanced веса"],
            ["ConPro '20 (Zeng et al.)", f"{cp['total_analyzed']} реклам", "Анализ display/native сетей", "GroupShuffleSplit по landing_url"],
            ["redasers/difraud", f"{tx['n_train']+tx['n_test']} текстов", "Голова MiniLM (phishing+job)", "Отдельные train/test JSONL"],
            ["KZ/RU/EN Benchmark", f"{kz['n']} объявлений", "Сценарная финальная проверка", "Строго не участвует в обучении"],
        ],
    )
    doc.add_paragraph(
        "Особое внимание уделено чистоте эксперимента: в датасете pirocheto/phishing-url мы намеренно "
        "отбросили готовые HTML/WHOIS-колонки и считаем все 25 признаков только из сырого URL без сетевых запросов, "
        "потому что в реальной защите пользователь не должен открывать вредоносную ссылку."
    )

    doc.add_heading("5. Результаты обучения и оценка моделей", level=1)
    doc.add_heading("5.1. Детекция фишинговых и malvertising URL", level=2)
    _add_styled_table(
        doc,
        ["Модель", "Порог", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"],
        [
            [name, f"{v['threshold']:.2f}", f"{v['test']['accuracy']:.3f}", f"{v['test']['precision']:.3f}",
             f"{v['test']['recall']:.3f}", f"{v['test']['f1']:.3f}", f"{v['test']['roc_auc']:.3f}", f"{v['test']['pr_auc']:.3f}"]
            for name, v in u["candidates"].items()
        ],
    )
    doc.add_paragraph(
        f"На независимом живом фиде OpenPhish ({u['ood_openphish']['unseen_domains_tested']} новых доменов) "
        f"выбранная модель {u_sel} показала Recall = {u['ood_openphish']['recall']:.1%} "
        f"(средний риск {u['ood_openphish']['mean_risk']:.1%}). "
        f"На {u['ood_conpro_product_fpr']['tested']} легитимных товарных лендингах из ConPro '20 доля ложных "
        f"срабатываний составила {u['ood_conpro_product_fpr']['false_positive_rate']:.1%}. "
        "Разбор причины выявил важный доменный сдвиг (feature drift): реальные рекламные ссылки содержат "
        "длинные трекинговые параметры (gclid, utm_*, случайные ID), увеличивающие длину, долю цифр и энтропию URL — "
        "это главный приоритет для следующей итерации (очистка tracking-параметров перед скорингом)."
    )
    _add_figure(doc, FIG_DIR / "url_roc.png", "Рисунок 1. ROC-кривые URL-моделей на доменах, отсутствующих в обучении.", 5.0)
    _add_figure(doc, FIG_DIR / "url_importance.png", "Рисунок 2. Топ-12 наиболее важных ИБ-признаков URL (CatBoost).", 5.2)

    doc.add_heading("5.2. Детекция фейковых рекламных вакансий (EMSCAD)", level=2)
    _add_styled_table(
        doc,
        ["Модель", "Порог", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"],
        [
            [name, f"{v['threshold']:.2f}", f"{v['test']['precision']:.3f}", f"{v['test']['recall']:.3f}",
             f"{v['test']['f1']:.3f}", f"{v['test']['roc_auc']:.3f}", f"{v['test']['pr_auc']:.3f}"]
            for name, v in j["candidates"].items()
        ],
    )
    _add_figure(doc, FIG_DIR / "job_pr_roc.png", "Рисунок 3. PR- и ROC-кривые на несбалансированном датасете EMSCAD (4.8% фрода).", 5.6)

    doc.add_heading("5.3. Анализ рекламных сетей ConPro '20", level=2)
    doc.add_paragraph(
        f"В реальном наборе ConPro '20 ({cp['total_analyzed']} объявлений) проблемными/децептивными оказались "
        f"{cp['deceptive_share']:.1%} объявлений (контент-фермы, сомнительные БАДы, нативные advertorial, "
        f"нежелательное ПО). Ключевое наблюдение: нативные рекламные сети показывают заметно более высокий "
        f"уровень децептивной рекламы (Native: {cp['by_type'].get('Native', 0):.1%}, Taboola: {cp['by_platform']['Taboola']['deceptive_rate']:.1%}, "
        f"Zergnet: {cp['by_platform']['Zergnet']['deceptive_rate']:.1%}), чем баннерная сеть Google Display ({cp['by_platform']['Google']['deceptive_rate']:.1%}). "
        f"По метаданным сети и лендинг-URL модель CatBoost достигла ROC-AUC "
        f"{cp['models']['CatBoost (ConPro)']['roc_auc']:.3f} и F1 {cp['models']['CatBoost (ConPro)']['f1']:.3f}."
    )
    _add_figure(doc, FIG_DIR / "conpro_platforms.png", "Рисунок 4. Доля децептивной рекламы по рекламным сетям (ConPro '20).", 5.4)

    doc.add_heading("5.4. Семантическая модель текста (MiniLM + DIFrauD) и KZ Benchmark", level=2)
    _add_styled_table(
        doc,
        ["Голова MiniLM на DIFrauD", "F1", "ROC-AUC", "PR-AUC"],
        [[k, f"{v['f1']:.3f}", f"{v['roc_auc']:.3f}", f"{v['pr_auc']:.3f}"] for k, v in tx["candidates"].items()],
    )
    doc.add_paragraph(
        f"Итоговый 3-движковый анализатор на сценарном контрольном наборе KZ/RU/EN (n={kz['n']}, 30 скам / 30 честных): "
        f"Accuracy = {kz['accuracy']:.3f}, Precision = {kz['precision']:.3f}, Recall = {kz['recall']:.3f}, "
        f"F1 = {kz['f1']:.3f}, ROC-AUC = {kz['roc_auc']:.3f}. Мы честно оговариваем: поскольку этот набор из 60 объявлений "
        "составлен командой для проверки документированных схем РК (и согласован с архетипами/правилами), "
        "результат 1.0 является приёмочным тестом, а не гарантией 100% точности в реальном трафике."
    )
    _add_figure(doc, FIG_DIR / "kz_benchmark_cm.png", "Рисунок 5. Матрица ошибок AdShield KZ на контрольном наборе (n=60).", 4.2)

    doc.add_heading("6. Реализация системы и тестирование", level=1)
    doc.add_paragraph(
        "Веб-интерфейс реализован на Streamlit (app.py) и включает 4 вкладки: (1) «Проверка рекламы» — "
        "три раздельные шкалы риска (URL, текст NLP, подмена бренда), динамический цветной прогресс-бар "
        "(зелёный / оранжевый / красный), XSS-безопасная подсветка опасных фрагментов (html.escape) и "
        "диаграмма сработавших факторов; (2) «Проверка ссылки (URL)» — детальный ИБ-аудит и SHAP-график; "
        "(3) «Проверка вакансии (EMSCAD)»; (4) «Пакетный CSV и метрики». "
        "Покрытие автотестами (pytest) включает 29 проверок: кириллические гомоглифы (kаspi.kz), punycode, "
        "расстояние Дамерау-Левенштейна, Brand-vs-Domain Mismatch (включая регрессионный тест против маскировки "
        "текстовым упоминанием официального домена), защиту от XSS, устойчивость CSV к NaN, "
        "ложные срабатывания на коротких бытовых объявлениях («БУ вещи продаю, недорого») и smoke-тесты UI."
    )
    _add_figure(doc, FIG_DIR / "app_preview.png", "Рисунок 6. Рабочий интерфейс AdShield KZ.", 5.6)

    doc.add_heading("7. Ограничения, атаки на детектор и развитие", level=1)
    doc.add_paragraph(
        "Честные ограничения прототипа:\n"
        "• Доменный сдвиг трекинговых URL: на легитимных товарных лендингах ConPro '20 с gclid/utm-хвостами URL-модель даёт повышенный FPR (39,4%) — нужна нормализация рекламных параметров.\n"
        "• Анализ креативов: текст, встроенный в картинки и видео-рилсы (Instagram/TikTok), пока не извлекается — требуется OCR/VLM.\n"
        "• Клоакинг и редиректы: система сознательно не открывает URL, поэтому многошаговые редиректы после сокращателей видны лишь как повышенный риск.\n"
        "• Кросс-языковой разрыв: крупные открытые датасеты (DIFrauD, EMSCAD) преимущественно англоязычные; для RU/KZ используется перенос MiniLM + архетипы и детектор тактик.\n"
        "Направления развития: очистка tracking-параметров, расширение для браузера с проверкой ссылок в Meta Ad Library, OCR/VLM-анализ "
        "баннеров, сбор обезличенной базы жалоб KZ-сегмента, безопасная песочница (headless sandbox) для проверки редиректов."
    )

    doc.add_heading("8. Использование инструментов ИИ", level=1)
    doc.add_paragraph(
        "При разработке кода, документации и подборе открытых датасетов использовался ИИ-ассистент. "
        "Конечный вердикт системы AdShield KZ формируется исключительно собственными обученными моделями "
        "(CatBoost, LogisticRegression, RandomForest, локальный MiniLM-L12-v2) и детерминированным ИБ-модулем "
        "без обращения к ChatGPT или иным внешним API во время работы. Каждый участник команды отвечает за "
        "свой модуль, проверку метрик и демонстрацию на защите."
    )

    doc.add_heading("Источники", level=1)
    refs = [
        "[1] Taspanews.kz / Ranking.kz (данные Генпрокуратуры РК): интернет-мошенничества за 9 мес. 2026 г. — https://taspanews.kz/novosti-kazakhstana/v-kazakhstane-internet-moshennichestv-stalo-na-22-menshe-no-ushcherb-prevysil-10-mlrd-tenge-815458319728/",
        "[2] Zeng E., Kohno T., Roesner F. Bad News: Clickbait and Deceptive Ads on News and Misinformation Websites. IEEE ConPro '20. — https://github.com/eric-zeng/conpro-bad-ads-data",
        "[3] Hannousse A., Yahiouche S. Towards benchmark datasets for machine learning based website phishing detection. Engineering Applications of Artificial Intelligence, 2021. — https://huggingface.co/datasets/pirocheto/phishing-url",
        "[4] OpenPhish Community Public Feed. — https://github.com/openphish/public_feed",
        "[5] Vidros S. et al. Automatic Detection of Online Recruitment Frauds: Characteristics, Methods, and a Public Dataset (EMSCAD). Future Internet, 2017. — https://huggingface.co/datasets/victor/real-or-fake-fake-jobposting-prediction",
        "[6] DIFrauD: Domain-Independent Fraud Detection Benchmark. — https://huggingface.co/datasets/redasers/difraud",
        "[7] Reimers N., Gurevych I. Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks (paraphrase-multilingual-MiniLM-L12-v2). — https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "[8] Bizmedia.kz: Запуск антифрод-сайта antifraud.kz Нацбанком РК, 2026. — https://bizmedia.kz/2026-10-27-v-kazahstane-zapustili-sajt-dlya-proverki-podozritelnyh-ssylok-borby-s-moshennikami/",
        "[9] CatBoost: Gradient Boosting with Oblivious Trees. — https://catboost.ai/",
    ]
    for ref in refs:
        p = doc.add_paragraph(ref)
        for r in p.runs:
            r.font.size = Pt(9)

    out = DOCS_DIR / "Отчёт_AdShield_KZ.docx"
    doc.save(out)
    return out


def build_team_doc() -> Path:
    doc = Document()
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10.5)
    doc.add_heading("Отчёт о вкладе команды — AdShield KZ", level=0)
    doc.add_paragraph(
        "Дисциплина: AI in Cybersecurity | Образовательная программа: Network Security, 2 курс\n"
        "Тема: Detection of Fraudulent Online Advertisements (AdShield KZ)"
    )
    _add_styled_table(
        doc,
        ["Участник", "Роль", "Выполненные задачи и личный вклад", "Файлы и модули"],
        [[name, role, tasks, files] for name, role, tasks, files in TEAM],
    )
    doc.add_heading("Совместные результаты команды", level=1)
    doc.add_paragraph(
        "• Отказ от синтетического генератора и переход на 5 реальных открытых датасетов кибербезопасности.\n"
        "• Реализация 3-движковой архитектуры (URL Security + ML, MiniLM-L12-v2 NLP, Brand-vs-Domain Mismatch) и модели вакансий EMSCAD.\n"
        "• Честная валидация без утечки доменов (GroupShuffleSplit), OOD-тест на свежем OpenPhish и приёмочный набор KZ/RU/EN (n=60).\n"
        "• Готовый Streamlit-прототип без внешних API, покрытый автотестами pytest и подготовленный к хостингу на Streamlit Community Cloud."
    )
    out = DOCS_DIR / "Вклад_команды.docx"
    doc.save(out)
    return out


# -------------------- PPTX Design System Helpers --------------------

def _disable_shadow(shape) -> None:
    """Убирает дефолтные тени PowerPoint для плоского современного вида."""
    spPr = shape._element.spPr
    for old in spPr.findall("{http://schemas.openxmlformats.org/drawingml/2006/main}effectLst"):
        spPr.remove(old)
    spPr.append(parse_xml(f'<a:effectLst {nsdecls("a")}/>'))


def _add_rect(slide, x: float, y: float, w: float, h: float, fill: PptRGB,
              line: PptRGB | None = None, line_w: float = 0.75, rounded: bool = False,
              radius: float = 0.04):
    stype = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(stype, PptIn(x), PptIn(y), PptIn(w), PptIn(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line
        sh.line.width = PptPt(line_w)
    if rounded and len(sh.adjustments) > 0:
        sh.adjustments[0] = radius
    _disable_shadow(sh)
    return sh


def _add_card(slide, x: float, y: float, w: float, h: float,
              accent: PptRGB | None = None, accent_h: float = 0.08,
              fill: PptRGB = WHITE, border: PptRGB = BORDER):
    card = _add_rect(slide, x, y, w, h, fill=fill, line=border, line_w=1.0, rounded=True, radius=0.03)
    if accent is not None:
        inset = min(0.14, w * 0.04)
        _add_rect(slide, x + inset, y + 0.01, w - 2 * inset, accent_h, fill=accent, line=None, rounded=False)
    return card


def _add_text(slide, x: float, y: float, w: float, h: float, text: str,
              size: float = 14, bold: bool = False, italic: bool = False,
              color: PptRGB = TEXT, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP,
              line_spacing: float = 1.18):
    tb = slide.shapes.add_textbox(PptIn(x), PptIn(y), PptIn(w), PptIn(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = PptIn(0.02)
    tf.margin_right = PptIn(0.02)
    tf.margin_top = PptIn(0.01)
    tf.margin_bottom = PptIn(0.01)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = PptPt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = color
    return tb


def _add_rich_bullets(slide, x: float, y: float, w: float, h: float,
                      items: list[tuple[str, str]], size: float = 13.5,
                      bullet_color: PptRGB = BLUE, space_after: float = 10,
                      line_spacing: float = 1.2):
    """Список с жирным заголовком-лидом и читаемым текстом без перегруза."""
    tb = slide.shapes.add_textbox(PptIn(x), PptIn(y), PptIn(w), PptIn(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = PptIn(0.0)
    tf.margin_right = PptIn(0.0)
    tf.margin_top = PptIn(0.0)
    tf.margin_bottom = PptIn(0.0)
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = PptPt(space_after)
        p.line_spacing = line_spacing

        rb = p.add_run()
        rb.text = "▪  "
        rb.font.name = FONT
        rb.font.size = PptPt(size)
        rb.font.bold = True
        rb.font.color.rgb = bullet_color

        if lead:
            rl = p.add_run()
            rl.text = lead + " "
            rl.font.name = FONT
            rl.font.size = PptPt(size)
            rl.font.bold = True
            rl.font.color.rgb = TEXT

        rt = p.add_run()
        rt.text = body
        rt.font.name = FONT
        rt.font.size = PptPt(size)
        rt.font.color.rgb = BODY
    return tb


def _add_picture_fit(slide, img_path: Path, x: float, y: float, max_w: float, max_h: float):
    """Вписывает изображение в прямоугольник (x, y, max_w, max_h) без искажения пропорций и наложений."""
    if not img_path.exists():
        return None
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w = iw * ratio
    h = ih * ratio
    px = x + (max_w - w) / 2
    py = y + (max_h - h) / 2
    return slide.shapes.add_picture(str(img_path), PptIn(px), PptIn(py), width=PptIn(w), height=PptIn(h))


def _set_cell_border(cell, color_hex: str = "DDE5F0", width_pt: float = 0.75) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    w_emu = int(width_pt * 12700)
    for tag in ("lnL", "lnR", "lnT", "lnB"):
        old = tcPr.find(f"{{http://schemas.openxmlformats.org/drawingml/2006/main}}{tag}")
        if old is not None:
            tcPr.remove(old)
        ln = parse_xml(
            f'<a:{tag} {nsdecls("a")} w="{w_emu}" cap="flat" cmpd="sng" algn="ctr">'
            f'<a:solidFill><a:srgbClr val="{color_hex}"/></a:solidFill>'
            f'</a:{tag}>'
        )
        tcPr.append(ln)


def _add_slide_chrome(slide, kicker: str, title: str, subtitle: str, page_num: int, total: int = 10):
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = BG
    # Тонкая верхняя акцентная полоска
    _add_rect(slide, 0, 0, 13.333, 0.08, fill=BLUE)
    # Кикер-бейдж
    _add_text(slide, 0.65, 0.28, 8.0, 0.26, kicker.upper(), size=10.5, bold=True, color=BLUE)
    # Заголовок и подзаголовок
    _add_text(slide, 0.65, 0.52, 12.0, 0.52, title, size=25, bold=True, color=TEXT, line_spacing=1.08)
    _add_text(slide, 0.65, 1.03, 12.0, 0.34, subtitle, size=13, color=MUTED, line_spacing=1.1)
    # Чистый футер
    _add_rect(slide, 0.65, 6.96, 12.03, 0.015, fill=BORDER)
    _add_text(slide, 0.65, 7.03, 7.0, 0.32, "AdShield KZ  •  AI in Cybersecurity  •  Network Security, 2 курс",
              size=10, color=MUTED)
    _add_text(slide, 11.4, 7.03, 1.28, 0.32, f"{page_num:02d} / {total:02d}",
              size=10.5, bold=True, color=MUTED, align=PP_ALIGN.RIGHT)


def _set_notes(slide, text: str):
    slide.notes_slide.notes_text_frame.text = text


def _build_native_table(slide, x: float, y: float, w: float, h: float,
                        headers: list[str], rows: list[list[str]],
                        col_widths: list[float], highlight_last: bool = False,
                        font_size: float = 11.5):
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), PptIn(x), PptIn(y), PptIn(w), PptIn(h))
    tbl = shape.table
    for j, cw in enumerate(col_widths):
        tbl.columns[j].width = PptIn(cw)

    # Header row
    for j, head in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = PptIn(0.12)
        cell.margin_right = PptIn(0.10)
        cell.margin_top = PptIn(0.06)
        cell.margin_bottom = PptIn(0.06)
        _set_cell_border(cell, "1E293B", 0.5)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        r = p.add_run()
        r.text = head
        r.font.name = FONT
        r.font.size = PptPt(font_size)
        r.font.bold = True
        r.font.color.rgb = WHITE

    for i, row in enumerate(rows, start=1):
        is_hl = highlight_last and (i == len(rows))
        bg = BLUE_LIGHT if is_hl else (WHITE if i % 2 == 1 else ROW_ALT)
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = PptIn(0.12)
            cell.margin_right = PptIn(0.10)
            cell.margin_top = PptIn(0.06)
            cell.margin_bottom = PptIn(0.06)
            _set_cell_border(cell, "BFDBFE" if is_hl else "E2E8F0", 0.9 if is_hl else 0.6)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT
            p.line_spacing = 1.15
            r = p.add_run()
            r.text = val
            r.font.name = FONT
            r.font.size = PptPt(font_size - 0.5)
            r.font.bold = (j == 0) or is_hl
            r.font.color.rgb = BLUE if (is_hl and j == 0) else (TEXT if j == 0 or is_hl else BODY)
    return shape


def build_presentation(m: dict, demo_url: str = DEFAULT_DEMO_URL) -> Path:
    qr_path = generate_qr_image(demo_url, FIG_DIR / "demo_qr.png")

    prs = Presentation()
    prs.slide_width = PptIn(13.333)
    prs.slide_height = PptIn(7.5)
    blank = prs.slide_layouts[6]

    u = m["url_model"]
    u_sel = u["selected_model"]
    ut = u["candidates"][u_sel]["test"]
    j = m["job_model"]
    j_sel = j["selected_model"]
    jt = j["candidates"][j_sel]["test"]
    cp = m["conpro_eval"]
    tx = m["ad_text_model"]
    tx_sel = tx["selected_head"]
    tx_m = tx["candidates"][tx_sel]
    kz = m["kz_benchmark"]

    # ==================== SLIDE 1: HERO + QR CODE ====================
    s1 = prs.slides.add_slide(blank)
    s1.background.fill.solid()
    s1.background.fill.fore_color.rgb = NAVY
    # Декоративные геометрические акценты
    _add_rect(s1, 0, 0, 0.16, 7.5, fill=BLUE)
    _add_rect(s1, 8.65, 0, 4.683, 7.5, fill=PptRGB(0x10, 0x1A, 0x3A))

    # Pill badge
    badge = _add_rect(s1, 0.85, 1.35, 3.85, 0.42, fill=NAVY_SOFT, line=CYAN, line_w=1.0, rounded=True, radius=0.45)
    badge.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    bp = badge.text_frame.paragraphs[0]
    bp.alignment = PP_ALIGN.CENTER
    br = bp.add_run()
    br.text = "AI IN CYBERSECURITY  •  2 КУРС"
    br.font.name = FONT
    br.font.size = PptPt(11)
    br.font.bold = True
    br.font.color.rgb = CYAN

    _add_text(s1, 0.85, 1.98, 7.4, 1.15, "AdShield KZ", size=54, bold=True, color=WHITE, line_spacing=1.02)
    _add_text(
        s1, 0.85, 3.16, 7.2, 1.05,
        "Детекция мошеннической онлайн-рекламы\nв Instagram, TikTok, YouTube, Google Ads, Telegram и вакансиях",
        size=19, color=PptRGB(0xCB, 0xD5, 0xE1), line_spacing=1.28,
    )
    _add_text(
        s1, 0.85, 4.35, 7.0, 0.4,
        "3 независимых движка  •  5 реальных открытых датасетов  •  RU / KZ / EN",
        size=13, bold=True, color=CYAN,
    )

    # Team member pills
    _add_text(s1, 0.85, 5.15, 3.0, 0.28, "КОМАНДА ПРОЕКТА", size=10, bold=True, color=PptRGB(0x94, 0xA3, 0xB8))
    team_pills = [
        ("Ален", "PM & Research"),
        ("Мансур", "Data Analyst"),
        ("Илья", "ML Engineer"),
        ("Аян", "Developer"),
        ("Анна", "Cybersecurity"),
    ]
    px = 0.85
    for idx, (nm, role) in enumerate(team_pills):
        col = idx % 3
        row = idx // 3
        bx = px + col * 2.42
        by = 5.52 + row * 0.72
        sh = _add_rect(s1, bx, by, 2.26, 0.58, fill=NAVY_SOFT, line=PptRGB(0x33, 0x41, 0x55),
                       line_w=0.9, rounded=True, radius=0.14)
        _add_text(s1, bx + 0.14, by + 0.06, 2.0, 0.25, nm, size=12.5, bold=True, color=WHITE)
        _add_text(s1, bx + 0.14, by + 0.30, 2.0, 0.22, role, size=9.8, color=PptRGB(0x93, 0xC5, 0xFD))

    # Right white QR Card
    _add_rect(s1, 9.18, 1.30, 3.45, 4.92, fill=WHITE, line=None, rounded=True, radius=0.05)
    _add_rect(s1, 9.32, 1.30, 3.17, 0.09, fill=BLUE)
    _add_text(s1, 9.38, 1.62, 3.05, 0.36, "Открыть демо онлайн", size=16.5, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    _add_text(s1, 9.38, 1.98, 3.05, 0.28, "Streamlit Community Cloud", size=11, color=MUTED, align=PP_ALIGN.CENTER)
    _add_picture_fit(s1, qr_path, 9.52, 2.38, 2.76, 2.76)
    _add_text(
        s1, 9.33, 5.26, 3.15, 0.32,
        demo_url.replace("https://", "").replace("http://", ""),
        size=12, bold=True, color=BLUE, align=PP_ALIGN.CENTER,
    )
    _add_text(s1, 9.33, 5.60, 3.15, 0.24, "Наведите камеру телефона,", size=10.5, color=MUTED, align=PP_ALIGN.CENTER)
    _add_text(s1, 9.33, 5.83, 3.15, 0.24, "чтобы проверить рекламу вживую", size=10.5, color=MUTED, align=PP_ALIGN.CENTER)
    _set_notes(s1, f"[Ален, ~1 мин] Представляю команду и проект AdShield KZ. Прямо на титульном слайде — QR-код на рабочее онлайн-демо ({demo_url}), комиссия может сразу открыть его с телефона.")

    # ==================== SLIDE 2: ПРОБЛЕМА ====================
    s2 = prs.slides.add_slide(blank)
    _add_slide_chrome(
        s2, "02 • Проблема",
        "Мошенническая интернет-реклама ведёт жертву на фишинг",
        "Злоумышленники покупают таргет и баннеры от имени известных брендов Казахстана", 2,
    )
    _add_card(s2, 0.65, 1.62, 5.85, 4.95, accent=RED)
    _add_text(s2, 0.95, 1.88, 5.2, 0.38, "Основные схемы скам-рекламы", size=17, bold=True, color=TEXT)
    _add_rich_bullets(s2, 0.95, 2.40, 5.25, 3.9, [
        ("Фейк-инвестиции:", "обещания пассивного дохода от имени КазМунайГаз, Казатомпром, Kaspi и Halyk."),
        ("Фейк-госвыплаты:", "«200 000 ₸ через eGov» со сбором ИИН, номера карты и SMS-кода."),
        ("Гомоглифы и двойники:", "подмена кириллицей (kаspi.kz), typosquatting и однодневные домены."),
        ("Рекламные фейк-вакансии:", "«500$/день за лайки, оплатите вступительный взнос»."),
        ("Вредные баннеры / нативка:", "контент-фермы, чудо-БАДы, scareware и нежелательное ПО."),
    ], size=14, bullet_color=RED, space_after=14)

    _add_card(s2, 6.83, 1.62, 5.85, 4.95, accent=BLUE)
    _add_text(s2, 7.13, 1.88, 5.2, 0.38, "Почему именно реклама, а не OLX?", size=17, bold=True, color=TEXT)
    _add_rich_bullets(s2, 7.13, 2.40, 5.25, 3.9, [
        ("Признаки видны сразу:", "текст креатива, заявленный бренд и посадочный URL доступны до перехода."),
        ("Настоящие датасеты угроз:", "обучаемся на Phishing URL, OpenPhish, EMSCAD, ConPro '20 и DIFrauD."),
        ("Нет круговой синтетики:", "модель не заучивает правила собственного генератора, а ловит реальный фишинг."),
        ("Фокус на превентивной защите:", "предупреждаем человека ДО клика, ввода карты и перевода денег."),
    ], size=14, bullet_color=BLUE, space_after=16)
    _set_notes(s2, "[Ален, ~1.5 мин] Объясняем главные схемы скам-рекламы в РК и почему переход от частных объявлений OLX к онлайн-рекламе позволил использовать реальные открытые датасеты.")

    # ==================== SLIDE 3: АКТУАЛЬНОСТЬ ====================
    s3 = prs.slides.add_slide(blank)
    _add_slide_chrome(
        s3, "03 • Актуальность",
        "Случаев стало меньше на 22%, но ущерб вырос на 24%",
        "Статистика интернет-мошенничества в Казахстане за 9 месяцев 2026 года", 3,
    )
    kpis = [
        ("10,3 млрд ₸", "+24,3% к прошлому году", "Установленный ущерб от интернет-мошенничеств в РК за 9 месяцев 2026 года", RED),
        ("15,8 тыс.", "−22,4% случаев", "Зарегистрированных эпизодов интернет-мошенничества по данным Генпрокуратуры", BLUE),
        ("3,1 тыс.", "Фишинг и фейк-сайты", "Эпизодов кражи данных через поддельные сайты, ссылки и рекламные страницы", AMBER),
    ]
    for i, (num, tag, desc, col) in enumerate(kpis):
        x = 0.65 + i * 4.11
        _add_card(s3, x, 1.80, 3.81, 3.05, accent=col, accent_h=0.10)
        _add_text(s3, x + 0.28, 2.22, 3.25, 0.85, num, size=38, bold=True, color=col)
        # Small tag pill
        pill = _add_rect(s3, x + 0.28, 3.12, 2.35, 0.34, fill=ROW_ALT, line=col, line_w=0.8, rounded=True, radius=0.4)
        pill.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        pp = pill.text_frame.paragraphs[0]
        pp.alignment = PP_ALIGN.CENTER
        pr = pp.add_run()
        pr.text = tag
        pr.font.name = FONT
        pr.font.size = PptPt(10.5)
        pr.font.bold = True
        pr.font.color.rgb = col
        _add_text(s3, x + 0.28, 3.62, 3.25, 1.0, desc, size=13, color=BODY, line_spacing=1.25)

    # Dark takeaway banner
    _add_rect(s3, 0.65, 5.20, 12.03, 1.32, fill=NAVY, line=None, rounded=True, radius=0.06)
    _add_rect(s3, 0.65, 5.20, 0.14, 1.32, fill=CYAN)
    _add_text(
        s3, 1.05, 5.42, 11.3, 0.45,
        "Ключевой вывод: ущерб на одну жертву растёт — добровольный перевод вернуть крайне сложно",
        size=16, bold=True, color=WHITE,
    )
    _add_text(
        s3, 1.05, 5.90, 11.3, 0.40,
        "Источник: данные Генпрокуратуры РК (Ranking.kz / Taspanews.kz, 2026)  •  Категории: услуги 3,4 тыс., фишинг 3,1 тыс., покупки 2,3 тыс.",
        size=12, color=PptRGB(0xCB, 0xD5, 0xE1),
    )
    _set_notes(s3, "[Ален, ~1 мин] Показываем реальный масштаб проблемы в Казахстане: количество эпизодов снижается, но средний ущерб стремительно растёт.")

    # ==================== SLIDE 4: СУЩЕСТВУЮЩИЕ РЕШЕНИЯ ====================
    s4 = prs.slides.add_slide(blank)
    _add_slide_chrome(
        s4, "04 • Обзор решений",
        "Сравнение существующих инструментов и систем",
        "Ни одно найденное решение не объединяет бренды РК, ML-анализ URL и RU/KZ NLP в одном интерфейсе", 4,
    )
    _build_native_table(
        s4, 0.65, 1.65, 12.03, 4.35,
        ["Решение", "Что умеет", "Бренды РК", "RU / KZ", "Ограничение"],
        [
            ["Meta Ad Library / Google Ads", "Публичные архивы рекламы", "Нет", "Частично", "Нет оценки риска и детекта фишинга"],
            ["antifraud.kz (Нацбанк, 2026)", "Советы, ссылки, ИИ-помощник", "Частично", "Да", "Не проверяет связку креатив + бренд + URL"],
            ["Bitdefender Scamio / Norton", "ИИ-проверка сообщений и ссылок", "Нет", "Слабо (EN)", "Облачные API, фокус на английский"],
            ["ConPro '20 (Zeng et al.)", "Анализ децептивной рекламы", "Нет", "Нет (EN)", "Исследование без готового UI"],
            ["AdShield KZ (наше решение)", "3 движка: URL ML + NLP + Brand", "Да (17 шт.)", "Да (RU/KZ/EN)", "Без OCR картинок и без открытия URL"],
        ],
        [3.15, 2.95, 1.25, 1.40, 3.28],
        highlight_last=True,
        font_size=12,
    )
    _add_rect(s4, 0.65, 6.18, 12.03, 0.56, fill=BLUE_LIGHT, line=BLUE, line_w=0.9, rounded=True, radius=0.14)
    _add_text(
        s4, 0.90, 6.26, 11.5, 0.38,
        "Наш вклад:  безопасная локальная проверка без внешних API, защита от гомоглифов брендов РК и обучение на 5 открытых датасетах.",
        size=12.5, bold=True, color=NAVY, valign=MSO_ANCHOR.MIDDLE,
    )
    _set_notes(s4, "[Ален, ~1 мин] Таблица наглядно показывает разрыв между официальными реестрами, зарубежными ИИ-чекерами и нашим решением AdShield KZ.")

    # ==================== SLIDE 5: АРХИТЕКТУРА ====================
    s5 = prs.slides.add_slide(blank)
    _add_slide_chrome(
        s5, "05 • Архитектура",
        "Четыре проверяемых модуля без «чёрного ящика»",
        "Подозрительные ссылки никогда не открываются — весь анализ выполняется безопасно", 5,
    )
    engines = [
        ("01", "URL & Brand Security", "Анна  •  url_security.py", RED,
         "Кириллические гомоглифы, punycode (xn--), Дамерау-Левенштейн к 17 брендам РК, Brand-vs-Domain Mismatch и 25 лексических фич."),
        ("02", "URL Phishing ML", "Илья  •  url_model.py", BLUE,
         "CatBoost + char_wb TF-IDF (3–5) на 11 429 реальных URL с разбиением без утечки доменов и OOD-проверкой на свежем OpenPhish."),
        ("03", "Multilingual NLP", "Илья  •  ad_text_model.py", PptRGB(0x7C, 0x3A, 0xED),
         "MiniLM-L12-v2 (384-dim) + голова DIFrauD + семантические архетипы RU/KZ/EN и точная подсветка тактик социальной инженерии."),
        ("04", "Fake Job Ads & UI", "Илья + Аян  •  job_model.py, app.py", GREEN,
         "Специализированная модель EMSCAD (17 880 вакансий, PR-AUC), XSS-безопасная подсветка и 4-вкладочный Streamlit-интерфейс."),
    ]
    for i, (num, title, owner, col, desc) in enumerate(engines):
        x = 0.65 + (i % 2) * 6.18
        y = 1.62 + (i // 2) * 2.15
        _add_card(s5, x, y, 5.85, 1.92, accent=None)
        # Number badge
        nb = _add_rect(s5, x + 0.25, y + 0.25, 0.56, 0.56, fill=col, rounded=True, radius=0.22)
        nb.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        np_p = nb.text_frame.paragraphs[0]
        np_p.alignment = PP_ALIGN.CENTER
        nr = np_p.add_run()
        nr.text = num
        nr.font.name = FONT
        nr.font.size = PptPt(16)
        nr.font.bold = True
        nr.font.color.rgb = WHITE

        _add_text(s5, x + 0.96, y + 0.22, 4.6, 0.34, title, size=17, bold=True, color=TEXT)
        _add_text(s5, x + 0.96, y + 0.54, 4.6, 0.26, owner, size=11, bold=True, color=col)
        _add_text(s5, x + 0.28, y + 0.96, 5.3, 0.80, desc, size=12.8, color=BODY, line_spacing=1.22)

    # Bottom pipeline flow strip
    flow = ["Текст / URL / Рекламодатель", "3 независимых движка", "Fusion + SHAP / Подсветка", "Вердикт и советы"]
    fx = 0.65
    for i, step in enumerate(flow):
        sw = 2.72
        sh = _add_rect(s5, fx, 6.02, sw, 0.66, fill=NAVY if i == 3 else WHITE,
                       line=BLUE if i == 3 else BORDER, line_w=1.2, rounded=True, radius=0.14)
        sh.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        fp = sh.text_frame.paragraphs[0]
        fp.alignment = PP_ALIGN.CENTER
        fr = fp.add_run()
        fr.text = step
        fr.font.name = FONT
        fr.font.size = PptPt(11.5)
        fr.font.bold = True
        fr.font.color.rgb = WHITE if i == 3 else TEXT
        if i < len(flow) - 1:
            _add_text(s5, fx + sw + 0.03, 6.13, 0.32, 0.40, "→", size=18, bold=True, color=BLUE, align=PP_ALIGN.CENTER)
        fx += sw + 0.38
    _set_notes(s5, "[Анна, ~1.5 мин] Рассказываю про архитектуру и свой модуль url_security.py: кириллические гомоглифы, punycode, Дамерау-Левенштейн и Brand-vs-Domain Mismatch.")

    # ==================== SLIDE 6: РЕАЛЬНЫЕ ДАТАСЕТЫ ====================
    s6 = prs.slides.add_slide(blank)
    _add_slide_chrome(
        s6, "06 • Данные",
        "Пять реальных датасетов и защита от утечки",
        "Ответственный за сбор, очистку и аудит данных: Мансур", 6,
    )
    _build_native_table(
        s6, 0.65, 1.65, 6.55, 4.90,
        ["Датасет", "Объём", "Контроль качества"],
        [
            ["pirocheto/phishing-url", f"{u['total_urls']} URL", "GroupShuffleSplit (0 общих доменов)"],
            ["openphish/public_feed", f"{u['ood_openphish']['total_feed']} URL", "Живой OOD-фид свежих угроз"],
            ["EMSCAD (Fake Jobs)", f"{j['total_jobs']} шт.", "4.8% фрода → PR-AUC, Balanced"],
            ["ConPro '20", f"{cp['total_analyzed']} шт.", "Display vs Native рекламные сети"],
            ["redasers/difraud", f"{tx['n_train']+tx['n_test']} шт.", "Раздельные train / test JSONL"],
            ["KZ/RU/EN сценарии", f"{kz['n']} шт.", "Приёмочный тест (не в обучении)"],
        ],
        [2.30, 1.35, 2.90],
        font_size=11.0,
    )

    _add_card(s6, 7.45, 1.65, 5.23, 4.90, accent=AMBER)
    _add_text(s6, 7.70, 1.90, 4.7, 0.34, "Инсайт ConPro '20: сети сильно отличаются", size=14.5, bold=True, color=TEXT)
    _add_picture_fit(s6, FIG_DIR / "conpro_platforms.png", 7.62, 2.34, 4.88, 3.05)
    _add_rect(s6, 7.70, 5.55, 4.73, 0.78, fill=ROW_ALT, line=BORDER, line_w=0.8, rounded=True, radius=0.10)
    _add_text(
        s6, 7.86, 5.65, 4.4, 0.60,
        f"Нативные сети (Taboola {cp['by_platform']['Taboola']['deceptive_rate']:.0%}, "
        f"Zergnet {cp['by_platform']['Zergnet']['deceptive_rate']:.0%}) заметно рискованнее "
        f"баннерной Google Display ({cp['by_platform']['Google']['deceptive_rate']:.0%}).",
        size=11.2, bold=True, color=BODY, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.22,
    )
    _set_notes(s6, "[Мансур, ~2 мин] Объясняю, почему мы отбросили HTML/WHOIS-признаки из phishing-url и как разделили данные строго по eTLD+1, чтобы не было утечки доменов.")

    # ==================== SLIDE 7: ML И ПРИЗНАКИ ====================
    s7 = prs.slides.add_slide(blank)
    _add_slide_chrome(
        s7, "07 • Модели и признаки",
        "Гибридный ML: структура URL, вакансии и MiniLM-L12-v2",
        "Ответственный: Илья — сравнение алгоритмов, подбор порогов на CV и SHAP", 7,
    )
    _add_card(s7, 0.65, 1.62, 6.70, 4.98, accent=BLUE)
    _add_text(s7, 0.90, 1.86, 6.2, 0.34, "Важнейшие ИБ-признаки URL (CatBoost)", size=15, bold=True, color=TEXT)
    _add_picture_fit(s7, FIG_DIR / "url_importance.png", 0.85, 2.28, 6.30, 4.10)

    ml_cards = [
        ("URL-классификатор", BLUE,
         f"{u_sel}: 25 лексических/ИБ-признаков + char_wb TF-IDF (3–5). Порог {u['threshold']:.2f} подобран по F1 на 5-fold GroupKFold."),
        ("Детектор фейк-вакансий", AMBER,
         f"{j_sel}: Balanced-веса при дисбалансе 4,8%. Оптимизация по PR-AUC (Average Precision), порог {j['threshold']:.2f}."),
        ("Мультиязычный NLP", PptRGB(0x7C, 0x3A, 0xED),
         f"Локальный MiniLM-L12-v2 (384-dim) + голова {tx_sel} на DIFrauD + архетипы RU/KZ/EN. Без «мусорных» слов в SHAP."),
    ]
    for i, (t, col, body) in enumerate(ml_cards):
        cy = 1.62 + i * 1.72
        _add_card(s7, 7.62, cy, 5.06, 1.54, accent=None)
        _add_rect(s7, 7.62, cy + 0.14, 0.09, 1.26, fill=col)
        _add_text(s7, 7.90, cy + 0.22, 4.55, 0.34, t, size=15.5, bold=True, color=TEXT)
        _add_text(s7, 7.90, cy + 0.60, 4.55, 0.82, body, size=12.2, color=BODY, line_spacing=1.22)
    _set_notes(s7, "[Илья, ~2 мин] Рассказываю про выбор алгоритмов (CatBoost vs LogReg vs RandomForest), GroupKFold, PR-AUC на EMSCAD и кросс-языковой перенос MiniLM.")

    # ==================== SLIDE 8: МЕТРИКИ (БЕЗ НАЛОЖЕНИЙ!) ====================
    s8 = prs.slides.add_slide(blank)
    _add_slide_chrome(
        s8, "08 • Метрики качества",
        "Результаты на реальных тестах и живом OpenPhish",
        f"Все метрики получены на отложенных выборках без утечки  •  Приёмочный набор KZ/RU/EN (n={kz['n']}): {kz['n']}/{kz['n']}", 8,
    )
    metric_cards = [
        ("URL F1 (новые домены)", f"{ut['f1']:.3f}", f"ROC-AUC {ut['roc_auc']:.3f} • PR-AUC {ut['pr_auc']:.3f}", BLUE),
        ("OpenPhish OOD Recall", f"{u['ood_openphish']['recall']:.1%}", f"{u['ood_openphish']['unseen_domains_tested']} свежих фиш-доменов", RED),
        ("EMSCAD PR-AUC", f"{jt['pr_auc']:.3f}", f"F1 {jt['f1']:.3f} • ROC-AUC {jt['roc_auc']:.3f}", AMBER),
        ("MiniLM + DIFrauD AUC", f"{tx_m['roc_auc']:.3f}", f"PR-AUC {tx_m['pr_auc']:.3f} • F1 {tx_m['f1']:.3f}", GREEN),
    ]
    for i, (lbl, val, sub_t, col) in enumerate(metric_cards):
        mx = 0.65 + i * 3.07
        _add_card(s8, mx, 1.56, 2.84, 1.40, accent=col, accent_h=0.08)
        _add_text(s8, mx + 0.20, 1.76, 2.45, 0.26, lbl, size=10.8, bold=True, color=MUTED)
        _add_text(s8, mx + 0.20, 2.02, 2.45, 0.52, val, size=29, bold=True, color=col)
        _add_text(s8, mx + 0.20, 2.57, 2.45, 0.28, sub_t, size=9.8, color=BODY)

    # Bottom 2 properly fitted chart cards — ZERO OVERLAP!
    _add_card(s8, 0.65, 3.16, 5.20, 3.55, accent=None)
    _add_text(s8, 0.88, 3.28, 4.7, 0.30, "ROC-кривые URL-моделей (новые домены)", size=12.5, bold=True, color=TEXT)
    _add_picture_fit(s8, FIG_DIR / "url_roc.png", 0.82, 3.60, 4.86, 2.98)

    _add_card(s8, 6.10, 3.16, 6.58, 3.55, accent=None)
    _add_text(s8, 6.33, 3.28, 6.1, 0.30, "PR- и ROC-кривые модели вакансий EMSCAD (4,8% фрода)", size=12.5, bold=True, color=TEXT)
    _add_picture_fit(s8, FIG_DIR / "job_pr_roc.png", 6.27, 3.62, 6.24, 2.94)
    _set_notes(s8, "[Илья + Мансур, ~1.5 мин] Четыре главные метрики сверху и два чистых графика снизу. Отдельно уточняем: KZ/RU/EN 60/60 — это приёмочный набор, а несмещённая оценка качества дана по реальным датасетам.")

    # ==================== SLIDE 9: ДЕМОНСТРАЦИЯ ====================
    s9 = prs.slides.add_slide(blank)
    _add_slide_chrome(
        s9, "09 • Демонстрация",
        "Рабочий интерфейс AdShield KZ (Streamlit, 4 вкладки)",
        "Ответственный: Аян — живой разбор рекламы, подсветка и 29 автотестов pytest", 9,
    )
    _add_card(s9, 0.65, 1.62, 7.60, 5.02, accent=None)
    _add_picture_fit(s9, FIG_DIR / "app_preview.png", 0.80, 1.76, 7.30, 4.74)

    _add_card(s9, 8.50, 1.62, 4.18, 5.02, accent=BLUE)
    _add_text(s9, 8.76, 1.88, 3.65, 0.36, "Сценарий показа на защите", size=15.5, bold=True, color=TEXT)
    demo_steps = [
        ("1", "Гомоглиф kаspi.kz", "Кириллица + CVV + Подмена бренда: Да (94%)."),
        ("2", "Фейк-инвест КМГ", "Brand Mismatch + пассивный доход (90%)."),
        ("3", "Қазақша eGov", "Фейк-жәрдемақы 200 000 ₸ на казахском."),
        ("4", "Честные кейсы", "Technodom −50% и «БУ вещи продаю» — зелёные."),
        ("5", "URL / EMSCAD / CSV", "SHAP-графики, аудит ссылок и пакетный разбор."),
    ]
    for i, (n, t_s, d_s) in enumerate(demo_steps):
        sy = 2.40 + i * 0.82
        c = _add_rect(s9, 8.76, sy + 0.04, 0.36, 0.36, fill=BLUE_LIGHT, line=BLUE, line_w=0.9, rounded=True, radius=0.45)
        c.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        cp_p = c.text_frame.paragraphs[0]
        cp_p.alignment = PP_ALIGN.CENTER
        cr = cp_p.add_run()
        cr.text = n
        cr.font.name = FONT
        cr.font.size = PptPt(11)
        cr.font.bold = True
        cr.font.color.rgb = BLUE
        _add_text(s9, 9.25, sy, 3.25, 0.28, t_s, size=12.5, bold=True, color=TEXT)
        _add_text(s9, 9.25, sy + 0.28, 3.25, 0.44, d_s, size=10.8, color=BODY, line_spacing=1.15)
    _set_notes(s9, "[Аян, ~2.5 мин] Показываем живую систему (или по QR-коду с 1-го слайда): гомоглиф kаspi.kz теперь сразу ловит и URL 100%, и «Подмена бренда: Да»!")

    # ==================== SLIDE 10: ВЫВОДЫ И ОГРАНИЧЕНИЯ ====================
    s10 = prs.slides.add_slide(blank)
    _add_slide_chrome(
        s10, "10 • Выводы",
        "Что получилось, честные ограничения и развитие",
        "Итоговая оценка команды и направления следующей итерации", 10,
    )
    cols = [
        ("Что получилось", GREEN, [
            ("Реальные данные:", "5 открытых датасетов без круговой синтетики."),
            ("3 движка + EMSCAD:", "гомоглифы, Brand Mismatch, URL ML и MiniLM RU/KZ/EN."),
            ("29 автотестов pytest:", "безопасность, XSS, регрессии, модели и UI."),
            ("Онлайн-демо:", "чистый Streamlit-интерфейс и QR на 1-м слайде."),
        ]),
        ("Честные ограничения", AMBER, [
            ("Трекинг-хвосты URL:", f"FPR {u['ood_conpro_product_fpr']['false_positive_rate']:.1%} на ConPro Product (gclid / utm_*)."),
            ("Картинки и видео:", "текст внутри баннеров и рилсов требует OCR / VLM."),
            ("Клоакинг ссылок:", "без открытия URL скрыты многошаговые редиректы."),
            ("Языковой сдвиг:", "EMSCAD и DIFrauD в основном на английском."),
        ]),
        ("Что делать дальше", BLUE, [
            ("Очистка URL:", "удалять gclid / utm_* до расчёта энтропии."),
            ("OCR / VLM модуль:", "проверять текст прямо на рекламных креативах."),
            ("Расширение браузера:", "подсветка скама в Meta Ad Library и Telegram."),
            ("База жалоб РК:", "сбор обезличенного русско-казахского корпуса."),
        ]),
    ]
    for i, (head, col, items) in enumerate(cols):
        cx = 0.65 + i * 4.11
        _add_card(s10, cx, 1.68, 3.81, 4.92, accent=col, accent_h=0.10)
        _add_text(s10, cx + 0.26, 1.98, 3.28, 0.38, head, size=17, bold=True, color=TEXT)
        _add_rich_bullets(s10, cx + 0.26, 2.52, 3.28, 3.8, items, size=12.8, bullet_color=col, space_after=15)
    _set_notes(s10, "[Анна, ~1.5 мин] Честно называем ограничения — включая feature drift на ConPro (39,4%) и векторы обхода через картинки/редиректы. Благодарим и переходим к вопросам!")

    out = DOCS_DIR / "Презентация_AdShield_KZ.pptx"
    prs.save(out)
    return out


def build_qa(m: dict) -> Path:
    u = m["url_model"]
    u_sel = u["selected_model"]
    ut = u["candidates"][u_sel]["test"]
    j = m["job_model"]
    j_sel = j["selected_model"]
    jt = j["candidates"][j_sel]["test"]
    kz = m["kz_benchmark"]

    text = f"""# Вопросы к защите — AdShield KZ

Каждый участник команды (**Ален, Мансур, Илья, Аян, Анна**) должен уверенно отвечать на вопросы по своему модулю и общей архитектуре.

## 1. Концепция и данные (Ален, Мансур)
**Почему вы перешли от частных объявлений OLX к онлайн-рекламе?**
Английская тема *Detection of fraudulent online advertisements* охватывает таргетированную, баннерную, нативную рекламу и рекламные вакансии. В отличие от частных досок (где мошенничество происходит в переписке и снаружи не размечено), для онлайн-рекламы есть **реальные открытые размеченные датасеты**: `pirocheto/phishing-url` ({u['total_urls']} URL), `OpenPhish`, `EMSCAD` ({j['total_jobs']} вакансий), `ConPro '20` ({m['conpro_eval']['total_analyzed']} объявлений) и `DIFrauD`.

**Как вы защитились от утечки данных (data leakage)?**
В `src/url_model.py` и `src/conpro_eval.py` разбиение выполняется строго через `GroupShuffleSplit` по зарегистрированному домену `eTLD+1` (пересечение доменов между train и test = **{u['domain_overlap']}**). Готовые HTML/WHOIS-колонки из `pirocheto` отброшены, потому что в бою мы не открываем опасные ссылки.

## 2. Безопасность ссылок (Анна)
**Как обнаруживается подмена кириллицей вроде `kаspi.kz`?**
Функция `detect_homoglyph()` в `src/url_security.py` проверяет смешанные алфавиты (латиница + кириллица/греческий), наличие punycode (`xn--`) и таблицу двойников `CONFUSABLES`. После нормализации домен сравнивается с реестром из 17 брендов РК и мира по расстоянию Дамерау-Левенштейна.

**Что такое Brand-vs-Domain Mismatch?**
Если в тексте или имени рекламодателя заявлен бренд (например, КазМунайГаз, Kaspi, eGov), но посадочный URL ведёт на чужой домен (не из списка официальных доменов бренда), срабатывает критический флаг.

**Почему на легитимных товарных ссылках ConPro '20 FPR получился {u['ood_conpro_product_fpr']['false_positive_rate']:.1%}?**
Это реальный обнаруженный нами *feature drift*: рекламные ссылки Google/Taboola содержат длинные трекинговые query-хвосты (`gclid`, `utm_*`, рекламные ID), которые завышают длину, долю цифр и энтропию URL. В продакшн-версии нужно отбрасывать известные рекламные tracking-параметры до вычисления признаков.

**Почему на `kz_ad_benchmark.csv` (60 объявлений) F1 = 1.000?**
Мы честно говорим комиссии: это **приёмочный сценарный набор** документированных схем РК (и мы проверяли на нём отсутствие глупых ложных срабатываний). Несмещённые метрики обобщающей способности — это тест на новых доменах `pirocheto/phishing-url` (F1 **{ut['f1']:.3f}**), живой `OpenPhish` (Recall **{u['ood_openphish']['recall']:.1%}**), `EMSCAD` (PR-AUC **{jt['pr_auc']:.3f}**), `ConPro '20` (ROC-AUC **{m['conpro_eval']['models']['CatBoost (ConPro)']['roc_auc']:.3f}**) и `DIFrauD` (ROC-AUC **{m['ad_text_model']['candidates'][m['ad_text_model']['selected_head']]['roc_auc']:.3f}**).

**Как можно обойти вашу систему?**
1) Разместить весь текст скама **на картинке/видео** (нужен OCR/VLM). 2) Использовать чистый многошаговый редирект/клоакинг через доверенный сервис. 3) Упоминать мошенничество в устной речи видео-рилса. Мы честно указываем эти ограничения в отчёте и на 10-м слайде.

## 3. ML-модели и метрики (Илья)
**Почему на EMSCAD вы смотрите на PR-AUC, а не на Accuracy?**
В `EMSCAD` только **4,84%** мошеннических вакансий. Наивный классификатор «всем ставить 0» получил бы Accuracy **95,2%**, но пропустил бы 100% мошенников. Наша модель `{j_sel}` показала **PR-AUC {jt['pr_auc']:.3f}**, **ROC-AUC {jt['roc_auc']:.3f}** и **F1 {jt['f1']:.3f}**.

**Как модель понимает казахский и русский, если `DIFrauD` в основном английский?**
Мы используем мультиязычную модель эмбеддингов `paraphrase-multilingual-MiniLM-L12-v2` (50+ языков, включая RU, KZ, EN). Она проецирует перефразировки на разных языках в общее векторное пространство, где работает классификатор `DIFrauD` + семантическое сходство с архетипами скам- и легитимной рекламы + детектор тактик соц. инженерии.

**Какие итоговые метрики?**
- URL (`{u_sel}`): F1 = **{ut['f1']:.3f}**, ROC-AUC = **{ut['roc_auc']:.3f}**, OpenPhish OOD Recall = **{u['ood_openphish']['recall']:.1%}**.
- KZ/RU/EN сценарии (n={kz['n']}): {kz['n']}/{kz['n']} (приёмочный набор).

## 4. Разработка и UI (Аян)
**Есть ли в системе внешние API или ChatGPT?**
Нет. Все модели (включая локальный `models/minilm/` или скачанный на облако `MiniLM-L12-v2`) работают без обращения к ChatGPT или иным коммерческим API. Подозрительные ссылки никогда не открываются.

**Как защищён интерфейс от XSS при подсветке текста?**
В `render_highlighted_html()` (`src/analyzer.py`) весь пользовательский ввод экранируется через `html.escape()` ДО оборачивания опасных спанов в `<mark>`. Это подтверждено автотестом `test_highlighted_html_escapes_xss`.
"""
    out = DOCS_DIR / "voprosy_k_zashchite.md"
    out.write_text(text, encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Сборка отчёта, презентации с QR и документов AdShield KZ")
    parser.add_argument("--demo-url", default=DEFAULT_DEMO_URL, help="URL онлайн-демо для QR-кода на 1-м слайде")
    args = parser.parse_args()

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    m = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    qr = generate_qr_image(args.demo_url, FIG_DIR / "demo_qr.png")
    print(f"[ok] {qr} -> {args.demo_url}")
    for p in (build_report(m), build_team_doc(), build_presentation(m, args.demo_url), build_qa(m)):
        print(f"[ok] {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
