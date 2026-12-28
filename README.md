# AdShield KZ — Детектор мошеннической онлайн-рекламы

Система для выявления мошеннической интернет-рекламы (**Instagram, TikTok, YouTube, Google Ads, Telegram Ads, баннерная/нативная реклама и фейковые рекламные вакансии**) на русском, казахском и английском языках.

**Команда проекта (2 курс, «Сетевая безопасность»):**
- **Ален** — Project Manager & Researcher
- **Мансур** — Data Analyst
- **Илья** — AI/ML Engineer
- **Аян** — Software Developer
- **Анна** — Cybersecurity Analyst

## Почему без синтетики

В отличие от прототипов с круговым генератором, все модели **AdShield KZ** обучены на **реальных открытых датасетах кибербезопасности**:
1. `pirocheto/phishing-url` — **11 430 реальных URL** (разбиение без утечки доменов по `GroupShuffleSplit`).
2. `openphish/public_feed` — живой фид актуальных фишинговых ссылок (OOD-проверка).
3. `EMSCAD` (`victor/real-or-fake-fake-jobposting-prediction`) — **17 880 реальных вакансий** (дисбаланс 4.8%, оценка по PR-AUC и F1).
4. `eric-zeng/conpro-bad-ads-data` (IEEE ConPro '20) — **2 421 реальная баннерная/нативная реклама** (Google, Taboola, Zergnet, RevContent).
5. `redasers/difraud` — реальный бенчмарк мошеннических текстов (фишинг + фейк-вакансии) для обучения классификатора поверх локальных эмбеддингов `paraphrase-multilingual-MiniLM-L12-v2`.
6. `data/kz_ad_benchmark.csv` — независимый контрольный набор из 60 объявлений (RU / KZ / EN), не использовавшийся при обучении.

## Установка и запуск (Windows, Python 3.12)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
```

Приложение откроется на `http://localhost:8501`. После первого обучения все модели и `models/minilm/` лежат локально — работа **100% оффлайн**, внешние API не вызываются, подозрительные ссылки не открываются.

## Повторить загрузку данных, обучение и тесты

```powershell
.venv\Scripts\python -m src.train_all
.venv\Scripts\python -m pytest -v
.venv\Scripts\python -m src.build_docs
```

## Структура проекта

| Путь | Назначение |
|---|---|
| `src/download_data.py` | Загрузка реальных датасетов в `data/raw/` |
| `src/url_security.py` | Гомоглифы, punycode, typosquatting брендов РК, Brand-vs-Domain Mismatch |
| `src/url_model.py` | ML-модель фишинговых URL (domain-grouped split + OpenPhish OOD) |
| `src/job_model.py` | ML-модель фейковых вакансий EMSCAD (PR-AUC) |
| `src/conpro_eval.py` | Исследование рекламных сетей ConPro '20 |
| `src/ad_text_model.py` | Локальный MiniLM-L12-v2 + DIFrauD + RU/KZ/EN архетипы и подсветка тактик |
| `src/analyzer.py` | Единый 3-движковый анализатор, XSS-безопасная подсветка, пакетный CSV |
| `src/train_all.py` | Единый запуск обучения, валидации и сохранения `reports/metrics.json` |
| `src/build_docs.py` | Генерация отчёта `.docx`, презентации `.pptx`, вклада команды и вопросов |
| `app.py` | 4-вкладочный Streamlit-интерфейс |
| `tests/` | Тесты безопасности, моделей, качества и UI |
| `docs/ru/` | Готовый отчёт, презентация, вклад команды, вопросы к защите |
