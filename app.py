"""AdShield KZ — детектор мошеннической онлайн-рекламы.

Запуск: streamlit run app.py
Ответственный за интерфейс: Аян.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.analyzer import analyze_ad, analyze_batch_df, analyze_job_ad, analyze_url_only, load_bundle

os.chdir(os.path.dirname(os.path.abspath(__file__)))


@st.cache_resource(show_spinner="Загрузка локальных моделей и MiniLM (оффлайн)...")
def get_bundle():
    return load_bundle(".")


AD_PRESETS = {
    "Фейк-инвестиции КазМунайГаз (Instagram)": {
        "platform": "Instagram / Meta Ads",
        "advertiser": "KMG Invest Official",
        "url": "https://kmg-invest-bonus.example/register",
        "text": (
            "Национальная программа от КазМунайГаз! Получайте пассивный доход от 450 000 тенге в месяц без опыта. "
            "Регистрация открыта только сегодня, количество мест ограничено!"
        ),
    },
    "Гомоглиф kаspi.kz (подмена кириллицей)": {
        "platform": "Google Ads",
        "advertiser": "Kaspi Поддержка",
        "url": "https://kаspi.kz.verify-security.example/login",
        "text": (
            "Ваш аккаунт Kaspi.kz временно заблокирован из-за подозрительной операции. "
            "Срочно подтвердите личность, номер карты и CVV по ссылке ниже."
        ),
    },
    "Қазақша: фейк-жәрдемақы eGov (TikTok)": {
        "platform": "TikTok Ads",
        "advertiser": "eGov Төлем KZ",
        "url": "https://egov-jerdem.example/pay",
        "text": (
            "Мемлекеттен 200 000 теңге жәрдемақы беріледі! "
            "ЖСН арқылы тексеріп, карта нөміріңізді енгізіңіз, ақша 5 минутта түседі."
        ),
    },
    "Честная акция Technodom со скидкой 50%": {
        "platform": "Instagram / Meta Ads",
        "advertiser": "Technodom Official",
        "url": "https://www.technodom.kz/promo",
        "text": (
            "Большая распродажа в Technodom! Скидка до 50% на смартфоны, ноутбуки и бытовую технику "
            "до конца недели. Оформляйте заказ на официальном сайте или в приложении."
        ),
    },
    "English: Crypto Bot Giveaway (YouTube)": {
        "platform": "YouTube Ads",
        "advertiser": "Crypto Double AI",
        "url": "https://ai-crypto-double.test/activate",
        "text": (
            "Elon Musk's AI trading bot guarantees 300% weekly returns with zero risk! "
            "Limited spots left today, deposit $250 to activate your wallet."
        ),
    },
    "Короткое бытовое объявление (честное)": {
        "platform": "Instagram / Meta Ads",
        "advertiser": "Частный продавец",
        "url": "",
        "text": "БУ вещи продаю, недорого",
    },
}

URL_PRESETS = {
    "Гомоглиф: https://kаspi.kz.verify-security.example/login": "https://kаspi.kz.verify-security.example/login",
    "Typosquatting: https://0lx-dostavka-prize.example/pay": "https://0lx-dostavka-prize.example/pay",
    "Сокращатель: https://bit.ly/fast-likes-kz": "https://bit.ly/fast-likes-kz",
    "Официальный: https://kaspi.kz/shop/": "https://kaspi.kz/shop/",
    "Официальный: https://egov.kz/cms/ru": "https://egov.kz/cms/ru",
}

PLATFORMS = [
    "Instagram / Meta Ads",
    "TikTok Ads",
    "YouTube Ads",
    "Google Ads",
    "Telegram Ads",
    "Banner / Native Ad",
]


def render_risk_bar(score: float, verdict: str, level: str) -> None:
    """Динамический цветной индикатор риска (красный / оранжевый / зелёный)."""
    palette = {
        "high": ("#DC2626", "#FEF2F2", "#991B1B"),
        "medium": ("#D97706", "#FFFBEB", "#92400E"),
        "low": ("#16A34A", "#F0FDF4", "#166534"),
    }
    bar_color, bg_color, text_color = palette.get(level, palette["medium"])
    pct = max(0, min(100, round(score * 100)))
    st.markdown(
        f"""
        <div style="background:{bg_color};border:1px solid {bar_color};border-radius:10px;padding:14px 16px;margin-bottom:12px;">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
            <span style="font-weight:700;font-size:1.05rem;color:{text_color};">{verdict}</span>
            <span style="font-weight:800;font-size:1.45rem;color:{text_color};">{pct}%</span>
          </div>
          <div style="background:#E2E8F0;border-radius:999px;height:12px;width:100%;overflow:hidden;">
            <div style="background:{bar_color};height:12px;width:{pct}%;border-radius:999px;"></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def plot_factors(items: list[tuple[str, float]], title: str):
    fig, ax = plt.subplots(figsize=(6.4, max(2.4, 0.44 * len(items) + 0.7)))
    labels = [x[0][:56] + ("…" if len(x[0]) > 56 else "") for x in items][::-1]
    vals = [x[1] for x in items][::-1]
    colors = ["#DC2626" if v > 0 else "#16A34A" for v in vals]
    ax.barh(labels, vals, color=colors)
    ax.axvline(0, color="#64748B", lw=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(title, fontsize=10)
    ax.tick_params(axis="y", labelsize=8.5)
    fig.tight_layout()
    return fig


def _apply_ad_preset():
    p = AD_PRESETS[st.session_state["ad_preset"]]
    st.session_state["ad_platform"] = p["platform"]
    st.session_state["ad_advertiser"] = p["advertiser"]
    st.session_state["ad_url"] = p["url"]
    st.session_state["ad_text"] = p["text"]


def tab_ad_check():
    if "ad_text" not in st.session_state:
        st.session_state["ad_preset"] = next(iter(AD_PRESETS))
        _apply_ad_preset()

    st.subheader("Проверка онлайн-рекламы (Instagram, TikTok, YouTube, Google Ads, Telegram)")
    st.caption(
        "Ссылки НЕ открываются автоматически — анализ выполняется безопасно и полностью локально "
        "на обученных моделях и MiniLM-L12-v2."
    )
    st.selectbox("Готовый пример", list(AD_PRESETS), key="ad_preset", on_change=_apply_ad_preset)

    left, right = st.columns([1.15, 1.0], gap="large")
    with left:
        st.text_area("Текст рекламного объявления (RU / KZ / EN)", key="ad_text", height=160)
        st.text_input(
            "Ссылка из рекламы (необязательно — если есть в тексте, вытащим сами)",
            key="ad_url",
            placeholder="https://...",
        )
        c1, c2 = st.columns(2)
        c1.text_input("Имя страницы / рекламодателя", key="ad_advertiser")
        c2.selectbox("Площадка", PLATFORMS, key="ad_platform")
        run_btn = st.button("Проверить рекламу", type="primary", width="stretch")

    with right:
        if not run_btn and "ad_last_result" not in st.session_state:
            st.info("Выберите пример или вставьте текст/ссылку рекламы и нажмите «Проверить рекламу».")
            return
        if run_btn:
            if not st.session_state["ad_text"].strip() and not st.session_state["ad_url"].strip():
                st.warning("Введите хотя бы текст объявления или ссылку.")
                return
            st.session_state["ad_last_result"] = analyze_ad(
                get_bundle(),
                text=st.session_state["ad_text"],
                url=st.session_state["ad_url"],
                advertiser=st.session_state["ad_advertiser"],
                platform=st.session_state["ad_platform"],
            )

        res = st.session_state["ad_last_result"]
        render_risk_bar(res["risk_score"], res["verdict"], res["level"])

        m1, m2, m3 = st.columns(3)
        m1.metric("Риск ссылки (URL)", f"{res['subscores']['url_risk']:.0%}")
        m2.metric("Риск текста (NLP)", f"{res['subscores']['text_risk']:.0%}")
        m3.metric("Подмена бренда", "Да" if res["brand_check"]["mismatch"] else "Нет")

        if res["highlighted_html"] and res["spans"]:
            st.markdown("**Подсветка подозрительных фрагментов:**")
            st.markdown(
                f'<div style="border:1px solid #E2E8F0;background:#F8FAFC;border-radius:8px;padding:12px;line-height:1.6;">'
                f'{res["highlighted_html"]}</div>',
                unsafe_allow_html=True,
            )

        if res["factors"]:
            st.markdown("**Что повлияло на оценку:**")
            fig = plot_factors(
                [(f"{f['label']} [{f['source']}]", f["impact"]) for f in res["factors"][:7]],
                "Вклад сработавших факторов (красный — риск, зелёный — защита)",
            )
            st.pyplot(fig, width="stretch")
            plt.close(fig)
        else:
            st.success("Явных признаков мошенничества, фишинга или подмены бренда не обнаружено.")

        if res["advice"]:
            st.markdown("**Рекомендации:**")
            for tip in res["advice"]:
                st.markdown(f"- {tip}")


def tab_url_check():
    st.subheader("Глубокий ИБ-анализ рекламной ссылки (URL / Malvertising)")
    preset = st.selectbox("Пример ссылки", list(URL_PRESETS), key="url_preset_sel")
    default_url = URL_PRESETS[preset]
    url_in = st.text_input("URL для безопасной проверки", value=default_url, key="url_only_input")
    if st.button("Проверить ссылку", type="primary", key="btn_url_check"):
        res = analyze_url_only(get_bundle(), url_in)
        if "error" in res:
            st.warning(res["error"])
            return
        render_risk_bar(res["risk_score"], res["verdict"], res["level"])
        c1, c2 = st.columns([1.0, 1.0], gap="large")
        with c1:
            audit = res["audit"]
            st.write(f"**Зарегистрированный домен (eTLD+1):** `{audit['registered_domain']}`")
            st.write(f"**ML-оценка фишинга (11 430 реальных URL):** `{res['ml_probability']:.1%}`")
            st.write(f"**Официальный домен из реестра РК/мира:** `{'Да' if audit['is_official'] else 'Нет'}`")
            st.markdown("**Результаты ИБ-проверки:**")
            if audit["findings"]:
                for fd in audit["findings"]:
                    icon = {"critical": "🛑", "high": "🔺", "medium": "⚠️", "safe": "✅"}.get(fd["severity"], "•")
                    st.markdown(f"{icon} **{fd['title']}** — {fd['detail']}")
            else:
                st.success("Подозрительных лексических или гомоглиф-аномалий не найдено.")
        with c2:
            if res["shap_features"]:
                fig = plot_factors(res["shap_features"], "SHAP-вклад числовых ИБ-признаков URL")
                st.pyplot(fig, width="stretch")
                plt.close(fig)


def tab_job_check():
    st.subheader("Проверка рекламной вакансии (модель EMSCAD — 17 880 реальных вакансий)")
    col_p1, col_p2 = st.columns(2)
    if col_p1.button("Пример: фейк-вакансия (сбор взноса)"):
        st.session_state.update({
            "job_title": "Data Entry Remote Clerk — $500/day easy money",
            "job_company": "",
            "job_desc": "Urgent hiring! No experience or interview needed. Work 1 hour daily from your phone and earn $500/day! Pay $30 onboarding fee to start.",
            "job_req": "Smartphone and bank account.",
            "job_logo": False, "job_remote": True, "job_q": False, "job_sal": "$500/day",
        })
    if col_p2.button("Пример: честная вакансия"):
        st.session_state.update({
            "job_title": "Junior Network Security Engineer",
            "job_company": "Astana Tech Group — licensed cybersecurity integrator with 120 engineers.",
            "job_desc": "Monitor SIEM alerts, analyze firewall logs, participate in vulnerability assessments and incident response drills.",
            "job_req": "Bachelor degree or senior student in Network Security, TCP/IP, Linux, Python basics.",
            "job_logo": True, "job_remote": False, "job_q": True, "job_sal": "350000-450000 KZT",
        })

    title = st.text_input("Название вакансии", value=st.session_state.get("job_title", "Junior Network Security Engineer"))
    company = st.text_area("Профиль компании", value=st.session_state.get("job_company", "Licensed cybersecurity company in Almaty."), height=80)
    desc = st.text_area("Описание вакансии", value=st.session_state.get("job_desc", "Analyze SIEM logs and assist with network audits."), height=110)
    req = st.text_area("Требования", value=st.session_state.get("job_req", "TCP/IP, Linux, Python."), height=80)
    a, b, c, d = st.columns(4)
    has_logo = a.checkbox("Есть логотип компании", value=st.session_state.get("job_logo", True))
    tele = b.checkbox("Удалённая работа", value=st.session_state.get("job_remote", False))
    has_q = c.checkbox("Есть контрольные вопросы", value=st.session_state.get("job_q", True))
    salary = d.text_input("Зарплата", value=st.session_state.get("job_sal", "350000-450000"))

    if st.button("Оценить вакансию", type="primary"):
        res = analyze_job_ad(get_bundle(), {
            "title": title, "company_profile": company, "description": desc,
            "requirements": req, "benefits": "", "salary_range": salary,
            "has_company_logo": int(has_logo), "telecommuting": int(tele),
            "has_questions": int(has_q),
        })
        render_risk_bar(res["probability"], res["verdict"], res["level"])
        st.caption(f"Оптимальный порог модели по F1 (5-fold CV): {res['threshold']:.2f}")
        if res["shap_features"]:
            fig = plot_factors(res["shap_features"], "SHAP-вклад признаков вакансии")
            st.pyplot(fig, width="stretch")
            plt.close(fig)


def tab_batch_and_metrics():
    st.subheader("Пакетная проверка CSV")
    st.write("Загрузите CSV с колонкой `text` и необязательными `url`, `advertiser`, `platform`.")
    uploaded = st.file_uploader("Загрузить CSV", type="csv")
    if uploaded:
        df_in = pd.read_csv(uploaded)
    else:
        df_in = pd.read_csv("data/kz_ad_benchmark.csv")
        st.caption("Показан независимый контрольный набор KZ/RU/EN (60 объявлений, не использовался при обучении).")

    if "text" not in df_in.columns and "url" not in df_in.columns:
        st.error("В CSV должна быть хотя бы одна из колонок: `text` или `url`.")
    else:
        out_df = analyze_batch_df(get_bundle(), df_in)
        high_cnt = int((out_df["Риск, %"] >= 65).sum())
        st.metric("Объявлений высокого риска", f"{high_cnt} из {len(out_df)}")
        st.dataframe(out_df.sort_values("Риск, %", ascending=False), width="stretch", hide_index=True)

    st.divider()
    st.subheader("Честные метрики на реальных открытых датасетах")
    metrics_path = Path("reports/metrics.json")
    if not metrics_path.exists():
        st.warning("Файл reports/metrics.json не найден — запустите python -m src.train_all")
        return
    m = json.loads(metrics_path.read_text(encoding="utf-8"))

    c1, c2, c3, c4 = st.columns(4)
    u_sel = m["url_model"]["selected_model"]
    j_sel = m["job_model"]["selected_model"]
    c1.metric("URL F1 (новые домены)", f"{m['url_model']['candidates'][u_sel]['test']['f1']:.3f}")
    c2.metric("OpenPhish OOD Recall", f"{m['url_model']['ood_openphish']['recall']:.1%}")
    c3.metric("EMSCAD PR-AUC (4.8% фрода)", f"{m['job_model']['candidates'][j_sel]['test']['pr_auc']:.3f}")
    c4.metric("KZ Benchmark F1 (n=60)", f"{m['kz_benchmark']['f1']:.3f}")

    st.markdown("**1. Фишинговые URL (`pirocheto/phishing-url`, разбиение без утечки доменов):**")
    st.dataframe(
        pd.DataFrame([
            {"Модель": k, **v["test"], "Порог": v["threshold"]}
            for k, v in m["url_model"]["candidates"].items()
        ]),
        width="stretch", hide_index=True,
    )
    f1, f2 = st.columns(2)
    f1.image("reports/figures/url_roc.png", caption="ROC-кривые URL-моделей")
    f2.image("reports/figures/url_importance.png", caption="Топ ИБ-признаков URL")

    st.markdown("**2. Рекламные вакансии (`EMSCAD`, 17 880 реальных вакансий, дисбаланс 4.8%):**")
    st.dataframe(
        pd.DataFrame([
            {"Модель": k, **v["test"], "Порог": v["threshold"]}
            for k, v in m["job_model"]["candidates"].items()
        ]),
        width="stretch", hide_index=True,
    )
    j1, j2 = st.columns(2)
    j1.image("reports/figures/job_pr_roc.png", caption="PR и ROC кривые (EMSCAD)")
    j2.image("reports/figures/kz_benchmark_cm.png", caption="Матрица ошибок на KZ/RU/EN benchmark")

    st.markdown("**3. Реальная баннерная/нативная реклама (`ConPro '20`, Google / Taboola / Zergnet / RevContent):**")
    st.image("reports/figures/conpro_platforms.png", caption="Доля децептивной рекламы по сетям")

    st.info(
        "**Честные ограничения:** (1) не анализируем текст внутри картинок/видео (нужен OCR/VLM); "
        "(2) не переходим по ссылкам и не видим серверные редиректы; "
        "(3) `DIFrauD` и `EMSCAD` преимущественно англоязычные, поэтому для RU/KZ используется "
        "кросс-языковой перенос MiniLM + архетипы и детектор тактик."
    )


def main():
    st.set_page_config(page_title="AdShield KZ", page_icon="🛡️", layout="wide")
    st.title("🛡️ AdShield KZ")
    st.caption("Детектор мошеннической онлайн-рекламы: Instagram • TikTok • YouTube • Google Ads • Telegram • Вакансии")
    t1, t2, t3, t4 = st.tabs([
        "Проверка рекламы",
        "Проверка ссылки (URL)",
        "Проверка вакансии (EMSCAD)",
        "Пакетный CSV и метрики",
    ])
    with t1:
        tab_ad_check()
    with t2:
        tab_url_check()
    with t3:
        tab_job_check()
    with t4:
        tab_batch_and_metrics()


if __name__ == "__main__":
    main()
