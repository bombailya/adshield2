"""Smoke-тесты всех 4 вкладок Streamlit-интерфейса (ответственный: Аян)."""
from streamlit.testing.v1 import AppTest


def test_app_loads_without_exceptions():
    app = AppTest.from_file("../app.py", default_timeout=90).run()
    assert not app.exception
    assert len(app.tabs) == 4


def test_default_scam_preset_runs():
    app = AppTest.from_file("../app.py", default_timeout=90).run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert len(app.metric) >= 3


def test_streamlit_cloud_entrypoint_loads():
    app = AppTest.from_file("../streamlit_app.py", default_timeout=90).run()
    assert not app.exception
    assert len(app.tabs) == 4
