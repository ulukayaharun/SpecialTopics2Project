"""Drives the real Streamlit page: load a demo scenario, analyze, read the report (BM25, no model download)."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

UI = str(Path(__file__).resolve().parents[1] / "app" / "ui.py")


def analyze_button(page):
    return next(button for button in page.button if "Analiz" in button.label)


@pytest.mark.parametrize("scenario", ["Veri Mühendisi (Data Engineer)", "Bilgi Güvenliği Analisti", "BT Proje Yönetimi Uzmanı"])
def test_demo_scenarios_render_a_report(scenario):
    page = AppTest.from_file(UI, default_timeout=60).run()
    page.radio[0].set_value("bm25")
    next(box for box in page.selectbox if "senaryo" in box.label).select(scenario).run()
    analyze_button(page).click().run()
    assert not page.exception and not page.error
    metrics = {metric.label: metric.value for metric in page.metric}
    assert int(metrics["Eşleşen beceri"]) > 0 and int(metrics["Eksik beceri"]) > 0


def test_empty_input_shows_a_warning():
    page = AppTest.from_file(UI, default_timeout=60).run()
    analyze_button(page).click().run()
    assert page.warning and not page.metric
