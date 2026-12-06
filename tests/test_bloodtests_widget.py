"""The blood test widget is shipped next to the app and placed on screen."""
import pathlib

APP = pathlib.Path(__file__).resolve().parents[1] / "urosentinel/gradio_app.py"


def test_widget_file_is_next_to_the_app():
    js = APP.with_name("bloodtests.js").read_text(encoding="utf-8")
    assert "BloodTests" in js and "autoMount" in js and '"urosentinel"' in js


def test_app_places_the_widget_and_adds_it_to_the_page_head():
    src = APP.read_text(encoding="utf-8")
    assert 'bloodtest_panel("urosentinel")' in src
    assert "_usage_head_counting(app_key) + bloodtest_head()" in src
