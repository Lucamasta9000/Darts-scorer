import re
from pathlib import Path

from oche.server import create_app


def _make_app(tmp_path: Path):
    return create_app(
        config_path=tmp_path / "config.json",
        state_path=tmp_path / "game_state.json",
        start_camera=False,
    )


def test_index_and_calibrate_render_valid_html_with_theme_bootstrap_and_es_modules(tmp_path: Path):
    app = _make_app(tmp_path)
    client = app.test_client()

    for path in ("/", "/calibrate"):
        res = client.get(path)
        assert res.status_code == 200
        html = res.get_data(as_text=True)
        assert "<!DOCTYPE html>" in html
        assert "oche-theme" in html  # inline anti-FOUC theme init in <head>
        assert 'type="module"' in html
        assert 'id="theme-toggle"' in html


def test_static_css_and_js_assets_served_with_200(tmp_path: Path):
    app = _make_app(tmp_path)
    client = app.test_client()

    for asset in (
        "/static/css/tokens.css",
        "/static/css/layout.css",
        "/static/css/components.css",
        "/static/js/api.js",
        "/static/js/audio.js",
        "/static/js/ui.js",
        "/static/js/match.js",
        "/static/js/calibrate.js",
    ):
        res = client.get(asset)
        assert res.status_code == 200, f"Missing static asset: {asset}"
        assert len(res.data) > 50


def test_templates_contain_no_inline_onclick_handlers_and_no_external_blocking_fonts(tmp_path: Path):
    app = _make_app(tmp_path)
    client = app.test_client()

    for path in ("/", "/calibrate"):
        html = client.get(path).get_data(as_text=True)
        assert re.search(r"\bonclick\s*=", html, flags=re.IGNORECASE) is None
        assert "fonts.googleapis.com" not in html
        assert "cdn." not in html


def test_index_escapes_malicious_player_name_and_js_uses_escape_helper(tmp_path: Path):
    app = _make_app(tmp_path)
    client = app.test_client()
    payload_name = '<img src=x onerror="alert(1)">'
    client.post("/api/new_game", json={"players": [payload_name], "start_score": 501})
    html = client.get("/").get_data(as_text=True)
    assert payload_name not in html

    js_match = client.get("/static/js/match.js").get_data(as_text=True)
    assert "escapeHtml" in js_match or "textContent" in js_match
