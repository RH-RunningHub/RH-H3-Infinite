"""CPU unit tests for the Unified Bilingual Demo Web Studio API (`rh_infinite/demo_web/`)."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from rh_infinite.demo_web.app import build_app


def _make_client(tmp_path: Path, *, default_engine: str = "h3", default_gpus: int = 8) -> TestClient:
    app = build_app(
        tmp_path / "live_run",
        cinema_root=tmp_path / "cinema_projects",
        realita_root=tmp_path / "realita_outputs",
        default_engine=default_engine,
        default_gpus=default_gpus,
    )
    return TestClient(app)


def test_index_static_assets_and_zero_cdn(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    r = client.get("/")
    assert r.status_code == 200
    assert "/static/studio.css" in r.text
    assert "/static/studio.js" in r.text
    assert "/static/vendor/hls.min.js" in r.text
    assert "cdn.jsdelivr.net" not in r.text
    assert "unpkg.com" not in r.text

    css = client.get("/static/studio.css")
    assert css.status_code == 200
    assert "object-fit: contain !important" in css.text

    hls = client.get("/static/vendor/hls.min.js")
    assert hls.status_code == 200 and len(hls.content) > 10_000


def test_health_and_dual_engine_switcher(tmp_path: Path) -> None:
    client = _make_client(tmp_path, default_engine="h3", default_gpus=8)

    h = client.get("/api/v1/health")
    assert h.status_code == 200
    hb = h.json()
    assert hb["ok"] is True and hb["engine"] == "h3" and hb["gpus"] == 8

    eng0 = client.get("/api/v1/engine")
    assert eng0.status_code == 200
    assert eng0.json()["engine"] == "h3"

    sw = client.post("/api/v1/engine", json={"engine": "realita", "gpus": 4})
    assert sw.status_code == 200
    swb = sw.json()
    assert swb["ok"] is True and swb["engine"] == "realita" and swb["gpus"] == 4

    h2 = client.get("/api/v1/health").json()
    assert h2["engine"] == "realita" and h2["gpus"] == 4

    ctrl = [
        json.loads(line)
        for line in (tmp_path / "live_run" / "session_control.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert ctrl[-1]["action"] == "switch_engine" and ctrl[-1]["engine"] == "realita"

    # Reject unsupported engine or GPU count
    assert client.post("/api/v1/engine", json={"engine": "unknown"}).status_code == 422
    assert client.post("/api/v1/engine", json={"engine": "h3", "gpus": 3}).status_code == 422


def test_live_hosts_chat_mode_persona_switch_and_egress_redaction(tmp_path: Path) -> None:
    run_dir = tmp_path / "live_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "ready.json").write_text(
        json.dumps(
            {
                "ready": True,
                "width": 768,
                "height": 1344,
                "host_id": "chloe_neon_en_female",
                "host_name": "Chloe",
                "language": "en",
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "effective_config.json").write_text(json.dumps({"engine": {"width": 768}}), encoding="utf-8")

    client = _make_client(tmp_path)

    st = client.get("/api/v1/status")
    assert st.status_code == 200 and st.json()["host_id"] == "chloe_neon_en_female"
    assert client.get("/api/status").json()["host_id"] == "chloe_neon_en_female"
    assert client.get("/api/v1/config").json()["engine"]["width"] == 768

    hosts = client.get("/api/v1/hosts")
    assert hosts.status_code == 200
    ids = {h["host_id"] for h in hosts.json()["hosts"]}
    assert {"chloe_neon_en_female", "xiaoman_beach_9x16"}.issubset(ids)

    # Chat & mode queues
    assert client.post("/api/v1/chat", json={"type": "chat", "text": "Hi!", "nickname": "Sam"}).status_code == 200
    assert client.post("/api/v1/mode", json={"mode": "proactive"}).status_code == 200
    assert client.post("/api/v1/mode", json={"mode": "invalid"}).status_code == 400

    # Persona & session switch validation
    assert client.post("/api/v1/session/persona", json={}).status_code == 400
    assert client.post("/api/v1/session/persona", json={"name": "Chloe V2"}).status_code == 200
    assert client.post("/api/v1/session/switch", json={"width": 770, "height": 1344}).status_code == 400
    assert client.post("/api/v1/session/switch", json={"host": "xiaoman_beach_9x16", "width": 768, "height": 1344}).status_code == 200

    # Upload validation
    assert (
        client.post(
            "/api/v1/session/upload?kind=image",
            files={"file": ("bad.exe", b"nope", "application/octet-stream")},
        ).status_code
        == 400
    )
    r_up = client.post(
        "/api/v1/session/upload?kind=image",
        files={"file": ("ref.png", b"\x89PNG\r\n\x1a\nfake", "image/png")},
    )
    assert r_up.status_code == 200 and Path(r_up.json()["path"]).is_file()

    # Egress sink validation & secret redaction
    assert client.post("/api/v1/egress/sinks", json={"protocol": "rtmp", "url": "http://bad"}).status_code == 400
    r_rtmp = client.post(
        "/api/v1/egress/sinks",
        json={"protocol": "rtmp", "url": "rtmp://live.example.com/app/secret_stream_key_999"},
    )
    assert r_rtmp.status_code == 200
    body = r_rtmp.json()
    assert "secret_stream_key_999" not in body["target"] and "***" in body["target"]
    assert client.delete(f"/api/v1/egress/sinks/{body['sink_id']}").status_code == 200
    assert client.post("/api/v1/egress/record", json={"action": "start"}).status_code == 200


def test_realita_and_cinema_subrouters(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    # Realita presets, jobs & upload
    r_pre = client.get("/api/v1/realita/presets")
    assert r_pre.status_code == 200
    pb = r_pre.json()
    assert pb["engine"] == "realita"
    assert pb["durations_s"] == [5, 15, 30, 60]
    assert pb["max_ref_images"] == 6

    r_jobs = client.get("/api/v1/realita/jobs")
    assert r_jobs.status_code == 200 and r_jobs.json()["jobs"] == []

    r_up_r = client.post(
        "/api/v1/realita/upload?kind=image",
        files={"file": ("portrait.jpg", b"\xff\xd8\xff\xe0fake", "image/jpeg")},
    )
    assert r_up_r.status_code == 200 and r_up_r.json()["ok"] is True

    # Cinema projects & upload
    r_cp = client.get("/api/v1/cinema/projects")
    assert r_cp.status_code == 200 and r_cp.json()["projects"] == []

    r_up_c = client.post(
        "/api/v1/cinema/upload?kind=image",
        files={"file": ("hero.png", b"\x89PNG\r\n\x1a\nfake", "image/png")},
    )
    assert r_up_c.status_code == 200 and r_up_c.json()["ok"] is True
