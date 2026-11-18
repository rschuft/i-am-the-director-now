from fastapi.testclient import TestClient

from i_am_the_director_now import __version__
from i_am_the_director_now.server.api import create_app, uvicorn_config
from i_am_the_director_now.settings import load_settings


def test_health_route_responds() -> None:
    with TestClient(create_app(load_settings())) as client:
        response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": __version__}


def test_placeholder_page_served() -> None:
    with TestClient(create_app(load_settings())) as client:
        response = client.get("/")
    assert response.status_code == 200
    assert "I Am the Director Now" in response.text


def test_server_binds_ipv4_loopback_only() -> None:
    config = uvicorn_config(load_settings(port=8766))
    assert config.host == "127.0.0.1"
    assert config.port == 8766
    assert config.uds is None
    assert config.fd is None
