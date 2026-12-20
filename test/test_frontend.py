from fastapi.testclient import TestClient

from main import app


def test_app_page_is_served():
    # No lifespan context, so no external services are needed.
    response = TestClient(app).get("/app")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "NishGPT" in response.text
