import io

import pytest
from pypdf import PdfWriter

from documind import auth
from documind.api import create_app
from documind.config import Settings
from documind.reading import read


def up(client, me, name="a.txt", data=b"The red bicycle is in the cellar."):
    return client.post("/api/documents", files={"file": (name, data)}, headers=me)


def test_everything_needs_a_login(client):
    for method, path in (("GET", "/api/documents"), ("POST", "/api/documents"), ("DELETE", "/api/documents/1"),
                         ("GET", "/api/search?q=x"), ("POST", "/api/ask")):
        assert client.request(method, path).status_code == 401
    assert client.get("/api/documents", headers={"Authorization": "Bearer nonsense"}).status_code == 401


def test_tokens_expire_and_cannot_be_forged(monkeypatch):
    t = auth.make_token(7, "s" * 32)
    assert auth.read_token(t, "s" * 32) == 7 and auth.read_token(t, "x" * 32) is None
    monkeypatch.setattr(auth, "HOURS", -1)
    assert auth.read_token(auth.make_token(7, "s" * 32), "s" * 32) is None


def test_signup_and_login(client):
    who = {"name": "Anna", "password": "correct horse"}
    assert client.post("/api/signup", json=who).status_code == 201
    assert client.post("/api/signup", json=who | {"name": "anna"}).status_code == 409
    assert client.post("/api/login", json=who).status_code == 200
    assert client.post("/api/login", json=who | {"password": "wrong password"}).status_code == 401
    assert client.post("/api/login", json=who | {"name": "bob"}).status_code == 401
    assert client.post("/api/signup", json={"name": "bob", "password": "short"}).status_code == 422


def test_signup_can_be_closed(settings):
    from dataclasses import replace

    from fastapi.testclient import TestClient
    c = TestClient(create_app(replace(settings, allow_signup=False)))
    assert c.post("/api/signup", json={"name": "bob", "password": "long enough"}).status_code == 403


def test_search_ranks_by_meaning_and_updates_after_changes(client, login):
    me = login()
    a = up(client, me).json()["id"]
    up(client, me, "b.txt", b"Soup is served at noon.")
    hits = client.get("/api/search?q=where is the red bicycle", headers=me).json()
    assert [h["document"] for h in hits] == ["a.txt", "b.txt"] and hits[0]["score"] > hits[1]["score"]
    assert client.delete(f"/api/documents/{a}", headers=me).status_code == 204
    assert [h["document"] for h in client.get("/api/search?q=red bicycle", headers=me).json()] == ["b.txt"]


def test_users_never_see_each_others_documents(client, login):
    anna, bob = login("anna"), login("bob")
    doc = up(client, anna).json()["id"]
    assert client.get("/api/search?q=red bicycle", headers=bob).json() == []
    assert client.get("/api/documents", headers=bob).json() == []
    assert client.delete(f"/api/documents/{doc}", headers=bob).status_code == 404
    assert up(client, bob).status_code == 201  # the same file is fine for another user
    assert len(client.get("/api/documents", headers=anna).json()) == 1


def test_documents_survive_a_restart(client, login, settings):
    from fastapi.testclient import TestClient
    me = login()
    up(client, me)
    assert len(TestClient(create_app(settings)).get("/api/search?q=bicycle", headers=me).json()) == 1


def test_changing_the_embedding_model_is_refused(client, settings):
    from dataclasses import replace
    with pytest.raises(SystemExit, match="EMBED_MODEL"):
        create_app(replace(settings, embed_model="other"))


def empty_pdf():
    b = io.BytesIO()
    w = PdfWriter()
    w.add_blank_page(100, 100)
    w.write(b)
    return b.getvalue()


@pytest.mark.parametrize("name,data,message", [
    ("a.exe", b"x", "only .pdf"), ("a.pdf", b"not a pdf", "damaged"), ("a.pdf", empty_pdf(), "no text"),
    ("a.txt", b"", "no text"), ("a.txt", b"\xff\xfe\x00", "UTF-8")])
def test_bad_files_are_explained(client, login, name, data, message):
    r = up(client, login(), name, data)
    assert r.status_code == 422 and message in r.json()["detail"]


def test_repeats_and_large_files(client, login, monkeypatch):
    me = login()
    assert up(client, me).status_code == 201 and up(client, me).status_code == 409
    monkeypatch.setattr("documind.api.MAX_BYTES", 10)
    assert up(client, me, "b.txt", b"x" * 11).status_code == 413


def test_long_text_is_split_with_nothing_lost():
    chunks = read("long.txt", " ".join(f"word{i}" for i in range(2000)).encode())
    assert len(chunks) > 5 and max(len(t) for _, t in chunks) <= 1200
    assert {w for _, t in chunks for w in t.split()} == {f"word{i}" for i in range(2000)}


def test_model_server_down_gives_a_clear_message(client, login, ai):
    me = login()
    ai.down = True
    r = up(client, me)
    assert r.status_code == 503 and "Ollama" in r.json()["detail"]
    assert client.get("/api/documents", headers=me).json() == []  # nothing half-saved


def test_a_weak_secret_is_refused(monkeypatch):
    monkeypatch.setenv("JWT_SECRET", "short")
    with pytest.raises(SystemExit):
        Settings.from_env()
