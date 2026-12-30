"""The tests run the real app against a pretend model server that speaks the OpenAI protocol."""

import json
import re
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient

from documind.api import create_app
from documind.config import Settings


class FakeAI:
    """Embeds by counting words. Chat replies are whatever the test puts in `replies`."""

    def __init__(self):
        self.replies, self.asked, self.down = [], [], False
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                if fake.down:
                    return self.send_error(400)
                if self.path.endswith("/embeddings"):
                    out = {"data": [{"object": "embedding", "index": i, "embedding": fake.vector(t)}
                                    for i, t in enumerate(body["input"])]}
                else:
                    fake.asked.append(body)
                    if fake.replies[0] == "STUCK":
                        return self.fail(500, "prediction aborted, token repeat limit reached")
                    out = {"id": "x", "object": "chat.completion", "created": 0, "choices": [
                        {"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": fake.replies.pop(0)}}]}
                usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
                data = json.dumps({"model": body["model"], "object": "list", "usage": usage} | out).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def fail(self, status, text):
                data = json.dumps({"error": {"message": text}}).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.send_header("x-should-retry", "false")
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @staticmethod
    def vector(text):
        v = [0.0] * 256
        for w in re.findall(r"\w+", re.sub(r"^search_\w+: ", "", text).lower()):
            v[zlib.crc32(w.encode()) % 256] += 1
        return v


@pytest.fixture
def ai():
    fake = FakeAI()
    yield fake
    fake.server.shutdown()


@pytest.fixture
def settings(ai, tmp_path):
    return Settings(jwt_secret="t" * 32, db_path=str(tmp_path / "t.db"), base_url=ai.url)


@pytest.fixture
def client(settings):
    return TestClient(create_app(settings))


@pytest.fixture
def login(client):
    def make(name="anna"):
        token = client.post("/api/signup", json={"name": name, "password": "correct horse"}).json()["token"]
        return {"Authorization": f"Bearer {token}"}
    return make
