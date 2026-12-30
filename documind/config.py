"""Settings, all from the environment. The defaults talk to Ollama on this machine."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    jwt_secret: str
    db_path: str = "documind.db"
    base_url: str = "http://localhost:11434/v1"
    api_key: str = "ollama"  # Ollama ignores it; OpenAI needs a real one
    chat_model: str = "gemma4:e2b"
    embed_model: str = "nomic-embed-text"
    reasoning_effort: str = "none"  # stops Ollama models from thinking at length; "" leaves it out
    allow_signup: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        e = os.environ
        secret = e.get("JWT_SECRET", "")
        if len(secret) < 32:
            raise SystemExit("Set JWT_SECRET to a random text of at least 32 characters.")
        return cls(jwt_secret=secret, allow_signup=e.get("ALLOW_SIGNUP", "true").lower() == "true", **models_from_env(),
                   db_path=e.get("DB_PATH", cls.db_path))


def models_from_env() -> dict:
    names = {"base_url": "OPENAI_BASE_URL", "api_key": "OPENAI_API_KEY", "chat_model": "CHAT_MODEL",
             "embed_model": "EMBED_MODEL", "reasoning_effort": "REASONING_EFFORT"}
    return {k: os.environ[v] for k, v in names.items() if v in os.environ}
