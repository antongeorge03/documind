"""The two AI models: one turns text into vectors, one writes. Any OpenAI-style server works."""

import json

import numpy as np
import openai
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from .config import Settings


class Models:
    def __init__(self, s: Settings):
        extra = {"reasoning_effort": s.reasoning_effort} if s.reasoning_effort else {}
        self._chat = ChatOpenAI(model=s.chat_model, base_url=s.base_url, api_key=s.api_key, temperature=0,
                                timeout=120, max_retries=2, use_responses_api=False, **extra)
        self._embed = OpenAIEmbeddings(model=s.embed_model, base_url=s.base_url, api_key=s.api_key,
                                       check_embedding_ctx_length=False, chunk_size=64, timeout=120)
        # nomic models are trained to see these words in front of every text.
        nomic = s.embed_model.startswith("nomic")
        self._doc, self._query = ("search_document: ", "search_query: ") if nomic else ("", "")

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return _unit(self._embed.embed_documents([self._doc + t for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return _unit([self._embed.embed_query(self._query + text)])[0]

    def write(self, prompt: ChatPromptTemplate, **values) -> str:
        return self._run(prompt, self._chat, values)

    def write_json(self, prompt: ChatPromptTemplate, fields: dict[str, str], **values) -> dict:
        """Fills in `fields` (name: JSON type), in that order.

        The server holds the model to this exact shape. Models still go wrong sometimes, and
        that gives an empty dict, never a crash.
        """
        schema = {"type": "object", "properties": {k: {"type": t} for k, t in fields.items()},
                  "required": list(fields), "additionalProperties": False}
        chat = self._chat.bind(response_format={
            "type": "json_schema", "json_schema": {"name": "reply", "strict": True, "schema": schema}})
        raw = self._run(prompt, chat, values)
        try:
            got = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
        except ValueError:
            return {}
        return got if isinstance(got, dict) else {}

    @staticmethod
    def _run(prompt: ChatPromptTemplate, chat, values: dict) -> str:
        try:
            return (prompt | chat | StrOutputParser()).invoke(values).strip()
        except openai.InternalServerError as e:
            # Small models can get stuck repeating themselves until Ollama stops them. That is a
            # useless reply, not a broken server, so it must not look like one.
            if "repeat limit" in str(e):
                return ""
            raise


def _unit(vectors) -> np.ndarray:
    """Length 1, so that a dot product is the cosine similarity."""
    v = np.asarray(vectors, dtype="float32")
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
