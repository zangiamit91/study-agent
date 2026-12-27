"""The only file that talks to Gemini. Everything else works with this small interface, so tests use a fake."""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_MODELS = "gemini-3.5-flash-lite,gemini-3.6-flash,gemini-3.8-flash,gemini-3.7-flash,gemini-3.5-flash"
TIMEOUT_MS = 25_000  # an overloaded model can hang for a minute; it is faster to try the next one
RETRY_AFTER = 2  # seconds
EMBED_MODEL = "gemini-embedding-001"
EMBED_SIZE = 768
EMBED_BATCH = 50
EMBED_WAIT = 60  # seconds. The free quota is 100 texts a minute, so a long file needs a pause


class LLMError(RuntimeError):
    """The model could not do the job. The message is shown to the learner."""


class LLMBusy(LLMError):
    """This model is overloaded or out of free quota: another model may still work."""


@dataclass
class ToolCall:
    name: str
    args: dict


def read_env(path: Path) -> dict[str, str]:
    """Read the KEY=value lines of a settings file."""
    values = {}
    data = path.read_bytes()
    encoding = "utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"  # Windows tools write both
    for line in data.decode(encoding, "replace").replace("\0", "").splitlines():
        key, separator, value = line.partition("=")
        if separator and not key.lstrip().startswith("#") and value.strip():
            values[key.strip()] = value.strip().strip("\"'")
    return values


def load_env(path: Path = Path(".env")) -> None:
    """Load .env. Values that are already in the environment win."""
    if path.is_file():
        for key, value in read_env(path).items():
            os.environ.setdefault(key, value)


def _api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "")
    if not key and os.environ.get("STUDY_KEY_FILE"):
        try:
            key = read_env(Path(os.environ["STUDY_KEY_FILE"])).get("GEMINI_API_KEY", "")
        except OSError as error:
            raise LLMError("The file in STUDY_KEY_FILE could not be read.") from error
    if not key:
        raise LLMError("No Gemini API key. Copy .env.example to .env and add your key.")
    return key


class Gemini:
    def __init__(self):
        from google import genai

        self.models = [m.strip() for m in os.environ.get("STUDY_MODELS", DEFAULT_MODELS).split(",") if m.strip()]
        self._client = genai.Client(api_key=_api_key(), http_options={"timeout": TIMEOUT_MS})

    def _call(self, function, **arguments):
        import httpx
        from google.genai import errors

        try:
            try:
                return function(**arguments)
            except errors.ServerError as error:
                if error.code not in (500, 503):
                    raise
                time.sleep(RETRY_AFTER)  # a short spike: once more, so the coach does not lose its work
                return function(**arguments)
        except errors.APIError as error:
            self._try_last(arguments["model"])
            if error.code == 429:
                raise LLMBusy("The free Gemini quota is used up for now. Wait a minute, or try again tomorrow.") from error
            # 404: a model that was retired. The next one in the list can still answer.
            kind = LLMBusy if error.code in (404, 500, 503, 504) else LLMError
            raise kind(f"Gemini answered with error {error.code}: {(error.message or '')[:200]}") from error
        except httpx.HTTPError as error:
            self._try_last(arguments["model"])
            raise LLMBusy(f"Gemini did not answer ({type(error).__name__}).") from error

    def _try_last(self, model: str) -> None:
        """A model that just failed goes to the end of the line, so the next request does not wait for it again."""
        if model in self.models:
            self.models = [m for m in self.models if m != model] + [model]

    def embed(self, texts: list[str], *, is_question: bool = False) -> np.ndarray:
        """Text -> vectors. Texts with a similar meaning get vectors that point in a similar direction."""
        vectors = []
        for start in range(0, len(texts), EMBED_BATCH):
            request = {"model": EMBED_MODEL, "contents": texts[start:start + EMBED_BATCH], "config": {
                "task_type": "RETRIEVAL_QUERY" if is_question else "RETRIEVAL_DOCUMENT",
                "output_dimensionality": EMBED_SIZE}}
            try:
                result = self._call(self._client.models.embed_content, **request)
            except LLMBusy:
                if is_question:  # the learner is waiting: say it now
                    raise
                time.sleep(EMBED_WAIT)
                result = self._call(self._client.models.embed_content, **request)
            vectors += [e.values for e in result.embeddings]
        array = np.array(vectors, dtype=np.float32)
        return array / np.linalg.norm(array, axis=1, keepdims=True)

    def json(self, system: str, prompt: str, schema: dict) -> dict:
        """One question, one JSON answer. Tries the next model when one is busy or answers with broken JSON."""
        problem: LLMError = LLMError("No model is configured.")
        for model in list(self.models):
            try:
                result = self._call(
                    self._client.models.generate_content, model=model, contents=prompt,
                    config={"system_instruction": system, "response_mime_type": "application/json",
                            "response_schema": schema, "temperature": 0.2,
                            "automatic_function_calling": {"disable": True}})
                return json.loads(result.text or "")
            except LLMBusy as error:
                problem = error
            except ValueError:
                problem = LLMError(f"{model} did not return valid JSON.")
        raise problem

    def conversation(self, model: str, system: str, tools: list[dict]) -> Conversation:
        return Conversation(self, model, system, tools)


class Conversation:
    """A chat in which the model may only answer by calling one of our tools."""

    def __init__(self, llm: Gemini, model: str, system: str, tools: list[dict]):
        self._llm, self._model, self._history = llm, model, []
        self._config = {
            "system_instruction": system, "temperature": 0.4,
            "tools": [{"function_declarations": tools}],
            "tool_config": {"function_calling_config": {"mode": "ANY"}},
            "automatic_function_calling": {"disable": True},
        }

    def start(self, text: str) -> list[ToolCall]:
        return self._send([{"text": text}])

    def reply(self, results: list[tuple[ToolCall, dict]]) -> list[ToolCall]:
        return self._send([{"function_response": {"name": call.name, "response": result}} for call, result in results])

    def _send(self, parts: list[dict]) -> list[ToolCall]:
        self._history.append({"role": "user", "parts": parts})
        result = self._llm._call(self._llm._client.models.generate_content, model=self._model,
                                 contents=self._history, config=self._config)
        if not result.candidates or not result.candidates[0].content:
            raise LLMBusy(f"{self._model} returned an empty answer.")
        self._history.append(result.candidates[0].content)
        return [ToolCall(c.name, dict(c.args or {})) for c in result.function_calls or []]
