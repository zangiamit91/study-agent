"""A fake model: no network, no key, and the test decides exactly what the 'model' answers."""
import re

import numpy as np

from study_agent.llm import LLMBusy, ToolCall


class FakeLLM:
    models = ("model-a", "model-b")

    def __init__(self, answer=None, script=None, busy=()):
        self.answer, self.script, self.busy = answer, script, busy
        self.prompts, self.used, self.replies = [], [], []

    def embed(self, texts, *, is_question=False):
        # Bag of words hashed to 256 numbers: shared words mean similar vectors.
        out = np.zeros((len(texts), 256), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.casefold()):
                out[row, sum(map(ord, word)) * 7 % 256] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)

    def json(self, system, prompt, schema):
        self.prompts.append(prompt)
        return self.answer(prompt) if callable(self.answer) else self.answer

    def conversation(self, model, system, tools):
        self.used.append(model)
        return FakeConversation(self, model)


class FakeConversation:
    def __init__(self, llm, model):
        self.llm, self.model, self.step = llm, model, 0

    def start(self, text):
        return self._next([])

    def reply(self, results):
        self.llm.replies.append(results)
        return self._next(results)

    def _next(self, results):
        if self.model in self.llm.busy:
            raise LLMBusy("busy")
        action = self.llm.script[min(self.step, len(self.llm.script) - 1)]
        self.step += 1
        name, args = action(results) if callable(action) else action
        return [ToolCall(name, args)]
