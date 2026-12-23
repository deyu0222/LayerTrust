"""OpenAI-compatible LLM client with a disk cache and several endpoints.

On Kaggle we run one llama.cpp `llama-server` per T4 GPU (ports 8080, 8081)
and spread requests over both. Every response is cached in SQLite, keyed by
the full request, so a run that Kaggle stops can resume without repeating
calls, and every number in the paper can be traced to a stored response.
"""

import hashlib
import itertools
import json
import os
import re
import sqlite3
import threading
import time

import requests


class LLM:
    def __init__(self, endpoints=None, model="qwen3-8b", cache_path="cache/llm.sqlite",
                 temperature=0.0, max_tokens=512, timeout=600, think=False):
        eps = endpoints or os.environ.get("LT_ENDPOINTS", "http://127.0.0.1:8080/v1")
        self.endpoints = [e.strip().rstrip("/") for e in eps.split(",")] if isinstance(eps, str) else eps
        self._rr = itertools.cycle(self.endpoints)
        # LT_MODEL selects the served model name (cross-model runs); it is part of the cache key.
        self.model = os.environ.get("LT_MODEL", model)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.think = think
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        self._db = sqlite3.connect(cache_path, check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, req TEXT, resp TEXT, t REAL)")
        self._lock = threading.Lock()
        self.calls = self.hits = 0

    def _key(self, payload):
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def chat(self, messages, temperature=None, max_tokens=None, seed=0, tag=""):
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self.max_tokens,
            "seed": seed,
            "chat_template_kwargs": {"enable_thinking": self.think},
        }
        # Models served with the Mistral tokenizer reject chat_template_kwargs.
        # Default keeps the key, so cached Qwen3-8B requests keep their cache keys.
        if os.environ.get("LT_NO_TEMPLATE_KWARGS"):
            payload.pop("chat_template_kwargs")
        # Reasoning models (gpt-oss): low effort and extra tokens for the hidden reasoning,
        # so that short answers (judge: 5 tokens) are not cut off before the final channel.
        effort = os.environ.get("LT_REASONING_EFFORT")
        if effort:
            payload["reasoning_effort"] = effort
            payload["max_tokens"] += int(os.environ.get("LT_REASONING_TOKENS", "1024"))
        k = self._key(payload)
        with self._lock:
            row = self._db.execute("SELECT resp FROM c WHERE k=?", (k,)).fetchone()
        if row:
            self.hits += 1
            return row[0]
        last = None
        for attempt in range(5):
            ep = next(self._rr)
            try:
                r = requests.post(f"{ep}/chat/completions", json=payload, timeout=self.timeout)
                r.raise_for_status()
                text = r.json()["choices"][0]["message"]["content"] or ""
                text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
                with self._lock:
                    self._db.execute("INSERT OR REPLACE INTO c VALUES (?,?,?,?)",
                                     (k, json.dumps(payload), text, time.time()))
                    self._db.commit()
                self.calls += 1
                return text
            except Exception as e:  # network error or server restart
                last = e
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"LLM request failed after retries: {last}")

    def json(self, messages, default=None, **kw):
        """Ask for JSON and parse the first JSON object or array in the reply."""
        text = self.chat(messages, **kw)
        m = re.search(r"(\{.*\}|\[.*\])", text, re.S)
        if not m:
            return default
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            return default


class ScriptedLLM:
    """Offline stand-in used by the unit tests. It never calls a server."""

    def __init__(self, fn):
        self.fn = fn
        self.calls = self.hits = 0

    def chat(self, messages, **kw):
        self.calls += 1
        return self.fn(messages)

    def json(self, messages, default=None, **kw):
        text = self.chat(messages)
        m = re.search(r"(\{.*\}|\[.*\])", text, re.S)
        try:
            return json.loads(m.group(1)) if m else default
        except json.JSONDecodeError:
            return default
