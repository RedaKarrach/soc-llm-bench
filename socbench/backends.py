"""Model backends.

Every backend exposes the same small interface so tasks never care where the
text comes from:

    gen = backend.generate(prompt, max_new_tokens=60)
    gen.text, gen.seconds, gen.tokens

HFBackend   - local Hugging Face model through transformers (GPU or CPU)
OllamaBackend - model served by a local Ollama instance
MockBackend - rule-based fake used by the tests and by `socbench run --dry-run`
"""

from __future__ import annotations

import gc
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass
class Generation:
    text: str
    seconds: float
    tokens: int


@dataclass
class Backend:
    name: str
    params_m: float | None = None
    vram_gb: float | None = None
    calls: list[Generation] = field(default_factory=list)

    def _generate(self, prompt: str, max_new_tokens: int) -> Generation:  # pragma: no cover
        raise NotImplementedError

    def generate(self, prompt: str, max_new_tokens: int = 60) -> Generation:
        gen = self._generate(prompt, max_new_tokens)
        self.calls.append(gen)
        return gen

    def close(self) -> None:
        pass


class HFBackend(Backend):
    def __init__(self, name: str, model_id: str, quant: str | None = None):
        super().__init__(name=name)
        import torch
        from transformers import pipeline

        self._torch = torch
        cuda = torch.cuda.is_available()
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        model_kwargs = {}
        if quant == "4bit":
            from transformers import BitsAndBytesConfig

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16
            )

        self.pipe = pipeline(
            "text-generation",
            model=model_id,
            torch_dtype=torch.float16 if cuda else torch.float32,
            device_map="auto",
            model_kwargs=model_kwargs,
        )
        # Note: with 4-bit weights numel() counts packed values, so this
        # undercounts. Compare parameter counts on fp16 runs only.
        self.params_m = sum(p.numel() for p in self.pipe.model.parameters()) / 1e6
        self.vram_gb = torch.cuda.max_memory_allocated() / 1e9 if cuda else None

    def _generate(self, prompt: str, max_new_tokens: int) -> Generation:
        t0 = time.time()
        out = self.pipe(
            [{"role": "user", "content": prompt}],
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        seconds = time.time() - t0
        text = out[0]["generated_text"][-1]["content"]
        tokens = len(self.pipe.tokenizer(text)["input_ids"])
        return Generation(text.strip(), seconds, tokens)

    def peak_vram_gb(self) -> float | None:
        if self._torch.cuda.is_available():
            return self._torch.cuda.max_memory_allocated() / 1e9
        return None

    def close(self) -> None:
        # Drop every reference held by this object, otherwise the weights
        # stay on the GPU while the next model loads.
        self.pipe = None
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()


class OllamaBackend(Backend):
    def __init__(self, name: str, model_id: str, host: str = "http://localhost:11434"):
        super().__init__(name=name)
        import requests

        self._requests = requests
        self.model_id = model_id
        self.host = host.rstrip("/")

    def _generate(self, prompt: str, max_new_tokens: int) -> Generation:
        t0 = time.time()
        r = self._requests.post(
            f"{self.host}/api/chat",
            json={
                "model": self.model_id,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "options": {"temperature": 0, "num_predict": max_new_tokens},
            },
            timeout=300,
        )
        r.raise_for_status()
        data = r.json()
        seconds = time.time() - t0
        text = data["message"]["content"]
        tokens = int(data.get("eval_count") or len(text.split()))
        return Generation(text.strip(), seconds, tokens)


def _mock_answer(prompt: str) -> str:
    """Cheap keyword rules. Good enough to exercise the whole pipeline."""
    p = prompt.lower()
    if "technique id" in p:
        alert = p.rsplit("alert:", 1)[-1]
        table = {"password": "T1110", "login": "T1110", "macro": "T1204.002",
                 "upload": "T1048", "sudo": "T1548.003", "link": "T1566.002"}
        for k, v in table.items():
            if k in alert:
                return v
        return "NONE"
    if "categories:" in p:
        alert = p.rsplit("alert:", 1)[-1]
        table = {"failed": "brute_force", "password": "brute_force", "macro": "malware",
                 "upload": "exfiltration", "dns": "exfiltration", "mail": "phishing",
                 "link": "phishing", "sudo": "privilege_escalation",
                 "admin": "privilege_escalation"}
        for k, v in table.items():
            if k in alert:
                return v
        return "normal"
    if "for each indicator" in p:
        block = p.split("indicators:", 1)[-1]
        lines = [ln.strip("- ").strip() for ln in block.splitlines() if ln.strip().startswith("-")]
        return "\n".join(f"{ln} | unknown" for ln in lines) or "NONE"
    if "extract all" in p:
        text = p.rsplit("text:", 1)[-1]
        found = re.findall(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", text)
        return "\n".join(found) if found else "NONE"
    if "cvss" in p:
        return "I don't have information about this vulnerability."
    return "OK"


class MockBackend(Backend):
    def __init__(self, name: str = "mock", responder: Callable[[str], str] | None = None):
        super().__init__(name=name, params_m=0.0, vram_gb=0.0)
        self.responder = responder or _mock_answer

    def _generate(self, prompt: str, max_new_tokens: int) -> Generation:
        t0 = time.perf_counter()
        text = self.responder(prompt)
        return Generation(text.strip(), max(time.perf_counter() - t0, 1e-4), len(text.split()))


def make_backend(spec: dict, dry_run: bool = False) -> Backend:
    name = spec["name"]
    if dry_run:
        return MockBackend(name=name)
    kind = spec.get("backend", "hf")
    if kind == "hf":
        return HFBackend(name, spec["id"], quant=spec.get("quant"))
    if kind == "ollama":
        return OllamaBackend(name, spec["id"], host=spec.get("host", "http://localhost:11434"))
    if kind == "mock":
        return MockBackend(name)
    raise ValueError(f"unknown backend: {kind}")
