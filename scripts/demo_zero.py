"""Direct Qwen action scores, cached by the public observation and recent dialogue."""

import hashlib
import json
from collections import deque
from pathlib import Path

import torch

from twc_rl.prompt import build_prompt
from twc_rl.semantic_memory import MODEL

CACHE = Path("data/qwen_zero.json")


class ZeroShot:
    scores = transfer = None

    def __init__(self):
        self.model = None
        self.cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
        self.history = deque(maxlen=3)

    def new_memory(self):
        self.history.clear()
        return self

    def update(self, obs, action, nxt):
        self.history.append((action, nxt.text))

    def load(self):
        from huggingface_hub import try_to_load_from_cache
        from transformers import AutoModelForCausalLM
        from twc_rl.policy import LLMPolicy

        config = try_to_load_from_cache(MODEL, "config.json")
        source = str(Path(config).parent) if isinstance(config, str) else MODEL
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float32
        if device == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        base = AutoModelForCausalLM.from_pretrained(source, dtype=dtype, attn_implementation="eager")
        self.model = LLMPolicy(source, model=base.to(device)).eval()

    def key(self, obs):
        state = (obs.goal, obs.text, obs.inventory, obs.actions, list(self.history))
        return hashlib.sha256(json.dumps(state).encode()).hexdigest()

    def cached(self, obs):
        return self.key(obs) in self.cache

    @torch.inference_mode()
    def logits(self, obs):
        key = self.key(obs)
        if key not in self.cache:
            if self.model is None:
                self.load()
            prompt = build_prompt(self.model.tokenizer, obs, list(self.history))
            first = next(self.model.parameters())
            with torch.autocast("cuda", dtype=first.dtype, enabled=first.is_cuda):
                scores = self.model(prompt, obs.actions)
            self.cache[key] = scores.tolist()
        return torch.tensor(self.cache[key])
