import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from twc_rl.env import Obs


def _pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class LLMPolicy(torch.nn.Module):
    """GLAM-style policy: each valid action is scored by its mean token log-prob given the prompt."""

    def __init__(self, model_name: str, lora_r: int = 16, value_head: bool = False, model=None, tokenizer=None):
        super().__init__()
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_name)
        if model is None:
            model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32,
                                                         attn_implementation="eager").to(_pick_device())
        else:
            model.set_attn_implementation("eager")  # custom 4D masks are applied exactly only in eager
        self.device = next(model.parameters()).device
        self.model = get_peft_model(model, LoraConfig(r=lora_r, lora_alpha=32, lora_dropout=0.0,
                                                      target_modules="all-linear"))
        hidden = model.config.hidden_size
        self.value_head = torch.nn.Linear(hidden, 1).to(self.device) if value_head else None

    def lora_parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def value_parameters(self):
        return list(self.value_head.parameters()) if self.value_head is not None else []

    def lora_state(self) -> dict[str, torch.Tensor]:
        return {k: p.detach().clone() for k, p in self.named_parameters() if p.requires_grad}

    def load_lora_state(self, state: dict[str, torch.Tensor]) -> None:
        trainable = {k for k, p in self.named_parameters() if p.requires_grad}
        if set(state) != trainable:
            raise ValueError("checkpoint LoRA/value-head keys do not match the policy")
        self.load_state_dict(state, strict=False)

    def forward(self, prompt: str, actions: list[str]):
        P = self.tokenizer(prompt).input_ids
        A = [self.tokenizer(a, add_special_tokens=False).input_ids for a in actions]
        p = len(P)
        L = p + sum(len(a) for a in A)
        ids = torch.tensor([P + [t for a in A for t in a]], device=self.device)

        # Packed layout: every action attends to the prompt and causally to itself, never to other actions.
        allowed = torch.zeros(L, L, dtype=torch.bool)
        allowed[:, :p] = True
        positions = list(range(p))
        spans, start = [], p
        for a in A:
            end = start + len(a)
            allowed[start:end, start:end] = True
            positions += range(p, p + len(a))
            spans.append((start, end))
            start = end
        allowed &= torch.ones(L, L, dtype=torch.bool).tril()
        dtype = next(self.model.parameters()).dtype
        mask = torch.zeros(L, L, dtype=dtype).masked_fill(~allowed, torch.finfo(dtype).min)

        base = self.model.get_base_model()
        h = base.model(input_ids=ids, attention_mask=mask[None, None].to(self.device),
                       position_ids=torch.tensor([positions], device=self.device)).last_hidden_state[0]

        scores = []
        for (s, e), a in zip(spans, A):
            pred = torch.tensor([p - 1] + list(range(s, e - 1)), device=self.device)
            logp = torch.log_softmax(base.lm_head(h[pred]).float(), -1)
            scores.append(logp[torch.arange(len(a)), torch.tensor(a, device=self.device)].mean())
        value = self.value_head(h[p - 1].float()).squeeze() if self.value_head is not None else None
        return torch.stack(scores), value

    def dist(self, prompt, actions, tau: float = 1.0):
        logits, value = self(prompt, actions)
        return torch.distributions.Categorical(logits=logits / tau), value

    @torch.no_grad()
    def act(self, prompt, actions, greedy: bool, obs: Obs | None = None):
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device.type == "cuda"):
            d, value = self.dist(prompt, actions)
        idx = d.probs.argmax() if greedy else d.sample()
        return int(idx), d.log_prob(idx).item(), value.item() if value is not None else None
