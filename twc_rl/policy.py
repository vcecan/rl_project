import torch
from transformers import AutoTokenizer


class LLMPolicy(torch.nn.Module):
    """Rank valid commands by mean token log probability under frozen Qwen."""

    def __init__(self, model_name, model):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = model
        self.device = next(model.parameters()).device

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

        base = self.model
        h = base.model(input_ids=ids, attention_mask=mask[None, None].to(self.device),
                       position_ids=torch.tensor([positions], device=self.device)).last_hidden_state[0]

        scores = []
        for (s, e), a in zip(spans, A):
            pred = torch.tensor([p - 1] + list(range(s, e - 1)), device=self.device)
            logp = torch.log_softmax(base.lm_head(h[pred]).float(), -1)
            scores.append(logp[torch.arange(len(a)), torch.tensor(a, device=self.device)].mean())
        return torch.stack(scores)
