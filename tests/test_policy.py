import pytest
import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from twc_rl.policy import LLMPolicy

PROMPT = "<|im_start|>user\nYou see a sock.<|im_end|>\n<|im_start|>assistant\n"
ACTS = ["take sock", "put sock in drawer", "go east"]


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")


def make_policy(tok, value_head=False):
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=64, num_hidden_layers=2,
                                         num_attention_heads=4, num_key_value_heads=2, intermediate_size=128))
    return LLMPolicy("unused", value_head=value_head, model=model, tokenizer=tok)


@pytest.fixture
def policy(tok):
    return make_policy(tok)


@pytest.fixture
def policy_with_value(tok):
    return make_policy(tok, value_head=True)


def naive_mean_logprob(policy, prompt, action):
    p = policy.tokenizer(prompt).input_ids
    a = policy.tokenizer(action, add_special_tokens=False).input_ids
    ids = torch.tensor([p + a], device=policy.device)
    logp = torch.log_softmax(policy.model(input_ids=ids).logits[0].float(), -1)
    return torch.stack([logp[len(p) - 1 + j, t] for j, t in enumerate(a)]).mean()


def test_packed_scores_match_naive(policy):
    prompt, acts = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n", ["take sock", "put sock in drawer", "go east"]
    packed, _ = policy(prompt, acts)
    naive = torch.stack([naive_mean_logprob(policy, prompt, a) for a in acts])
    assert torch.allclose(packed, naive, atol=1e-4)


def test_probs_sum_to_one_and_grad_reaches_lora(policy):
    d, _ = policy.dist(PROMPT, ACTS)
    assert torch.isclose(d.probs.sum(), torch.tensor(1.0))
    d.log_prob(torch.tensor(0)).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.lora_parameters())


def test_single_action(policy):  # Review Focus 1
    idx, logp, _ = policy.act(PROMPT, ["take sock"], greedy=False)
    assert idx == 0 and logp == pytest.approx(0.0, abs=1e-6)


def test_value_head_is_scalar(policy_with_value):
    _, v = policy_with_value(PROMPT, ACTS)
    assert v.shape == ()
