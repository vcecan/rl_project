# Implementation Project — RL Fine-Tuning Qwen2.5-0.5B on TextWorld Commonsense

8 Dec 2026 · Valerian Cecan

> Source: the original project plan (Claude Doc), copied verbatim below, followed by **Amendments from review (2026-12-08)**. Where an amendment and the original disagree, the amendment wins.

## Summary

We fine-tune Qwen2.5-0.5B-Instruct with our own RL loop to tidy up houses in TextWorld Commonsense (TWC): put each object where it belongs, using common sense. The environment comes ready from the TextWorldExpress package, so we write only the agent, the RL algorithms and the evaluation.

Key design choice: the LLM scores actions instead of writing them. Every turn the environment gives a list of valid actions. The model computes the log-probability of each action given the prompt, and a softmax over those scores is the policy. This follows GLAM (Carta et al., ICML 2023) and gives us a clean discrete policy: no parsing errors, short sequences, and the textbook policy-gradient formulas apply directly.

Stack. Python 3.10, PyTorch, Hugging Face Transformers + PEFT (LoRA), TextWorldExpress (needs Java), Weights & Biases or a CSV log. Runs on a free Kaggle / Colab T4.

## Environment

Source: TextWorldExpress, a fast re-implementation of TextWorld games including TWC. It generates unlimited games from seeds, lists valid actions each turn, and can return the gold (shortest) action sequence.

Install (on Kaggle/Colab):

```
apt-get install -y openjdk-8-jre-headless   # TextWorldExpress needs Java 1.8
pip install textworld-express
```

The README uses Python 3.8 in a conda env; check that it installs on Kaggle's default Python on day one.

API we use:

```python
from textworld_express import TextWorldExpressEnv

env = TextWorldExpressEnv(envStepLimit=50)
env.load(gameName="twc", gameParams="numLocations=1,numItemsToPutAway=1,includeDoors=0,limitInventorySize=0")
obs, infos = env.reset(seed=0, gameFold="train", generateGoldPath=True)
valid = sorted(infos["validActions"])
obs, reward, done, infos = env.step(valid[0])
gold = env.getGoldActionSequence()
```

TWC parameters: numLocations 1–3 (default 3), numItemsToPutAway 1–10 (default 4), includeDoors 0/1, limitInventorySize 0/1.

Our difficulty levels (curriculum arms):

| Level | numLocations | numItemsToPutAway | Roughly matches |
|---|---|---|---|
| L1 | 1 | 1 | TWC easy |
| L2 | 1 | 2 | TWC medium |
| L3 | 1 | 3 | TWC medium |
| L4 | 2 | 4 | between medium and hard |
| L5 | 3 | 6 | TWC hard |

Folds. TextWorldExpress uses separate object lists for train, development and test games, so the test fold contains objects never seen in training. This is our generalization test. The README shows gameFold="train"; confirm the exact names of the other two folds when installing.

Seeds. Training seeds 0–99,999; fixed evaluation sets of 200 seeds per level on the dev and test folds.

## Architecture

Each turn the environment's observation becomes a prompt, the policy scores every valid action and samples one; finished episodes go to the RL update and report per-level success to the curriculum.

### Repository layout

```
twc-rl/
  configs/            # one YAML per experiment (algorithm, level schedule, seeds)
  twc_rl/
    env.py            # TWC wrapper: levels, folds, prompt-ready observations
    prompt.py         # builds the text prompt from goal, observation, history
    policy.py         # LLM + LoRA, action scoring, value head
    rollout.py        # plays episodes, stores (state, actions, chosen, logp, reward)
    algos/
      reinforce.py    # REINFORCE, REINFORCE + baseline
      grpo.py         # group-relative advantages + clipping
      ppo.py          # PPO with value head + GAE
    curriculum.py     # fixed, uniform, UCB1, Thompson level selection
    evaluate.py       # success rate, steps, per-level and per-fold reports
    baselines.py      # random, zero-shot LLM, gold path, DQN on bag-of-words
  scripts/
    train.py          # main loop: pick level -> rollouts -> update -> log -> checkpoint
    eval.py
  notebooks/          # Kaggle notebooks that call scripts/
  tests/              # env wrapper and advantage computations
```

### Module specifications

**env.py — environment wrapper**
- make_env(level, fold, step_limit=50) loads TWC with that level's parameters.
- reset(seed) -> Obs and step(action) -> (Obs, reward, done), where Obs holds the observation text, the goal, the inventory and the sorted valid actions.
- Reward: the environment's own score change, plus −0.01 per step; +1 bonus when all items are put away.
- Filter out meta-actions (look around, inventory) from the valid list after the first turn, to keep action lists short.

**prompt.py** — Prompt = short instruction + goal + current observation + inventory + last 3 (action, reply) pairs. Hard cap of about 400 tokens so all candidate actions fit in one batch.

**policy.py — the LLM as a policy**
- Load Qwen/Qwen2.5-0.5B-Instruct in fp32 weights with fp16 autocast (T4 has no bf16); LoRA r = 16 on all linear layers.
- score(prompt, actions) -> logits: one batched forward pass over prompt + each action; logit = mean log-probability of the action tokens (length-normalised so long actions are not penalised).
- π(a | s) = softmax(logits / τ), temperature τ = 1 for training, greedy for evaluation.
- value(prompt) -> V(s): a small linear head on the last hidden state of the prompt, used only by PPO.

**rollout.py** — collect(policy, env, n_episodes) returns per-step records: prompt, valid actions, chosen index, old log-prob, reward, done, and for PPO the value. For GRPO it plays G = 8 episodes from the same seed so returns can be compared within the group.

**algos/**

| Algorithm | Advantage for step t | Notes |
|---|---|---|
| REINFORCE | G_t (discounted return from t) | Baseline-free; expect high variance |
| REINFORCE + baseline | G_t − b, b = running mean return | C09 textbook form |
| GRPO | (R − mean(R_group)) / std(R_group), same for every step of the episode | Clipped ratio, ε = 0.2, 2 epochs per batch |
| PPO | GAE(γ = 0.99, λ = 0.95) from the value head | Clipped ratio, value loss weight 0.5, entropy bonus 0.01 |

All share one loss function: −A·min(ratio, clip(ratio)) summed over steps, plus optional entropy and value terms.

**curriculum.py** — Arms = levels L1–L5. After each batch the bandit receives learning progress on the chosen level: the change in success rate over its last two visits. Variants: fixed (L3 only), uniform, hand schedule (L1→L5), UCB1, Thompson sampling with Beta posteriors on "progress > 0".

**evaluate.py** — Greedy policy on the fixed dev and test seed sets per level. Reports success rate, mean steps on solved games, mean score, invalid or repeated actions per episode.

## Experiments and baselines

### Baselines

| Baseline | What it shows |
|---|---|
| Random valid action | Lower bound |
| Zero-shot Qwen2.5-0.5B (same scoring policy, no training) | What pretraining alone gives |
| DQN on bag-of-words of observation + action (course C08) | Classic RL; expected to fail on unseen test objects |
| Gold action sequence from the environment | Upper bound on steps |
| Published TWC agents (Murugesan et al., AAAI 2021) | Literature comparison on easy / medium / hard |

### Experiments

| ID | Question | Runs |
|---|---|---|
| E1 | Algorithm comparison on L3: REINFORCE, +baseline, GRPO, PPO | 4 algorithms × 2 seeds |
| E2 | Curriculum: fixed, uniform, hand schedule, UCB1, Thompson (best algorithm from E1) | 5 × 2 seeds |
| E3 | Generalization: dev/test folds with unseen objects, LLM agent vs DQN | evaluation only |
| E4 | Scale check: best setup on Qwen2.5-1.5B-Instruct | 1 seed |

Report figures: success rate over training steps per algorithm (E1); arm choices over time (E2); seen vs unseen success per agent (E3).

## Milestones and tasks

**M0 — Environment runs (week 1)**
- [ ] Install TextWorldExpress + Java on Kaggle; play 10 random episodes per level
- [ ] env.py wrapper with levels and folds; tests for reset/step
- [ ] Zero-shot Qwen evaluation on L1–L5 (dev fold)
- Done when: the zero-shot table exists and an L1 episode takes under 5 s.

**M1 — First learning (week 2)**
- [ ] policy.py scoring with LoRA; check that π sums to 1 and gradients reach LoRA weights
- [ ] rollout.py and REINFORCE + baseline; train on L1
- [ ] Checkpoint/resume for 12 h sessions
- Done when: L1 success rises clearly above zero-shot.

**M2 — Algorithm ladder, E1 (weeks 3–4)**
- [ ] GRPO with same-seed groups; PPO with value head and GAE
- [ ] Unit tests for advantage computations against hand-worked examples
- [ ] E1 runs and plots

**M3 — Curriculum, E2 (week 5)**
- [ ] curriculum.py with five strategies; E2 runs

**M4 — Baselines and generalization, E3–E4 (week 6)**
- [ ] DQN baseline; evaluation on dev and test folds; 1.5B run

**M5 — Report (weeks 7–8)**
- [ ] Paper-style report, slides, a recorded demo episode, clean repo with README

## Risks and fallbacks

| Risk | Fallback |
|---|---|
| TextWorldExpress or Java does not install on Kaggle | Try Colab; else the original TWC games from IBM/commonsense-rl via the TextWorld package |
| Too many valid actions per turn, slow scoring | Drop meta-actions; cap at the 20 most relevant actions (e.g. those mentioning visible objects) |
| 0.5B zero-shot is near 0% even on L1 | Short supervised warm-up on gold action sequences, or switch to 1.5B |
| PPO value head unstable | Lower value learning rate; normalise returns; report honestly |
| Session limit of about 12 h | Checkpoint every 100 updates; resume from the latest |

## References

- Murugesan et al., Text-based RL Agents with Commonsense Knowledge: New Challenges, Environments and Baselines, AAAI 2021 — arXiv 2010.03790
- Jansen & Côté, TextWorldExpress: Simulating Text Games at One Million Steps Per Second, 2022 — arXiv 2208.01174
- Carta et al., Grounding Large Language Models in Interactive Environments with Online RL (GLAM), ICML 2023 — arXiv 2302.02662
- Feng et al., Group-in-Group Policy Optimization for LLM Agent Training, NeurIPS 2025 — arXiv 2505.10978
- Shao et al., DeepSeekMath (GRPO), 2024 — arXiv 2402.03300
- Schulman et al., Proximal Policy Optimization Algorithms, 2017 — arXiv 1707.06347
- Sutton & Barto, Reinforcement Learning: An Introduction, 2nd ed., 2018

---

## Amendments from review (2026-12-08)

Facts checked against the `textworld-express` 1.1.0 wheel (Python source + jar strings); not run, because no Java was available at review time.

| # | Original | Amendment | Why |
|---|---|---|---|
| A1 | L5 = 3 locations, 6 items | Day 1: load every level. If 6 items is refused, L4 = (2, 3), L5 = (3, 4). | The jar's error string says "Number of items to put away must be 4 or fewer"; the README says 1–10. |
| A2 | Training seeds 0–99,999 | All seeds come from `getValidSeedsTrain/Dev/Test()`. 200 eval seeds per level per fold are frozen to `data/eval_seeds.json`. | Seeds are per fold in the API. Folds are `train`, `dev`, `test` (confirmed in the jar). |
| A3 | One forward per (prompt + action); cap at 20 actions | One forward per step: the prompt followed by every action, packed, with a block attention mask (each action sees the prompt and itself). The output layer runs only at action-token positions; `log_softmax` in fp32. No action cap unless M0 measurements require one. | 400 tokens × 50 actions with full-vocab logits does not fit a T4. |
| A4 | GRPO `(R − mean)/std` | `std + 1e-6`; groups whose returns are all equal are skipped. | Early on all 8 episodes fail identically → std 0 → NaN. |
| A5 | `done` covers time-outs | The wrapper enforces its own step limit and returns `truncated`; PPO bootstraps V(s) on truncated episodes. | The env sets `done` for both win and time-out, and allows 51 steps. |
| A6 | +1 bonus on success | Removed. Reward = score change − 0.01 per step. | `score` is already normalised to 1.0 and ends the episode at 1.0. |
| A7 | Murugesan et al. as a baseline row | Related-work context only. | Different game implementation and object lists. |
| A8 | Curriculum signal = change over last two visits | Absolute learning progress (ALP) over a sliding window per level; Thompson uses a fractional Beta update with ALP. | Two-visit deltas from 16 episodes are noise; ALP also sees forgetting. |
| A9 | Checkpoint/resume untested | A test: 2 updates + save + resume + 1 update equals 3 straight updates. Saves are atomic. | A broken resume silently changes the experiment. |
| A10 | Plain REINFORCE as its own module; YAML configs; "invalid actions" metric | REINFORCE = REINFORCE+baseline with `b = 0`; argparse flags; metric dropped (impossible by construction). E4 (1.5B) optional; DQN kept for the course. | Less code, same experiments. |
| A11 | Python 3.10 pin, `openjdk-8` | Kaggle's default Python; any Java ≥ 8 (`default-jre-headless`). | The package is pure Python (py4j + orjson). |
