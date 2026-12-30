# TextWorld Commonsense · Hard Difficulty

Four RL agents learn to put four objects away in three rooms within 50 actions. They share a frozen Qwen2.5-0.5B-Instruct model, episode memory and a placement classifier. Each agent chooses from the game's valid commands without a planner.

## Run the Qt demo

Use Python 3.12 and Java 17 with `java` on your PATH. From the repository root in PowerShell, run the first two commands once.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
& ".\Demo RL.cmd"
```

For subsequent runs, double-click **Demo RL.cmd**. On macOS or Linux, install the package in a virtual environment and run `python -m scripts.demo_l5`.

Select an **RL setup** and a **Reference**, choose a game and press **Start**. All five agents play the same layout. Select a policy and item to inspect placement preferences. **Benchmark** shows the recorded results for the original layout, even when you change **Rooms** or **Objects**.

The demo includes trained policies and cached Qwen scores. No retraining is required. For an uncached zero-shot observation, the demo loads Qwen locally or downloads it from Hugging Face. Scores recomputed on different hardware can vary slightly.

## Table 1. Ablation study

Success within 50 actions on 200 test games, averaged over three seeds. Each column adds the named component.

| Policy | Base | + Memory | + Priors | + Qwen | + Classifier |
|---|---:|---:|---:|---:|---:|
| Fixed policy | 0.00% | 0.00% | 13.67% | 52.00% | 92.67% |
| REINFORCE | **0.33%** | 39.83% | 72.83% | 86.83% | **100.00%** |
| GRPO | 0.00% | 14.67% | 32.00% | 83.67% | 96.50% |
| PPO | 0.00% | **69.00%** | **75.67%** | **91.67%** | 98.17% |
| DQN | 0.17% | 65.00% | 39.00% | 91.33% | 99.67% |

Memory tracks visits and placement attempts. Priors favor useful actions and discourage repeats. Qwen scores item–destination pairs. The classifier learns from successful placements. The first two RL settings used separately tuned features and hyperparameters. The last three keep training settings fixed within each RL row.

## Table 2. Final performance and learning efficiency

| Policy | Avg. return ↑ | Return SD ↓ | Avg. steps ↓ | Interactions to threshold ↓ | Episodes to threshold ↓ |
|---|---:|---:|---:|---:|---:|
| Fixed policy | 0.693 | 0.014 | 28.74 | — | — |
| REINFORCE | 0.819 | **0.002** | 18.11 | 5,834 | 179 |
| GRPO | 0.797 | 0.030 | 19.51 | 6,863 | 205 |
| PPO | 0.809 | 0.029 | 18.80 | **5,529** | **176** |
| DQN | **0.836** | 0.009 | **16.33** | 10,217 | 283 |

Test return is the final normalized score minus 0.01 per action. Steps include failed episodes. SD is the sample standard deviation of mean returns across three seeds.

The last two columns measure sample efficiency and learning speed during training. We report the first point where success over the previous 160 episodes reached 80% and stayed at or above it for 20 consecutive readings, taken every eight episodes. Counts are averaged across seeds. The fixed policy has no RL updates.

## Table 3. Action selection

| Policy | Training |
|---|---|
| REINFORCE | Policy sampling |
| GRPO | Policy sampling |
| PPO | Policy sampling |
| DQN | Epsilon exploration and softmax sampling |
| Qwen zero-shot | No training |
| Fixed policy | No RL updates. Only the optional classifier learns. |

**Evaluation is greedy for all six policies.** Each selects the highest-scoring valid action. The four RL agents and the fixed policy use the same test games for seeds 0, 1 and 2. Zero-shot Qwen ranks commands by mean token log probability, using up to three recent exchanges in a 400-token prompt. It solved 0 of 200 games.

## Training curves

![Moving average of episodic training returns for REINFORCE, GRPO, PPO and DQN](figures/training_return.png)

Each curve averages three seeds over a rolling window of 160 episodes. Training adds 0.5 for task completion. Evaluation drops this bonus and disables exploration. DQN took 33.70 steps on average with exploration enabled on the test games, 16.50 with greedy selection and 16.33 with greedy selection and repeat penalties.

## Final hyperparameters

Each seed uses 180 blocks of two games with four episodes per game, for 1,440 episodes. The three policy-gradient methods use Adam with learning rate 0.003, entropy coefficient 0.01 and gradient norm limit 0.5. Learning rates are 0.01 for the action priors and classifier scale, and 0.06 for lexical embeddings.

- **REINFORCE** uses discounted returns with γ = 0.99 and one full-batch update per block.
- **GRPO** normalizes undiscounted returns in groups of four. It uses four epochs, minibatches of 128 and clipping at 0.2.
- **PPO** uses γ = 0.99, GAE λ = 0.95, value weight 0.5, four epochs, minibatches of 128 and clipping at 0.2.
- **Double Dueling DQN** uses Adam at 0.0001, γ = 0.99, three-step targets, a replay capacity of 10,000 and batches of 48. It updates every eight actions and syncs the target every 500. ε falls from 0.10 to 0.025 over 120 blocks. Softmax temperature is 0.026. The gradient norm limit is 1.0.
- **Placement classifier** uses Qwen layers 8, 16 and 22, AdamW at 0.015, batches of 96, three updates per block and label smoothing of 0.04.

### Optional retraining

```powershell
.\.venv\Scripts\python.exe -m scripts.cache_semantics train
.\.venv\Scripts\python.exe -m scripts.train_l5 --modes full --seeds 0 1 2
```

Training requires the Qwen model. Local checkpoints under `runs/policies/` take precedence over the bundled weights. Existing checkpoints are skipped. The three setups without Qwen use bundled policies from the original tuning runs.
