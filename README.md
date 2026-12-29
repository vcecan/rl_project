# TextWorld Commonsense · Hard Difficulty

Four policy-gradient agents and a Double Dueling DQN learn to put away four objects in three rooms within 50 actions. They use frozen Qwen2.5-0.5B-Instruct features, episode memory and an auxiliary placement classifier. No planner is used.

## Benchmark

Each agent trained for 1,440 episodes per seed. Success rates cover the same 200 games × 3 training seeds. Mean steps include failures. We computed Qwen features in FP16 on an RTX 3060. CPU runs use FP32 and may yield different scores.

| Agent | By step 20 | By step 50 | Mean steps |
|---|---:|---:|---:|
| REINFORCE | 74.33% | 100.00% | 18.105 |
| REINFORCE + baseline | 54.83% | 96.83% | 21.880 |
| GRPO | 69.83% | 96.50% | 19.505 |
| PPO | 76.17% | 98.17% | 18.802 |
| Double Dueling DQN | 87.33% | 99.67% | 16.328 |

## Run the Qt demo

Use Python 3.12 and Java 17 on PATH. The first setup downloads Qwen and trains the policies locally. Checkpoints stay in `runs/`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -e .
.\.venv\Scripts\python -m scripts.cache_semantics train test
.\.venv\Scripts\python -m scripts.train_l5
& ".\Demo RL.cmd"
```

Choose a game and press **Start** to compare the four policy-gradient agents. Use the model selector to disable memory or the classifier.

Run `.\.venv\Scripts\python -m scripts.bench_l5` for the benchmark and ablations, and `.\.venv\Scripts\python -m scripts.dqn_l5` to train and evaluate DQN separately in the same environment.
