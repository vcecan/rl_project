# TextWorld Commonsense · Hard Difficulty

Four policy-gradient agents and a Double Dueling DQN learn to put away four objects in three rooms within 50 actions. They use frozen Qwen2.5-0.5B-Instruct features, episode memory and an auxiliary placement classifier. No planner is used.

## Benchmark

Each agent trained for 1,440 episodes per seed. Success rates cover the same 200 games × 3 training seeds. Mean steps include failures. We computed Qwen features in FP16 on an RTX 3060. CPU runs use FP32 and may yield different scores.

| Agent | By step 20 | By step 50 | Mean steps | No classifier (50) | No memory (50) |
|---|---:|---:|---:|---:|---:|
| REINFORCE | 74.33% | 100.00% | 18.105 | 86.83% | 0.00% |
| REINFORCE + baseline | 54.83% | 96.83% | 21.880 | 86.50% | 0.00% |
| GRPO | 69.83% | 96.50% | 19.505 | 83.67% | 0.00% |
| PPO | 76.17% | 98.17% | 18.802 | 91.67% | 0.17% |
| Double Dueling DQN | 87.33% | 99.67% | 16.328 | 91.33% | 0.83% |

The shared baseline with a fixed policy and a trained classifier solved 27.00% by step 20 and 92.67% by step 50.

## Run the Qt demo

Use Python 3.12 and Java 17 on PATH. The first setup downloads Qwen and trains the policies locally. Checkpoints stay in `runs/`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -e .
.\.venv\Scripts\python -m scripts.cache_semantics train test
.\.venv\Scripts\python -m scripts.train_l5
& ".\Demo RL.cmd"
```

Choose a game, **Rooms** (1–3) and **Objects** (1–4), then press **Start**. All five agents use the same layout. Changing either count restarts the game and can change the objects. The benchmark uses 3 rooms and 4 objects. Other layouts reuse the trained weights.

The model selector switches to policies trained without memory or without the classifier. DQN plays greedily. Its heatmap uses softmax over Q-values at the training temperature.

If you cached Qwen features before the layout controls were added, run `.\.venv\Scripts\python -m scripts.cache_semantics test` once to cover the extra objects.

Run `.\.venv\Scripts\python -m scripts.bench_l5` for all five agents, both ablations and the shared baseline. Add `--modes full` to run just the main comparison.
