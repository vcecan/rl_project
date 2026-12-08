# M0 env check

Output of `python scripts/check_env.py` (textworld-express 1.1.0):

```
L1 (1, 1): seeds {'train': 1000, 'dev': 1000, 'test': 1000}, actions mean 4.7 max 11, 0.01s/episode
L2 (1, 2): seeds {'train': 1000, 'dev': 1000, 'test': 1000}, actions mean 6.6 max 20, 0.01s/episode
L3 (1, 3): seeds {'train': 1000, 'dev': 1000, 'test': 1000}, actions mean 7.7 max 20, 0.01s/episode
L4 (2, 3): seeds {'train': 1000, 'dev': 1000, 'test': 1000}, actions mean 7.0 max 27, 0.01s/episode
L5 (3, 4): seeds {'train': 1000, 'dev': 1000, 'test': 1000}, actions mean 7.1 max 23, 0.01s/episode
```

Items to put away > 4 are refused by the env, so amendment A1 applies (L4=(2,3), L5=(3,4)).
Max valid actions seen under random play: 27 (L4) / 23 (L5); no cap needed.
