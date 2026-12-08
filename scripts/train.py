"""Train the LLM policy with RL; resumes from <out>/ckpt.pt if present."""
from twc_rl.train import parse_args, train

train(parse_args())
