"""Print the checkpoint path that `python -m src.train <args>` WILL write. No training, nothing is loaded.

Why: the run scripts need it for "skip if already finished", and select_final.py needs it to find the
phase-1 checkpoints. Re-using train.py's own parse_args + make_tag (instead of re-implementing the naming
rule in PowerShell) guarantees the names can never drift apart.

Usage:  py -m src.ckpt_name --model cnn --residual --window-scale --seed 42
"""
import sys

from src.train import make_tag, parse_args
from src.utils import CHECKPOINTS, load_config


def checkpoint_for(argv):
    """Checkpoint path that src.train would write for these command-line arguments."""
    a = parse_args(argv)
    seed = a.seed if a.seed is not None else load_config()["seed"]
    return CHECKPOINTS / (make_tag(a.model, a.residual, a.window_scale, a.future, a.future_noise,
                                   a.drop, a.demean, seed) + ".pt")


if __name__ == "__main__":
    print(checkpoint_for(sys.argv[1:]))
