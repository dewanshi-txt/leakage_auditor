"""The VMD step, with the same settings for the clean and leaky scripts."""
from vmdpy import VMD


def decompose(x):
    """Split a 1-D signal into 3 modes. Returns an array of shape (3, len(x))."""
    modes, _, _ = VMD(x, alpha=2000, tau=0.0, K=3, DC=0, init=1, tol=1e-7)
    return modes
