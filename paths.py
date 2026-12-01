"""Locations of the input data and of the results."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")
RANDOM_INSTANCES = os.path.join(DATA, "random_instances.csv")


def results_dir(*parts):
    """results/<parts...>, created if necessary."""
    path = os.path.join(RESULTS, *parts)
    os.makedirs(path, exist_ok=True)
    return path


def vec(v, spec=None):
    """';'-separated string of a vector (full precision unless a format spec is given)."""
    if spec is None:
        return ";".join(repr(float(x)) for x in v)
    return ";".join(format(float(x), spec) for x in v)


def unvec(s):
    """Inverse of ``vec``."""
    import numpy as np
    return np.array([float(x) for x in str(s).split(";")])
