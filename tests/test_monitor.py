import numpy as np

from src.canteen.monitor import psi


def test_psi_zero_for_same_data():
    x = np.random.default_rng(0).normal(size=500)
    assert psi(x, x) < 0.01


def test_psi_large_for_shifted_data():
    rng = np.random.default_rng(0)
    assert psi(rng.normal(size=500), rng.normal(loc=3, size=500)) > 0.25