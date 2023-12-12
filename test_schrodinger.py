import numpy as np
from schrodinger import solve_numerov_eigen


def test_harmonic_oscillator_exact_spectrum():
    V = lambda x: 0.5 * (x ** 2)
    _, evals, _ = solve_numerov_eigen(V, x_min=-7.0, x_max=7.0, n_pts=341, n_states=4)
    expected = np.array([0.5, 1.5, 2.5, 3.5])
    assert np.max(np.abs(evals - expected)) < 1e-6


def test_double_well_tunneling_splitting():
    # Symmetric quartic double well V(x) = 0.1 * (x^2 - 4)^2
    V = lambda x: 0.1 * ((x ** 2 - 4.0) ** 2)
    _, evals, _ = solve_numerov_eigen(V, x_min=-6.0, x_max=6.0, n_pts=241, n_states=4)
    delta_01 = evals[1] - evals[0]
    delta_12 = evals[2] - evals[1]
    assert 0.0 < delta_01 < 0.1 * delta_12
