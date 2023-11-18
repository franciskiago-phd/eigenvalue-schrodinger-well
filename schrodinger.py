import numpy as np
from scipy.linalg import eigh


def solve_numerov_eigen(V_func, x_min: float = -6.0, x_max: float = 6.0, n_pts: int = 301, n_states: int = 5):
    """Solves -1/2 psi'' + V(x) psi = E psi using 4th-order Matrix Numerov."""
    x = np.linspace(x_min, x_max, n_pts)
    dx = x[1] - x[0]
    xi = x[1:-1]
    m = xi.size

    # Numerov matrices: A psi'' = B f -> (-1/2) B^{-1} A psi + V psi = E psi
    diag_A = np.full(m, -2.0)
    off_A = np.ones(m - 1)
    A = (np.diag(diag_A) + np.diag(off_A, 1) + np.diag(off_A, -1)) / (dx * dx)

    diag_B = np.full(m, 10.0 / 12.0)
    off_B = np.full(m - 1, 1.0 / 12.0)
    B = np.diag(diag_B) + np.diag(off_B, 1) + np.diag(off_B, -1)

    V = np.diag(V_func(xi))
    T = -0.5 * np.linalg.solve(B, A)
    H = 0.5 * (T + T.T) + V
    evals, evecs = eigh(H)
    return xi, evals[:n_states], evecs[:, :n_states]
