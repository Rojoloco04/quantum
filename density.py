from __future__ import annotations

import numpy as np


def transpose(rho: np.ndarray) -> np.ndarray:
    return rho.T


def trace(rho: np.ndarray) -> complex:
    return np.trace(rho)


def partial_transpose(rho: np.ndarray, dims: tuple[int, int], sys: int = 1) -> np.ndarray:
    dA, dB = dims
    D = dA * dB

    T = rho.reshape(dA, dB, dA, dB)  
    # reshapes from a matrix into a tensor
    # indices: (a, b, a2, b2)

    if sys == 0:
        T_pt = T.swapaxes(0, 2) # swap a <-> a2
    else:
        T_pt = T.swapaxes(1, 3) # swap b <-> b2

    # reshapes back into a matrix
    return T_pt.reshape(D, D)


def partial_trace(rho: np.ndarray, dims: tuple[int, int], keep: int = 0) -> np.ndarray:
    dA, dB = dims
    T = rho.reshape(dA, dB, dA, dB)  # indices: (a, b, a2, b2)

    if keep == 0:
        # rho_A[a, a2] = sum_b T[a, b, a2, b]
        return np.einsum("abcb->ac", T)
    else:
        # rho_B[b, b2] = sum_a T[a, b, a, b2]
        return np.einsum("abad->bd", T)

    # T has indices (a, b, c, d) = (a, b, a2, b2)
    # To trace out B (keep A): set d = b and sum over b:
    # "a b c b -> a c" (written compactly as "abcb->ac")
    # To trace out A (keep B): set c = a and sum over a:
    # "a b a d -> b d" (compactly "abad->bd")


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)

    print("==== Bell State |Φ+><Φ+| ====")
    rho_bell = np.array([
        [0.5, 0,   0,   0.5],
        [0,   0,   0,   0  ],
        [0,   0,   0,   0  ],
        [0.5, 0,   0,   0.5],
    ], dtype=complex)

    print("Transpose rho^T:\n", transpose(rho_bell))
    print("Trace tr(rho):", trace(rho_bell))
    print("Partial Transpose on B (rho^{T_B}):\n", partial_transpose(rho_bell, (2, 2), sys=1))
    print("Partial Trace keep A (Tr_B rho):\n", partial_trace(rho_bell, (2, 2), keep=0))

    print("\n==== Product State |00><00| ====")
    rho_prod = np.array([
        [1, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ], dtype=complex)

    print("Transpose rho^T:\n", transpose(rho_prod))
    print("Trace tr(rho):", trace(rho_prod))
    print("Partial Transpose on B (rho^{T_B}):\n", partial_transpose(rho_prod, (2, 2), sys=1))
    print("Partial Trace keep A (Tr_B rho):\n", partial_trace(rho_prod, (2, 2), keep=0))