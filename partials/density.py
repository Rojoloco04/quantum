from __future__ import annotations

import numpy as np


def partial_transpose_multi(rho: np.ndarray, dims: tuple[int, ...], sys: int) -> np.ndarray:
    n = len(dims)
    D = int(np.prod(dims))
    T = rho.reshape(*dims, *dims)
    T = T.swapaxes(sys, n + sys)
    return T.reshape(D, D)


def partial_trace_multi(rho: np.ndarray, dims: tuple[int, ...], keep: list[int] | tuple[int, ...]) -> np.ndarray:
    dims_work = list(dims)
    n = len(dims_work)
    T = rho.reshape(*dims_work, *dims_work)

    trace_out = [k for k in range(n) if k not in keep]
    for k in sorted(trace_out, reverse=True):
        T = np.trace(T, axis1=k, axis2=len(dims_work) + k)
        dims_work.pop(k)

    D_keep = int(np.prod(dims_work)) if dims_work else 1
    return T.reshape(D_keep, D_keep)


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)

    print("==== Bell State ====")
    rho_bell = np.array([
        [0.5, 0,   0,   0.5],
        [0,   0,   0,   0  ],
        [0,   0,   0,   0  ],
        [0.5, 0,   0,   0.5],
    ], dtype=complex)

    print("Transpose rho^T:\n", rho_bell.T)
    print(f"Trace tr(rho): {np.trace(rho_bell).real:.3f}")
    print("Partial Transpose on B (rho^{T_B}):\n", partial_transpose_multi(rho_bell, (2, 2), sys=1))
    print("Partial Trace keep A (Tr_B rho):\n", partial_trace_multi(rho_bell, (2, 2), keep=[0]))

    print("\n==== Product State |00><00| ====")
    rho_prod = np.array([
        [1, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ], dtype=complex)

    print("Transpose rho^T:\n", rho_prod.T)
    print(f"Trace tr(rho): {np.trace(rho_prod).real:.3f}")
    print("Partial Transpose on B (rho^{T_B}):\n", partial_transpose_multi(rho_prod, (2, 2), sys=1))
    print("Partial Trace keep A (Tr_B rho):\n", partial_trace_multi(rho_prod, (2, 2), keep=[0]))

    print("\n==== GHZ State (|000> + |111>) / sqrt(2) ====")
    psi_ghz = np.zeros(8, dtype=complex)
    psi_ghz[0] = 1 / np.sqrt(2)   # |000>
    psi_ghz[7] = 1 / np.sqrt(2)   # |111>
    rho_ghz = np.outer(psi_ghz, psi_ghz.conj())

    print("Transpose rho^T:\n", rho_ghz.T)
    print(f"Trace tr(rho): {np.trace(rho_ghz).real:.3f}")
    print("Partial Transpose on C (rho^{T_C}):\n", partial_transpose_multi(rho_ghz, (2, 2, 2), sys=2))
    print("Partial Trace keep AB (Tr_C rho):\n", partial_trace_multi(rho_ghz, (2, 2, 2), keep=[0, 1]))

