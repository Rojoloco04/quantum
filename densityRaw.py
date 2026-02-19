from __future__ import annotations
from typing import List, Tuple, Sequence

Matrix = List[List[complex]]


def _as_square_matrix(rho: Sequence[Sequence[complex]]) -> Matrix:
    rho = [list(map(complex, row)) for row in rho]
    n = len(rho)
    if n == 0 or any(len(row) != n for row in rho):
        raise ValueError(f"rho must be a non-empty square matrix, got {n}x{(len(rho[0]) if n else 0)}")
    return rho


def transpose(rho: Sequence[Sequence[complex]]) -> Matrix:
    """Plain matrix transpose (not conjugate transpose)."""
    A = _as_square_matrix(rho)
    n = len(A)
    return [[A[j][i] for j in range(n)] for i in range(n)]


def trace(rho: Sequence[Sequence[complex]]) -> complex:
    """Matrix trace."""
    A = _as_square_matrix(rho)
    return sum(A[i][i] for i in range(len(A)))


def _flat_index(a: int, b: int, dB: int) -> int:
    # maps (a,b) -> i in row/col ordering where basis is |a>⊗|b>
    return a * dB + b


def partial_transpose(rho: Sequence[Sequence[complex]], dims: Tuple[int, int], sys: int = 1) -> Matrix:
    """
    Partial transpose for a bipartite density matrix on HA ⊗ HB.

    rho is (dA*dB)x(dA*dB). If sys=0 -> transpose on A, sys=1 -> transpose on B.
    """
    A = _as_square_matrix(rho)
    dA, dB = dims
    N = dA * dB
    if len(A) != N:
        raise ValueError(f"rho shape {len(A)}x{len(A)} incompatible with dims {dims} (expects {N}x{N})")
    if sys not in (0, 1):
        raise ValueError("sys must be 0 (A) or 1 (B)")

    out = [[0j for _ in range(N)] for _ in range(N)]

    # Elements: rho[(a,b),(a',b')] = rho[i][j]
    # Partial transpose on B: swap b <-> b'  => out[(a,b),(a',b')] = rho[(a,b'),(a',b)]
    # Partial transpose on A: swap a <-> a'  => out[(a,b),(a',b')] = rho[(a',b),(a,b')]
    for a in range(dA):
        for b in range(dB):
            i = _flat_index(a, b, dB)
            for ap in range(dA):
                for bp in range(dB):
                    j = _flat_index(ap, bp, dB)
                    if sys == 1:
                        src_i = _flat_index(a, bp, dB)
                        src_j = _flat_index(ap, b, dB)
                    else:
                        src_i = _flat_index(ap, b, dB)
                        src_j = _flat_index(a, bp, dB)
                    out[i][j] = A[src_i][src_j]
    return out


def partial_trace(rho: Sequence[Sequence[complex]], dims: Tuple[int, int], keep: int = 0) -> Matrix:
    """
    Partial trace for bipartite rho on HA ⊗ HB.

    keep=0 returns rho_A = Tr_B(rho) of size dAxdA.
    keep=1 returns rho_B = Tr_A(rho) of size dBxdB.
    """
    A = _as_square_matrix(rho)
    dA, dB = dims
    N = dA * dB
    if len(A) != N:
        raise ValueError(f"rho shape {len(A)}x{len(A)} incompatible with dims {dims} (expects {N}x{N})")
    if keep not in (0, 1):
        raise ValueError("keep must be 0 (keep A) or 1 (keep B)")

    if keep == 0:
        # rho_A[a,ap] = sum_b rho[(a,b),(ap,b)]
        out = [[0j for _ in range(dA)] for _ in range(dA)]
        for a in range(dA):
            for ap in range(dA):
                s = 0j
                for b in range(dB):
                    i = _flat_index(a, b, dB)
                    j = _flat_index(ap, b, dB)
                    s += A[i][j]
                out[a][ap] = s
        return out
    else:
        # rho_B[b,bp] = sum_a rho[(a,b),(a,bp)]
        out = [[0j for _ in range(dB)] for _ in range(dB)]
        for b in range(dB):
            for bp in range(dB):
                s = 0j
                for a in range(dA):
                    i = _flat_index(a, b, dB)
                    j = _flat_index(a, bp, dB)
                    s += A[i][j]
                out[b][bp] = s
        return out


def density_ops(
    rho: Sequence[Sequence[complex]],
    dims: Tuple[int, int] | None = None,
    pt_sys: int = 1,
    keep: int = 0
) -> dict:
    """
    Convenience wrapper returning transpose, trace, and (if dims provided) partial transpose/trace.
    """
    A = _as_square_matrix(rho)
    out = {"transpose": transpose(A), "trace": trace(A)}
    if dims is not None:
        out["partial_transpose"] = partial_transpose(A, dims=dims, sys=pt_sys)
        out["partial_trace"] = partial_trace(A, dims=dims, keep=keep)
    return out


# --- quick example ---
if __name__ == "__main__":
    # Bell state density matrix |Φ+><Φ+| for 2 qubits (dims=(2,2))
    rho = [
        [0.5, 0,   0,   0.5],
        [0,   0,   0,   0  ],
        [0,   0,   0,   0  ],
        [0.5, 0,   0,   0.5],
    ]

    ops = density_ops(rho, dims=(2, 2), pt_sys=1, keep=1)
    print("trace:", ops["trace"])
    print("transpose:", ops["transpose"])
    print("partial transpose (on B):", ops["partial_transpose"])
    print("partial trace (keep B):", ops["partial_trace"])