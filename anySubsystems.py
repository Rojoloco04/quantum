import numpy as np

# using this to find entanglement for any dimensional system

def partial_transpose_multi(rho, dims, sys):
    """
    Partial transpose on subsystem `sys` (0-based) for an n-partite state.
    rho: (D,D) with D = prod(dims)
    dims: e.g. (2,2,2) for A,B,C
    sys: which subsystem to transpose (0=A,1=B,2=C,...)
    """
    n = len(dims)
    D = int(np.prod(dims))
    T = rho.reshape(*dims, *dims)      # (a,b,c,..., a',b',c',...)
    T = T.swapaxes(sys, n + sys)      # swap ket index with its bra index
    return T.reshape(D, D)


def partial_trace_multi(rho, dims, keep):
    """
    Partial trace keeping subsystems in `keep` (list of 0-based indices).
    Everything else is traced out.
    Returns reduced density matrix on kept subsystems.
    """
    dims = list(dims)
    n = len(dims)
    T = rho.reshape(*dims, *dims)

    trace_out = [k for k in range(n) if k not in keep]

    # Trace higher axes first so axis numbers don't shift underneath us.
    for k in sorted(trace_out, reverse=True):
        T = np.trace(T, axis1=k, axis2=len(dims) + k)
        dims.pop(k)

    D_keep = int(np.prod(dims)) if dims else 1
    return T.reshape(D_keep, D_keep)


# ------------------ Unit tests ------------------

def ket_abc(a, b, c):
    """|abc> in computational basis with ordering index = a*4 + b*2 + c"""
    v = np.zeros((8,), dtype=complex)
    v[a * 4 + b * 2 + c] = 1.0
    return v


def dm_from_ket(psi):
    """Density matrix |psi><psi|"""
    psi = np.asarray(psi, dtype=complex).reshape(-1)
    return np.outer(psi, psi.conj())


def test_product_state():
    dims = (2, 2, 2)  # A,B,C
    psi000 = ket_abc(0, 0, 0)
    rho = dm_from_ket(psi000)

    # Trace out C -> keep AB: should be |00><00| on 4-dim space
    rho_AB = partial_trace_multi(rho, dims, keep=[0, 1])
    expected_AB = np.zeros((4, 4), dtype=complex)
    expected_AB[0, 0] = 1.0
    assert np.allclose(rho_AB, expected_AB)

    # Partial transpose on C should do nothing (rho is diagonal in this basis)
    rho_Tc = partial_transpose_multi(rho, dims, sys=2)
    assert np.allclose(rho_Tc, rho)

    # Sanity: trace preserved
    assert np.allclose(np.trace(rho), 1.0)
    assert np.allclose(np.trace(rho_AB), 1.0)


def test_ghz_state():
    dims = (2, 2, 2)  # A,B,C
    psi000 = ket_abc(0, 0, 0)
    psi111 = ket_abc(1, 1, 1)
    psi = (psi000 + psi111) / np.sqrt(2)
    rho = dm_from_ket(psi)

    # Trace out C -> keep AB:
    # rho_AB = 1/2 (|00><00| + |11><11|)
    rho_AB = partial_trace_multi(rho, dims, keep=[0, 1])
    expected_AB = np.zeros((4, 4), dtype=complex)
    expected_AB[0, 0] = 0.5  # |00>
    expected_AB[3, 3] = 0.5  # |11>
    assert np.allclose(rho_AB, expected_AB)

    # Partial transpose on C moves the GHZ off-diagonal terms:
    # original has rho[|000>,|111>] = 1/2 at (0,7)
    # after T_C it becomes rho_Tc[|001>,|110>] = 1/2 at (1,6)
    rho_Tc = partial_transpose_multi(rho, dims, sys=2)

    assert np.allclose(rho[0, 7], 0.5)
    assert np.allclose(rho_Tc[1, 6], 0.5)

    # and (0,7) should no longer hold that value after partial transpose
    assert np.allclose(rho_Tc[0, 7], 0.0)

    # Hermiticity preserved
    assert np.allclose(rho_Tc, rho_Tc.conj().T)

    # Sanity: trace preserved
    assert np.allclose(np.trace(rho), 1.0)
    assert np.allclose(np.trace(rho_AB), 1.0)
    assert np.allclose(np.trace(rho_Tc), 1.0)


if __name__ == "__main__":
    test_product_state()
    test_ghz_state()
    print("All tests passed.")