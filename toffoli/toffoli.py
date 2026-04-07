import numpy as np

# Toffoli Gate built from single-qubit and two-qubit gates

# 2x2 gates
I = np.array([[1, 0], [0, 1]], dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) * (1 / np.sqrt(2))
X = np.array([[0, 1], [1, 0]], dtype=complex)
S = np.array([[1, 0], [0, 1j]], dtype=complex)
Sdag = np.array([[1, 0], [0, -1j]], dtype=complex)

# Projectors for controlled gates
P0 = np.array([[1, 0], [0, 0]], dtype=complex)
P1 = np.array([[0, 0], [0, 1]], dtype=complex)

def kron3(A, B, C):
    """Kronecker (tensor) product of three 2x2 matrices -> 8x8 matrix."""
    return np.kron(np.kron(A, B), C)

# Stage 1 — Hadamard on C
stage1 = kron3(I, I, H)

# Stage 2 — Controlled-S on C, B is control
#   If B=0 do nothing; if B=1 apply S to C
stage2 = kron3(I, P0, I) + kron3(I, P1, S)

# Stage 3 — CNOT on B, A is control
#   If A=0 do nothing; if A=1 flip B
stage3 = kron3(P0, I, I) + kron3(P1, X, I)

# Stage 4 — Controlled-S-dagger on C, B is control
#   If B=0 do nothing; if B=1 apply S-dagger to C
stage4 = kron3(I, P0, I) + kron3(I, P1, Sdag)

# Stage 5 — CNOT on B, A is control  (same gate as stage 3)
stage5 = kron3(P0, I, I) + kron3(P1, X, I)

# Stage 6 — Controlled-S on C, A is control
#   If A=0 do nothing; if A=1 apply S to C  (B untouched)
stage6 = kron3(P0, I, I) + kron3(P1, I, S)

# Stage 7 — Hadamard on C
stage7 = kron3(I, I, H)

# Full circuit (@ is matrix multiply operator in NumPy)
circuit = stage7 @ stage6 @ stage5 @ stage4 @ stage3 @ stage2 @ stage1

print(f"{'Input'}     {'Output'}")

for i in range(8):
    # Prepare basis state |i>
    state_in = np.zeros(8, dtype=complex)
    state_in[i] = 1.0

    state_out = circuit @ state_in # Apply the circuit
    state_out = int(np.argmax(np.abs(state_out))) # Conversion for printing

    in_bits  = format(i, '03b')
    out_bits = format(state_out, '03b')
    print(f"|{in_bits}>     |{out_bits}>")