# Quantum

A small Python library for density-matrix operations on multi-qubit quantum states.

## Requirements

- Python 3.10+
- NumPy

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

```python
from density import partial_transpose_multi, partial_trace_multi
```

### `partial_transpose_multi(rho, dims, sys)`

Performs the partial transpose on subsystem `sys` (0-based) of a density matrix `rho`.

| Parameter | Type | Description |
|-----------|------|-------------|
| `rho` | `ndarray (D, D)` | Density matrix, where `D = prod(dims)` |
| `dims` | `tuple[int, ...]` | Dimensions of each subsystem, e.g. `(2, 2, 2)` for three qubits |
| `sys` | `int` | Index of the subsystem to transpose (0 = first, 1 = second, …) |

```python
# Partial transpose on qubit B of a 2-qubit state
rho_TB = partial_transpose_multi(rho, (2, 2), sys=1)
```

### `partial_trace_multi(rho, dims, keep)`

Traces out all subsystems not listed in `keep`, returning the reduced density matrix on the kept subsystems.

| Parameter | Type | Description |
|-----------|------|-------------|
| `rho` | `ndarray (D, D)` | Density matrix |
| `dims` | `tuple[int, ...]` | Dimensions of each subsystem |
| `keep` | `list[int]` | 0-based indices of subsystems to keep |

```python
# Trace out qubit C, keep AB
rho_AB = partial_trace_multi(rho, (2, 2, 2), keep=[0, 1])
```

## Demo

Running `density.py` directly prints partial transpose and partial trace results for three example states:

```bash
python density.py
```

- **Bell state** $|\Phi^+\rangle = \frac{1}{\sqrt{2}}(|00\rangle + |11\rangle)$
- **Product state** $|00\rangle\langle 00|$
- **GHZ state** $\frac{1}{\sqrt{2}}(|000\rangle + |111\rangle)$
