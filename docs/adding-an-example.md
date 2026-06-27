# Adding An Example

Create `examples/eXX_name/` with:

```text
README.md
case.toml
cpp/
numba/
tests/
```

The C++ executable should accept the shared benchmark flags and emit the common
JSON result schema. Numba-CUDA variants should expose `setup`, `launch`, and
`download` methods so `run.py` can measure transfer, kernel, and end-to-end
costs consistently.
