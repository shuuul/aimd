# aimd MLX guidance

Follow the [repository guidance](../../AGENTS.md).

- Change the Rust FFI declarations and [C++ shim](shim/shim.cpp) together.
  Preserve dtype codes, ownership of returned handles, and bit-exact byte
  import and export. Keep raw handles behind the Rust `MlxArray` wrapper.
- Preserve the shared stream used by the Rust threading contract and read shim
  errors immediately after a failed call. Guard custom Metal paths with
  `metal_kernels_available()` and retain the MLX operation path for CUDA and CPU.
- [build.rs](build.rs) needs MLX headers and a shared library even for CPU tests.
  Set `MLX_PREFIX` to the CUDA-enabled MLX install on Linux. macOS falls back to
  `brew --prefix mlx` when the variable is unset. The shim targets the MLX
  0.32.4 attention API. MLX 0.32.5 adds a `window_size` parameter before
  the mask mode and fails to compile with the current shim.
- Run `AIMD_MLX_DEVICE=cpu cargo test -p aimd-mlx`. Extend the existing operation
  or parity test and use the [quantization exporter](../../scripts/export_quant_reference.py)
  if its binary references need to change.
