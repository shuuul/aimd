# aimd engine guidance

Follow the [repository guidance](../../AGENTS.md).

- Keep checkpoint tensors, preprocessing, model graphs, and generation in this
  crate. Request routing, checkpoint selection, and downloads belong to the
  [aimd library](../aimd/AGENTS.md).
- Gate MLX graph code with the `mlx` feature. Keep audio and tokenizer helpers
  available without that feature. Model families live under [src/models/](src/models/).
- Extend the existing model-stage parity test when behavior changes. Reuse the
  lazy checkpoint fixture and regenerate committed references with the owning
  [exporter](../../scripts/AGENTS.md).
- Run `AIMD_MLX_DEVICE=cpu cargo test -p aimd-engine` for the hermetic tier. For
  output-affecting changes, use the model-specific baseline and `corpus_gate`
  described in the [development guide](../../docs/development.md#commands).
