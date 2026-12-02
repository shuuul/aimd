# aimd reference and corpus scripts

Follow the [repository guidance](../AGENTS.md).

- Run standalone reference exporters with `uv run scripts/<script>.py` from
  the repository root. Keep their dependencies in the script's PEP 723 metadata.
- Regenerate golden files with the owning exporter. Quantization outputs belong
  to `aimd-mlx`. Model-stage outputs belong to `aimd-engine`. Use the matching
  reference implementation and keep the paths and manifests consumed by Rust
  parity tests in sync. See the [test rules](../docs/development.md#test-rules).
- Edit the labeled corpus inputs in [corpus/](corpus/). The default `target/corpus`
  directory holds generated inputs and baselines. The builder uses macOS `say`,
  Pandoc, Chrome, and `mutool`. Use the baseline for the model being evaluated.
