# aimd library guidance

Follow the [repository guidance](../../AGENTS.md).

- Put dispatch and side-effect ordering in [runtime.rs](src/runtime.rs). Keep
  document and URL adapters independent and inject tool access through `System`.
  The URL adapter receives an `AudioTranscriber` from the orchestrator.
- Keep MLX-specific imports in the native implementation. When touching native
  or remote selection, check `cargo check -p aimd --no-default-features` so the
  document, URL, and remote paths still build without MLX.
- Test routed behavior through `process_input_with` and a fake `Runtime`.
  Adapter tests can fake `System` to check command arguments and fallback order
  without invoking real tools. Run `AIMD_MLX_DEVICE=cpu cargo test -p aimd`.
