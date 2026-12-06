# aimd CLI guidance

Follow the [repository guidance](../../AGENTS.md).

- Keep flag parsing and help in [args.rs](src/args.rs) (including `--version`, `--status`, `--download-model`). Keep request construction, default output paths, and exit codes in [app.rs](src/app.rs). Use the public `aimd` API for dispatch and shared output formatting.
- Preserve stdout results and status messages, stderr diagnostics, and the
  precedence of existing environment variables over `.env`. Load `.env` at
  startup before creating threads.
- Exercise parser, exit code, and output changes in [tests.rs](src/tests.rs)
  through the injected runtime and writers. Run `AIMD_MLX_DEVICE=cpu cargo test -p aimd-cli`.
