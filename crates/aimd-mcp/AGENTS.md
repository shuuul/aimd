# aimd MCP guidance

Follow the [repository guidance](../../AGENTS.md).

- Keep stdout reserved for rmcp stdio traffic and send diagnostics to stderr.
  Keep blocking conversion on the `spawn_blocking` worker in [lib.rs](src/lib.rs).
- When adjusting tool arguments, check the published schema, `ProcessArgs`
  validation, and mapping to the public `aimd` request together. Preserve the
  structured result and tool-error body expected by MCP clients.
- Exercise schema, validation, and response changes in [tests.rs](src/tests.rs)
  with an injected runtime. Run `AIMD_MLX_DEVICE=cpu cargo test -p aimd-mcp`.
