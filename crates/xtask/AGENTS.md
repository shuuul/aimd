# aimd maintenance tooling guidance

Follow the [repository guidance](../../AGENTS.md).

- Keep the validators dependency-free. `check-modules` enforces imports in the
  library and interface crates. Keep its rules aligned with the documented
  [dependency boundaries](../../docs/architecture.md#dependency-rules).
- Keep `check-specs` aligned with the [spec lifecycle and index](../../specs/README.md).
  Extend the corresponding validator's regression tests when changing its rules.
- From the repository root, run `cargo test -p xtask`,
  `cargo xtask check-modules`, and `cargo xtask check-specs`.
