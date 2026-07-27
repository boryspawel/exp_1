# Repository guardrails

- Choose the interface that minimizes context usage, token usage, and round trips. Use IntelliJ MCP only when its IDE awareness provides a concrete benefit.
- Use IntelliJ MCP for symbol navigation, reference search, semantic refactoring, IDE inspections and problem views, editor state, and other operations that require IntelliJ project-model knowledge.
- Use IntelliJ MCP for targeted file discovery, reading, or editing only when its structured result is smaller or safer than the native alternative.
- Use native tools for ordinary CLI work: `rg` and `rg --files` for text and file search; Git for status and diffs; Docker Compose for container operations; Python for compilation and tests; and focused shell utilities for checksums or filesystem metadata.
- Run standard CLI commands directly in the native shell. Do not route Git, Docker, Python, or simple text commands through `idea.execute_terminal_command` unless IDE terminal state is specifically required.
- Avoid duplicate inspection through both MCP and native tools unless the second path verifies a material risk.
- Use Docker Compose as the default execution and validation path; commands are documented in README.
- Do not install Python dependencies globally on the host.
- Do not add runtime dependencies without an explicit task.
- Do not enable runtime network access without an explicit task.
- Preserve the canonical PRE-00 contract and the experiments-lab project boundary.
- Do not implement future PRE tasks opportunistically.
