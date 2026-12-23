# Working on WorldSpace VR

## Before changing code

- Read the affected modules. Parent `AGENTS.md` rules apply.
- Inspect `git status`. Preserve unrelated files and work from other sessions.
- Questions are read-only unless USER explicitly asks for implementation.
- Reproduce a bug before fixing it. Keep a check that fails for the original reason.
- Do not commit, push, change shared services, or unload models without approval.

## Rust design

- Prefer concrete types, enums, and exhaustive matches to flags and stringly typed state.
- Use checked conversions at input boundaries. An integer cast is not validation.
- Validate token IDs against the vocabulary and signed kernel index range before GPU submission. Keep a defensive assertion at the engine boundary.
- Use named structs when tuples stop explaining their fields. Add abstractions only when they remove real duplication or enforce an invariant.
- Prefer borrowed slices for inputs. Clone to establish ownership, not to silence the borrow checker. Keep allocations out of decode loops unless justified.
- Use the standard library and existing dependencies first. Do not add async runtimes, error frameworks, or derive packages without a concrete need.
- Follow Rust naming and conversion conventions. Limit visibility to actual callers.
- Remove dead application code rather than retaining speculative public APIs.

## Basis for these rules

Adapted from the Rust review/best-practices skills and their references, with application and HIP constraints taking precedence over reusable-library advice:

- [Rust API Guidelines](https://rust-lang.github.io/api-guidelines/)
- [Rust Style Guide](https://doc.rust-lang.org/style-guide/)
- [Effective Rust](https://www.lurklurk.org/effective-rust/)
- [Microsoft Pragmatic Rust Guidelines](https://microsoft.github.io/rust-guidelines/)
- [Rust Design Patterns](https://rust-unofficial.github.io/patterns/)

Do not apply those references mechanically. Keep the simplest design that preserves this application's safety, model parity, and serving behavior.
