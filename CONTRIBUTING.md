# Contributing

Thanks for looking. A few things make review fast.

## Before you open a PR

```bash
cargo fmt --all
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

CI runs all three on Linux, macOS and Windows.

## Audio code rules

1. **No allocation in `process`.** Preallocate in `prepare`.
2. **No locks in `process`.** No `Mutex`, no `RwLock`, no channels.
3. **No panics in `process`.** Index with `.get()`, guard divisions, sanitise NaN.
4. **No `unsafe`.** Every crate has `#![forbid(unsafe_code)]`.
5. **Clamp the output.** A plugin that can produce ±∞ is a plugin that will.

## Tests a device must have

- output is finite across 48 000 samples
- output stays inside ±4.0 at maximum drive
- every parameter, at both its minimum and maximum, produces finite output
- silence when idle
- one behavioural assertion specific to the algorithm

## Commit style

Imperative subject line, no trailing period, 72 columns.

```
add zero-lookahead limiter ceiling test
fix delay feedback clamp on ping-pong path
```
