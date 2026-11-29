# whisperbook-cast

An independent Rust processor (release 1.9.0) that proposes, from source evidence, who speaks each line of an English or French book; results are proposals for the host to review, never accepted identities.

```mermaid
flowchart LR
  IN["reading_book (whole book) or chapter_slice"] --> SEG[cast.segment]
  SEG --> MEN[cast.mentions]
  MEN --> REC[cast.reconcile]
  ACC["accepted_cast (optional)"] -. "kept as base_cast" .-> REC
  REC --> ATT[cast.attribute]
  ATT --> DES[cast.describe]
  DES --> OUT["Proposal artifacts (SHA-256 addressed, in --store)"]
```

```mermaid
flowchart TD
  ATT[cast.attribute] --> P{execution profile}
  P --> R["default / rules-en-fr-v1: speech-verb rules"]
  P --> Q["neural-qwen3-4b-instruct-q4-v3: Qwen3 via llama.cpp (experimental)"]
  P --> K["en-speaker-ranker-v1: rules, then Ettin ranker via ONNX Runtime (CPU)"]
  K -.-> H["en-speaker-ranker-v1-htp: encoder on Hexagon NPU (feature htp)"]
  K -.-> G["en-speaker-ranker-v1-gpu: encoder on Adreno GPU (feature gpu)"]
```

| Operation | Baseline |
| --- | --- |
| `cast.segment` | Chapter-scoped sentence spans with UTF-8 byte offsets; quotes, guillemets, dialogue dashes |
| `cast.mentions` | Capitalized name candidates and EN/FR pronouns with exact ranges |
| `cast.reconcile` | Exact normalized name grouping; per chapter (v1) or across chapter slices (v2); with `cast.candidate_gender.v1`, a gender per candidate and the storyteller's |
| `cast.attribute` | Rules, Qwen3, or speaker-ranker profile (above) |
| `cast.describe` | Mention-backed labels; gender and age left unknown |

| Ranker path | Threshold | Whole book on one phone | Peak memory |
| --- | --- | --- | --- |
| CPU (`en-speaker-ranker-v1`) | 0.977 | 498 s | not recorded |
| NPU (`-htp`, QAIRT 2.44 backend) | 0.974 | 80 s | under half the CPU path's |
| GPU (`-gpu`, QAIRT 2.52) | 0.977 | 127 s | 1.4 GB |

Each path matched its own trained-model build on every line of the two parity books; this is agreement with the model, not an accuracy claim. Model weights are never committed; pins live in [models/](models).

## Build, run, test

```sh
cargo build --locked
cargo run -- describe
cargo run -- execute --store /tmp/cast-objects < invocation.json   # v1 invocation on stdin, NDJSON events on stdout
cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test --locked
```

Native hosts link `staticlib` or `cdylib` through [include/whisperbook_cast.h](include/whisperbook_cast.h): `wb_cast_call` / `wb_cast_free`, `wb_cast_warm`, `wb_cast_probe` (the app's quick-estimate timing), `wb_cast_unload_model`. The model-free test suite downloads no weights.

## Docs

- [docs/probes/README.md](docs/probes/README.md): reproducible neural probe results
- [models/](models): pinned profile manifests

License: MIT. See [LICENSE](LICENSE).

History and detailed notes: [docs/journal.md](docs/journal.md)
