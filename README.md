# whisperbook-cast

An independent Rust processor (release 1.10.1) that proposes, from source evidence, who speaks each line of an English or French book; results are proposals for the host to review, never accepted identities.

**About.** This is a personal, experimental project, built with substantial help from AI coding agents (Claude Code and Codex); many commits carry `Co-Authored-By` trailers. The dated notes in [docs/](docs) were written during that work: "the owner" in them means the maintainer.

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

The times are for one book, *The Age of Innocence* (2,873 lines), through Cast on one phone, a Nothing Phone (3) (SM8735, Hexagon v73 NPU, Adreno 820 GPU, Android 17), measured 2026-11-20: CPU 498.4 s, NPU 79.6 s, GPU 126.9 s with 1.4 GB peak. Sources: [whisperbook-speaker-model `eval/results/phase3-ranker-htp-phone.json`](https://github.com/whisperbook-app/whisperbook-speaker-model/blob/main/eval/results/phase3-ranker-htp-phone.json) and [`phase3-ranker-gpu-phone.json`](https://github.com/whisperbook-app/whisperbook-speaker-model/blob/main/eval/results/phase3-ranker-gpu-phone.json).

Each path matched its own trained-model build on every line of the two parity books; this is agreement with the model, not an accuracy claim. Model weights are never committed; pins live in [models/](models).

The Qwen3 profile is experimental. Its final v3 checks matched 8 of 10 targets in a core EN/FR development corpus and 8 of 8 release checks, with no wrong named speakers ([docs/probes/README.md](docs/probes/README.md)). Those cases were authored for this project, informed the profile's development and are not held out: they are regression checks, not an accuracy estimate.

## Build, run, test

```sh
cargo build --locked
cargo run -- describe
cargo run -- execute --store /tmp/cast-objects < invocation.json   # v1 invocation on stdin, NDJSON events on stdout
cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test --locked
```

Native hosts link `staticlib` or `cdylib` through [include/whisperbook_cast.h](include/whisperbook_cast.h): `wb_cast_call` / `wb_cast_free`, `wb_cast_warm`, `wb_cast_probe` (the app's quick-estimate timing), `wb_cast_unload_model`. The model-free test suite downloads no weights.

The default build needs no Qualcomm software. The opt-in Cargo features `htp` (NPU) and `gpu` (Adreno GPU), for Android arm64 only, compile their C bridges against the headers of Qualcomm's proprietary QAIRT SDK (`QNN_SDK_ROOT`), and run with QAIRT's runtime libraries supplied by the host. No QAIRT header, library, DLC or context binary is in this repository, and Qualcomm's licence does not allow redistributing the SDK on its own; you need your own copy.

## Docs

- [docs/probes/README.md](docs/probes/README.md): reproducible neural probe results
- [models/](models): pinned profile manifests

## Licences

- The code is MIT: see [LICENSE](LICENSE).
- Models are not in this repository and keep their own licences. Qwen3-4B-Instruct-2507 (the Q4_K_M GGUF the neural profile pins) is Apache-2.0 according to its [manifest](models/neural-qwen3-4b-instruct-q4-v3.json). The English speaker ranker's weights are MIT, and its training labels are PDNC's (CC BY 4.0), according to its [manifest](models/en-speaker-ranker-v1.json).
- The ranker's full licence ledger, QAIRT's terms included: [whisperbook-speaker-model `LICENCES.md`](https://github.com/whisperbook-app/whisperbook-speaker-model/blob/main/LICENCES.md).

History and detailed notes: [docs/journal.md](docs/journal.md)
