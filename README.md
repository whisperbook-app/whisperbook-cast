<img src="docs/assets/repository-icon.png" width="112" height="112" alt="" align="right">

# Whisperbook Cast

Cast proposes who is speaking in English and French fiction. It turns a prepared book or chapter slice into dialogue spans, candidate identities and evidence-backed speaker proposals. [Conductor](https://github.com/whisperbook-app/whisperbook-conductor) owns accepted identities and user corrections.

## From reading text to speaker proposals

![Cast workflow from prepared text through segmentation, mention detection, identity reconciliation and attribution to speaker proposals.](docs/assets/workflow.webp)

<details>
<summary>Workflow in text</summary>

1. **Read a book or slice.** Start with prepared text and source offsets.
2. **Segment the text.** Find sentence spans and dialogue markers.
3. **Find mentions.** Identify candidate names and pronouns.
4. **Reconcile identities.** Group candidate names and keep the accepted cast.
5. **Attribute the dialogue.** Apply the chosen rules or model profile.
6. **Return proposals.** Attach evidence and descriptions for review.

</details>

Segmentation preserves UTF-8 byte ranges for the host. Ambiguous dialogue can remain unresolved. Results are immutable artifacts addressed by SHA-256.

| Attribution path | Where it runs |
|---|---|
| English/French rules | Default rules-only profile |
| English speaker ranker | Rules first, then an Ettin ranker through ONNX Runtime. Optional Android arm64 paths use Hexagon NPU or Adreno GPU through QAIRT. |
| Experimental Qwen3 | Optional English/French profile through llama.cpp |

The [model manifests](models/) pin profiles and assets. [Neural probes](docs/probes/README.md) record authored regression cases. [Speaker Model](https://github.com/whisperbook-app/whisperbook-speaker-model) documents the ranker evaluation and its limits.

## Build, run and test

```sh
cargo build --locked
cargo run -- describe
cargo run -- execute --store /tmp/cast-objects < invocation.json
cargo test --locked
```

The default build and tests run with the rules and test fixtures. The `htp` and `gpu` Cargo features require the appropriate Qualcomm QAIRT SDK headers at build time and host-supplied runtime libraries. Native hosts can use the [C header](include/whisperbook_cast.h).

Cast is part of the experimental Whisperbook project, built with help from Claude Code and Codex. The code is [MIT licensed](LICENSE). See the [licence ledger](https://github.com/whisperbook-app/whisperbook-speaker-model/blob/main/LICENCES.md) for third-party terms and the [journal](docs/journal.md) for measurements and earlier decisions.
