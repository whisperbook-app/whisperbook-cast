# Local cast model development probes — 2026-11-14

These are authored development fixtures, not a representative novel benchmark. No general character-detection or speaker-attribution accuracy estimate follows from them. Final profile: `neural-qwen3-4b-instruct-q4-v2`, Qwen3-4B-Instruct-2507 Q4_K_M, CPU through pinned llama-cpp-2 0.1.161. Only `cast.attribute` performs model-backed name validation and speaker inference; structural operations and descriptions remain rules.

| Development stage | Measured semantic result |
| --- | --- |
| Qwen3-1.7B, speaker first | 1 of 4 authored probe targets correct; French pronoun resolution and both ambiguous abstentions failed |
| Qwen3-4B-Instruct-2507, speaker first | 2 of 4 correct |
| Same 4B model, generic evidence-first output | 4 of 4 correct |
| Same 4B model, private name-candidate classifier before evidence-first attribution | 8 of 8 authored development targets correct, including four new capitalization/contextual proper-name probes |
| Final independent core development corpus | Neural 5 of 10 correct; rules 4 of 10; no runtime failures after wire/error-policy fixes |
| Additional independent contextual-name checks | Neural 2 of 2; rules 2 of 2 |

The independent core corpus exposed capitalized dialogue phrases proposed as names, ambiguous turn conventions and unsupported entity citations. It informed development, so the final core run is not held out. The two additional contextual-name checks guarded against over-pruning ordinary words used as actual names. The observed benefit is modest. Neural processing stays an explicit experiment; neither default promotion nor broad quality claims are supported.

`*-raw.jsonl` records literal bounded model responses. Companion JSONL files record mapped decisions, expected/actual labels, source text, exact byte evidence and wall time. Earlier raw files predate the final profile-ID rename; the final model/template/prompt pins live in `models/neural-qwen3-4b-instruct-q4-v2.json` and `whisperbook-cast neural-config`. The source classifier uses model inference, not an added list of words from these probes.

The final authored eight-case run measured about 13.12 seconds for the first call and 11.0–11.7 seconds for subsequent calls on this arm64 Mac. These timings include the name classifier, speaker model, streaming verification of the 2.50 GB model, and per-window fresh context. The warm model is reused within the process. Own-process `getrusage` reported a peak resident size of 5,382,209,536 bytes (about 5.38 GB); this includes native CPU packing and mapped weights. The timings are development smoke measurements with possible host contention, not controlled performance benchmarks or phone speed estimates. Android memory and latency must be measured independently.

Name validation retains only original candidate IDs. Its citations must reference actual supplied source spans, and at least one must contain a complete candidate label. A valid selection with unsupported name citations is omitted with a quality warning. Invented IDs, malformed output and decoding/runtime failures produce typed normative failures; none silently invoke the rules profile. Referential integrity does not establish semantic entailment. Uncertainty and confidence remain explicit (`unknown`, `null`), and host corrections are applied afterward against the original candidate artifact.
