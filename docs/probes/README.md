# Offline Cast development evidence — 2026-11-14

Current profile: `neural-qwen3-4b-instruct-q4-v3`, adapter `1.0.0`, runtime source commit `8620285`. The model is the pinned local Qwen3-4B-Instruct-2507 Q4_K_M through llama-cpp-2 0.1.161. Only `cast.attribute` performs model-backed name validation and speaker inference. All confidence values remain `null`.

| Final v3 authored checks | Matched targets | Runtime failures | Wrong named speakers |
| --- | --- | --- | --- |
| Core EN/FR development corpus | 8 of 10 | 0 | 0 |
| Explicit speaker, place and shared-name release checks | 8 of 8 | 0 | 0 |

The two unmatched core targets are the English action-turn case: the private model classifier omitted the genuine names Elsa and Tom and selected the capitalized quoted word “Wait”. The conservative source policy rejected that unsupported name, leaving both utterances unknown. The processor did not substitute a rule attribution. This is a known coverage limitation, including for an explicit reporting clause.

The core fixtures came from an earlier independent integration evaluation, then informed v3 development. The release checks also informed the source policy. Neither corpus is held out or representative of novels. These counts are regression outcomes, not a general accuracy estimate, calibrated confidence, or grounds to promote neural Cast to the default. Use explicit host review and corrections; the profile remains experimental and opt-in.

The final release checks establish the intended bounded behavior for these cases: explicit EN/FR Alice/Bob subjects can receive proposals; bare silent-place names stay unknown; explicitly different people sharing the name Catherine stay unknown. A common place-like name explicitly used for a person is allowed by the source policy. Names are not checked against a city/name dictionary.

The source guard recognizes a finite set of reporting, person/animal-role and person-like action predicates, plus explicit quantified shared-name syntax. The speaker grammar requires complete name evidence, distinct source citations and an adjacent grammatical basis. Pronoun antecedents require a preceding named subject or a matching explicit role statement; named listeners alone do not suffice. These guards restrict model choices and can reduce coverage. They do not establish general entity recognition or coreference, and never write accepted logical identities.

Reproduce with the already provisioned exact model store:

```sh
cargo run --release --locked --example neural_corpus -- MODEL_STORE fixtures/core-attribution.json
cargo run --release --locked --example neural_corpus -- MODEL_STORE fixtures/release-smoke-attribution.json
```

Each JSONL starts with model/configuration pins and the corpus SHA-256, then records exact source text, UTF-8 ranges, original candidate IDs, expected and actual decisions, and wall time. `*-raw.log` records bounded literal model replies. [v3-summary.json](v3-summary.json) pins the fixture/result/log hashes and limitations. The broader `fixtures/grounding-attribution.json` is an authored development extension; it is not included in the final reported counts.

## Retired development profiles

| Earlier stage | Observed authored result |
| --- | --- |
| Qwen3-1.7B, speaker first | 1 of 4 targets matched |
| Qwen3-4B-Instruct-2507, speaker first | 2 of 4 |
| Same 4B, evidence-first speaker output | 4 of 4 |
| V2 private name classifier, development smoke probes | 8 of 8 |
| V2 independent core development corpus | Neural 5 of 10; rules 4 of 10 |
| V2 additional contextual-name checks | Neural 2 of 2; rules 2 of 2 |

The older JSONL files preserve those earlier probes. Their apparent small-fixture gains did not predict reliable semantics on the independent core corpus. Adapter 1.0.0 explicitly rejects v2 requests instead of silently applying changed v3 inference to a pinned old profile. The retained v2 model manifest is historical evidence only.
