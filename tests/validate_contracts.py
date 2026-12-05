#!/usr/bin/env python3
"""Validate whisperbook-cast v2.0 CLI outputs against Contracts v2.0 JSON Schemas."""
import json
import pathlib
import subprocess
import sys
import tempfile

from jsonschema import Draft202012Validator
from referencing import Registry, Resource


def load_registry(contracts_dir: pathlib.Path) -> Registry:
    reg = Registry()
    for p in sorted((contracts_dir / "schemas").rglob("*.json")):
        schema = json.loads(p.read_text(encoding="utf-8"))
        reg = reg.with_resource(schema["$id"], Resource.from_contents(schema))
    return reg


def validate(reg: Registry, contracts_dir: pathlib.Path, rel_schema: str, instance: dict) -> None:
    schema = json.loads((contracts_dir / "schemas" / rel_schema).read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema, registry=reg)
    errors = sorted(validator.iter_errors(instance), key=lambda e: list(e.path))
    if errors:
        msgs = "\n".join(f"  {list(e.path)}: {e.message}" for e in errors)
        raise AssertionError(f"Schema {rel_schema} failed:\n{msgs}")


def run_cli(binary: pathlib.Path, args: list[str], stdin_data: str | None = None) -> str:
    proc = subprocess.run(
        [str(binary), *args],
        input=stdin_data,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"CLI {args} exited {proc.returncode}:\n{proc.stderr}")
    return proc.stdout


def canonical_put(store: pathlib.Path, schema_id: str, obj: dict) -> dict:
    import hashlib
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    objs = store / "objects"
    objs.mkdir(parents=True, exist_ok=True)
    (objs / digest).write_bytes(raw)
    return {
        "schema_id": schema_id,
        "schema_version": 2,
        "sha256": digest,
        "media_type": "application/json",
        "byte_length": len(raw),
    }


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: validate_contracts.py <whisperbook-contracts-dir>", file=sys.stderr)
        return 2
    contracts = pathlib.Path(sys.argv[1]).resolve()
    repo = pathlib.Path(__file__).resolve().parent.parent
    binary = repo / "target" / "release" / "whisperbook-cast"
    if not binary.exists():
        binary = repo / "target" / "debug" / "whisperbook-cast"
    if not binary.exists():
        raise AssertionError(f"whisperbook-cast binary not found under {repo / 'target'}")

    reg = load_registry(contracts)

    # 1. Validate describe()
    caps = json.loads(run_cli(binary, ["describe"]))
    validate(reg, contracts, "capabilities.schema.json", caps)
    assert caps["wire_version"] == "2.1.0"
    assert caps["adapter_version"] == "2.1.0"

    with tempfile.TemporaryDirectory() as tmp:
        store = pathlib.Path(tmp)
        chapter_slice = {
            "schema_id": "whisperbook.chapter_slice",
            "schema_version": 2,
            "chapter_id": "ch-1",
            "title": "Chapter 1",
            "language": "fr",
            "extent": "chapter",
            "blocks": [
                {
                    "block_id": "b-0",
                    "text": "Puis le docteur Élodie, une femme grande et calme, entra.",
                    "role": "narration",
                },
                {
                    "block_id": "b-1",
                    "text": "« Bonjour, dit-elle, êtes-vous prêt ? »",
                    "role": "dialogue",
                },
                {
                    "block_id": "b-2",
                    "text": "« Oui, » répondit Élodie.",
                    "role": "dialogue",
                },
            ],
        }
        validate(reg, contracts, "artifacts/chapter_slice.schema.json", chapter_slice)
        slice_ref = canonical_put(store, "whisperbook.chapter_slice", chapter_slice)
        grants = [slice_ref]

        def call_op(op_id: str, payload: dict, op_schema: str, art_schema: str) -> tuple[dict, dict]:
            validate(reg, contracts, op_schema, payload)
            inv = {
                "execution_id": f"exec-{op_id}",
                "attempt_id": "attempt-1",
                "request": {
                    "operation_id": op_id,
                    "operation_version": 2,
                    "payload": payload,
                    "input_artifacts": grants,
                    "required_features": ["en-fr-rule-baseline"],
                    "execution_profile": {
                        "profile_id": "default",
                        "adapter_id": "whisperbook-cast",
                        "adapter_version": "2.1.0",
                        "model_assets": [],
                        "semantic_settings": {},
                        "runtime_hints": {"num_threads": 2, "accelerator": "cpu"},
                    },
                },
            }
            validate(reg, contracts, "invocation.schema.json", inv)
            out = run_cli(binary, ["execute", "--store", str(store)], json.dumps(inv))
            events = [json.loads(line) for line in out.strip().splitlines()]
            assert len(events) >= 2
            for ev in events:
                validate(reg, contracts, "event.schema.json", ev)
            term = events[-1]
            assert term["type"] == "completed", term
            validate(reg, contracts, "result.schema.json", term["result"])
            art_ref = term["result"]["output_refs"][0]
            art_obj = json.loads((store / "objects" / art_ref["sha256"]).read_text(encoding="utf-8"))
            validate(reg, contracts, art_schema, art_obj)
            grants.append(art_ref)
            return art_ref, art_obj

        seg_ref, _ = call_op(
            "cast.segment",
            {"chapter_slice": slice_ref, "chapter_id": "ch-1"},
            "operations/cast.segment.schema.json",
            "artifacts/segmentation.schema.json",
        )
        m_ref, _ = call_op(
            "cast.mentions",
            {"chapter_slice": slice_ref, "segmentation": seg_ref},
            "operations/cast.mentions.schema.json",
            "artifacts/mentions.schema.json",
        )
        c_ref, c_obj = call_op(
            "cast.reconcile",
            {"mention_sets": [m_ref]},
            "operations/cast.reconcile.schema.json",
            "artifacts/cast_candidates.schema.json",
        )
        _, a_obj = call_op(
            "cast.attribute",
            {"chapter_slice": slice_ref, "segmentation": seg_ref, "cast_candidates": c_ref},
            "operations/cast.attribute.schema.json",
            "artifacts/attribution.schema.json",
        )
        # Verify gender_hint appears on unknown line (`dit-elle`) and never on candidate/narrator
        unknowns = [d for d in a_obj["decisions"] if d["speaker_kind"] == "unknown"]
        assert any(d.get("gender_hint") == "female" for d in unknowns), unknowns
        for d in a_obj["decisions"]:
            if d["speaker_kind"] != "unknown":
                assert "gender_hint" not in d

        cid = c_obj["candidates"][0]["candidate_id"]
        _, sheet_obj = call_op(
            "cast.describe",
            {"cast_candidates": c_ref, "candidate_id": cid},
            "operations/cast.describe.schema.json",
            "artifacts/character_sheet.schema.json",
        )
        assert sheet_obj["evidence"], sheet_obj

    print("whisperbook-cast Contracts v2.0 validation PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
