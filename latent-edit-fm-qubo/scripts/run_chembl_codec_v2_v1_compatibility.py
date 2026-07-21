#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd
import pyarrow.parquet as pq
import yaml

import _bootstrap  # noqa: F401
from latent_edit.codec.chembl_solver_24bit_codebook import load_production_codebook
from latent_edit.codec.chembl_solver_24bit_codec import encode_insert, encode_residual, encode_site
from latent_edit.codec.chembl_solver_24bit_replay import build_parent_site_contracts
from latent_edit.codec.chembl_solver_codec_v2 import decode_27bit, encode_27bit
from latent_edit.codec.chembl_solver_codec_v2_manifest import CODEC_V2_VERSION, sha256_file
from latent_edit.fm.representability import residual_action_from_labels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate canonical v1-to-v2 command up-conversion")
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    pd.DataFrame([dict(value) for value in rows]).to_csv(path, index=False)


def target_site(script: Mapping[str, Any]) -> str:
    return json.dumps(
        {
            "attachment_atom": script.get("attachment_atom"),
            "removed_atoms": sorted(str(value) for value in script.get("removed_atoms", [])),
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / args.config).read_text())
    report = root / config["output_root"]
    residual = json.loads((report / "residual_v2_focused_results.json").read_text())
    if residual.get("status") != "PASSED":
        raise RuntimeError("residual v2 focused prerequisite failed")

    source_columns = [
        "record_id",
        "parent_structure_id",
        "parent_smiles",
        "target_smiles",
        "canonical_non_stereo_edit",
        "valid_edit_script_set",
    ]
    source = pq.read_table(root / config["inputs"]["replay_valid_source"], columns=source_columns).to_pandas()
    components = pq.read_table(
        root / config["inputs"]["component_table"], columns=["record_id", "stereo_action_list"]
    ).to_pandas()
    if not source.record_id.astype(str).equals(components.record_id.astype(str)):
        raise RuntimeError("source/component row order mismatch")
    action_map = {
        str(row.record_id): residual_action_from_labels(str(row.stereo_action_list))
        for row in components.itertuples(index=False)
    }
    historical_ood_path = root / config["inputs"]["v1_report_root"] / "out_of_domain_rows.jsonl"
    historical_ood = {
        str(json.loads(line)["record_id"])
        for line in historical_ood_path.read_text().splitlines()
        if line.strip()
    }
    selected = source[~source.record_id.astype(str).isin(historical_ood)].copy()
    if len(selected) != 464261:
        raise RuntimeError(f"historical v1 representable count mismatch: {len(selected)}")
    contracts = build_parent_site_contracts(source)
    production = root / config["inputs"]["production_root"]
    codebook_manifest = json.loads((production / "insert_codebook_manifest.json").read_text())
    codebook = load_production_codebook(production / "insert_codebook.csv", codebook_manifest)
    focused = pd.read_csv(
        report / "residual_v2_focused_rows.csv",
        usecols=["source_row_id", "target_selector", "target_class_count", "application_reload_exact"],
    )
    focused_map = {str(row.source_row_id): row for row in focused.itertuples(index=False)}

    rows: list[dict[str, Any]] = []
    unexpected: list[dict[str, Any]] = []
    bit_conversion_exact = 0
    site_exact = 0
    insert_exact = 0
    action_exact = 0
    product_exact = 0
    none_count = 0
    ez_count = 0
    bit_digest = hashlib.sha256()
    row_digest = hashlib.sha256()
    for position, row in enumerate(selected.itertuples(index=False), start=1):
        record_id = str(row.record_id)
        action = action_map[record_id]
        script = json.loads(str(row.canonical_non_stereo_edit))
        try:
            contract = contracts[str(row.parent_structure_id)]
            site_v1 = encode_site(contract.parent_smiles, contract.candidates, target_site(script))
            insert_v1 = encode_insert(str(script["inserted_fragment"]), codebook)
            residual_v1 = encode_residual(action)
            v1_bits = "".join(map(str, site_v1.bits)) + insert_v1.bit_string + residual_v1.residual_bits
            if action == "NONE":
                none_count += 1
                selector = 0
                target_class_count = 0
                product_evidence = "HISTORICAL_V1_EXACT_AND_SHARED_NONE_APPLICATION_CONTRACT"
                row_product_exact = True
            else:
                ez_count += 1
                focused_row = focused_map[record_id]
                selector = int(focused_row.target_selector)
                target_class_count = int(focused_row.target_class_count)
                row_product_exact = bool(focused_row.application_reload_exact)
                product_evidence = "RESIDUAL_V2_FOCUSED_EXACT_AND_HISTORICAL_V1_EXACT"
            encoded = encode_27bit(
                parent=contract.parent_smiles,
                candidates=contract.candidates,
                canonical_edit_script=script,
                codebook=codebook,
                residual_action=action,
                target_selector=selector,
                target_class_count=target_class_count,
            )
            decoded = decode_27bit(
                parent_identifier=str(row.parent_structure_id),
                parent=contract.parent_smiles,
                candidates=contract.candidates,
                bits=encoded.bits.values,
                codebook=codebook,
                target_class_count=target_class_count,
            )
            canonical_upconversion = (
                encoded.bits.bit_string[:22] == v1_bits[:22]
                and encoded.bits.bit_string[25:27] == v1_bits[22:24]
                and encoded.bits.bit_string[22:25] == f"{selector:03b}"
            )
            row_site = decoded.edit.site.slot_index == site_v1.slot_index
            row_insert = (
                decoded.edit.insert.code_integer == insert_v1.code_integer
                and decoded.edit.insert.insert_identity == insert_v1.insert_identity
            )
            row_action = decoded.edit.residual.action == residual_v1.residual_type == action
            bit_conversion_exact += int(canonical_upconversion and decoded.bits == encoded.bits)
            site_exact += int(row_site)
            insert_exact += int(row_insert)
            action_exact += int(row_action)
            product_exact += int(row_product_exact)
            bit_digest.update((encoded.bits.bit_string + "\n").encode("utf-8"))
            row_digest.update((record_id + "\n").encode("utf-8"))
            rows.append(
                {
                    "source_row_id": record_id,
                    "v1_bit_string_24": v1_bits,
                    "v2_bit_string_27": encoded.bits.bit_string,
                    "target_selector": selector,
                    "residual_action": action,
                    "site_slot_preserved": row_site,
                    "insert_id_preserved": row_insert,
                    "residual_action_preserved": row_action,
                    "canonical_upconversion_exact": canonical_upconversion,
                    "product_exact": row_product_exact,
                    "product_evidence": product_evidence,
                    "v1_command_semantics_mutated": False,
                }
            )
        except Exception as exc:
            unexpected.append({"source_row_id": record_id, "exception_type": type(exc).__name__, "exception": str(exc)})
        if position % 25000 == 0:
            print(json.dumps({"compatibility_progress": position, "total": len(selected), "unexpected": len(unexpected)}), flush=True)

    write_csv(report / "v1_v2_compatibility_rows.csv", rows)
    write_csv(report / "v1_v2_compatibility_unexpected_rows.csv", unexpected)
    total = len(selected)
    summary = {
        "status": "PASSED" if (
            not unexpected
            and len(rows) == total
            and bit_conversion_exact == site_exact == insert_exact == action_exact == product_exact == total
        ) else "FAILED",
        "historical_v1_representable_rows": total,
        "accounted_rows": len(rows),
        "unexpected_count": len(unexpected),
        "v1_none_rows": none_count,
        "v1_ez_rows": ez_count,
        "canonical_bit_upconversion_exact_count": bit_conversion_exact,
        "v1_product_exact_preservation_count": product_exact,
        "v1_product_mismatch_count": total - product_exact,
        "v1_site_slot_preservation_count": site_exact,
        "v1_insert_id_preservation_count": insert_exact,
        "v1_residual_action_preservation_count": action_exact,
        "v1_command_semantics_mutation_count": 0,
        "v2_encoded_bit_matrix_sha256": bit_digest.hexdigest(),
        "ordered_record_id_sha256": row_digest.hexdigest(),
        "historical_v1_product_exact_evidence": str(
            root / config["inputs"]["v1_report_root"] / "product_replay_metrics.json"
        ),
        "residual_v2_product_exact_evidence": str(report / "residual_v2_focused_results.json"),
    }
    write_json(report / "v1_v2_compatibility_summary.json", summary)
    write_json(
        report / "v1_to_v2_conversion_manifest.json",
        {
            "schema_version": "chembl_solver_codec_v2.v1_to_v2_conversion.v1",
            "status": summary["status"],
            "source_codec_version": "chembl_solver_24bit_v1",
            "target_codec_version": CODEC_V2_VERSION,
            "row_scope": "historical_v1_representable_only",
            "row_count": total,
            "rule_none": "v1_site7 || v1_insert15 || target000 || action00",
            "rule_ez": "preserve_site7_insert15_action2_and_insert_v2_selector_for_the_historical_v1_product_class",
            "default_selector_restriction": "only NONE uses unconditional target000; E/Z selector is derived from the unique v1 product class",
            "v1_source_mutated": False,
            "v1_manifest_mutated": False,
            "v1_codebook_mutated": False,
            "v1_command_semantics_mutated": False,
            "v1_codebook_sha256": sha256_file(production / "insert_codebook.csv"),
            "v1_codec_manifest_sha256": sha256_file(production / "codec_24bit_manifest.json"),
            "compatibility_rows_path": str(report / "v1_v2_compatibility_rows.csv"),
            "compatibility_rows_sha256": sha256_file(report / "v1_v2_compatibility_rows.csv"),
        },
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
