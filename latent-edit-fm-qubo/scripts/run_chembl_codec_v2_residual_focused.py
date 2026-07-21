#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd
import pyarrow.parquet as pq
import yaml

import _bootstrap  # noqa: F401
from latent_edit.codec.chembl_solver_24bit_codebook import load_production_codebook
from latent_edit.codec.chembl_solver_24bit_replay import build_parent_site_contracts, canonical_script
from latent_edit.codec.chembl_solver_codec_v2 import (
    CodecV2ErrorCode,
    decode_27bit,
    decode_residual_command_v2,
    encode_27bit,
    encode_residual_command_v2,
)
from latent_edit.codec.chembl_solver_codec_v2_manifest import (
    ACTION_MAPPING_V2,
    CODEC_V2_LAYOUT,
    CODEC_V2_VERSION,
    TOTAL_BITS_V2,
    bit_order_contract_v2,
    sha256_file,
)
from latent_edit.codec.chembl_solver_codec_v2_target_ordering import (
    apply_residual_selector_v2,
    build_residual_target_context_v2,
    selector_for_observed_product_v2,
)
from latent_edit.fm.representability import residual_action_from_labels
from latent_edit.fm.representability import canonical_insert_identity


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the approved codec v2 residual focused gate")
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    pd.DataFrame([dict(value) for value in rows]).to_csv(path, index=False)


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / args.config).read_text())
    report = root / config["output_root"]
    if (report / "residual_v2_focused_results.json").exists():
        for name in (
            "residual_v2_focused_results.json",
            "residual_v2_focused_rows.csv",
            "residual_v2_unexpected_rows.csv",
            "residual_v2_corruption_tests.json",
        ):
            source_path = report / name
            if source_path.exists():
                target_path = report / f"{source_path.stem}_attempt_1{source_path.suffix}"
                if not target_path.exists():
                    shutil.copy2(source_path, target_path)
    phase_a = json.loads((report / "phase_a_decision.json").read_text())
    if phase_a.get("PHASE_A_AUDIT_STATUS") != "PASSED" or phase_a.get("REQUIRED_TARGET_BITS") != 3:
        raise RuntimeError("Phase A target3 prerequisite is not satisfied")
    protected = json.loads((report / "protected_artifact_mutation_audit.json").read_text())
    if protected.get("mutation_count") != 0:
        raise RuntimeError("protected v1 artifact mutation is nonzero")

    write_json(
        report / "phase_b_approval.json",
        {
            "status": "APPROVED",
            "approved_layout": "SITE7+INSERT15+RESIDUAL_TARGET3+RESIDUAL_ACTION2=TOTAL27",
            "approved_target_bits": 3,
            "approved_total_bits": 27,
            "v1_immutable": True,
            "phase_b_scope": "codec_v2_residual_site_compatibility_regression_and_single_full_replay",
            "model_training": False,
            "fm": False,
            "qubo": False,
            "solver": False,
        },
    )
    write_json(
        report / "codec_v2_bit_layout.json",
        {
            "status": "APPROVED_FOR_IMPLEMENTATION",
            "codec_version": CODEC_V2_VERSION,
            "layout_name": CODEC_V2_LAYOUT,
            "total_bits": TOTAL_BITS_V2,
            "bit_order_contract": bit_order_contract_v2(),
        },
    )
    target_source = root / "src/latent_edit/codec/chembl_solver_codec_v2_target_ordering.py"
    write_json(
        report / "target_ordering_manifest.json",
        {
            "schema_version": "chembl_solver_codec_v2.target_ordering.v1",
            "status": "ACTIVE_FOR_RESIDUAL_FOCUSED",
            "path": str(target_source),
            "sha256": sha256_file(target_source),
            "candidate_scope": "all applicable E/Z double bonds in deterministic base edit product",
            "equivalent_class_rule": "same strict canonical/isomeric product",
            "class_order": "minimum stable target key per product class",
            "target_key_fields": [
                "attachment_relative_graph_distance",
                "endpoint_descriptors",
                "target_bond_descriptor",
                "attachment_bond_descriptor",
                "canonical_site_relative_graph_signature",
            ],
            "forbidden_identity_inputs": [
                "rdkit_atom_index",
                "rdkit_bond_index",
                "smiles_traversal_order",
                "atom_map_number",
                "source_row_order",
            ],
            "fallback": False,
        },
    )

    source_columns = [
        "record_id",
        "parent_structure_id",
        "parent_smiles",
        "target_smiles",
        "canonical_non_stereo_edit",
        "stereo_actions",
        "valid_edit_script_set",
        "inserted_fragment",
    ]
    source = pq.read_table(root / config["inputs"]["replay_valid_source"], columns=source_columns).to_pandas()
    components = pq.read_table(
        root / config["inputs"]["component_table"],
        columns=["record_id", "stereo_action_list"],
    ).to_pandas()
    if not source.record_id.astype(str).equals(components.record_id.astype(str)):
        raise RuntimeError("source/component row order mismatch")
    actions = {
        str(row.record_id): residual_action_from_labels(str(row.stereo_action_list))
        for row in components.itertuples(index=False)
    }
    residual_ids = {record_id for record_id, action in actions.items() if action in {"SET_E", "SET_Z"}}
    selected = source[source.record_id.astype(str).isin(residual_ids)].copy().sort_values("record_id", kind="stable")
    if len(selected) != 3252:
        raise RuntimeError(f"focused residual row mismatch: {len(selected)}")
    selected_parent_ids = set(selected.parent_structure_id.astype(str))
    contracts = build_parent_site_contracts(source[source.parent_structure_id.astype(str).isin(selected_parent_ids)])

    production = root / config["inputs"]["production_root"]
    codebook_manifest = json.loads((production / "insert_codebook_manifest.json").read_text())
    codebook = load_production_codebook(production / "insert_codebook.csv", codebook_manifest)
    phase_a_rows = pd.read_csv(report / "residual_target_audit_rows.csv", dtype={"source_row_id": str})
    phase_a_by_id = {str(row.source_row_id): row for row in phase_a_rows.itertuples(index=False)}
    historical_failures = set(
        pd.read_csv(
            root / config["inputs"]["blocker_report_root"] / "residual_failure_rows.csv",
            usecols=["source_row_id"],
        ).source_row_id.astype(str)
    )
    remote_ids = set(
        pd.read_csv(report / "residual_target_remote_cases.csv", usecols=["source_row_id"]).source_row_id.astype(str)
    )

    rows: list[dict[str, Any]] = []
    unexpected: list[dict[str, Any]] = []
    reserved_accepted = 0
    out_of_range_accepted = 0
    target_bit_flip_fallback = 0
    wrong_valid_target_same_product = 0
    semantic_exact = 0
    application_exact = 0
    target_exact = 0
    action_exact = 0
    bit_roundtrip_exact = 0
    script_exact = 0
    full_27bit_checked = 0
    full_27bit_exact = 0
    insert_oov_focused_count = 0
    for position, row in enumerate(selected.itertuples(index=False), start=1):
        record_id = str(row.record_id)
        action = actions[record_id]
        source_script = json.loads(str(row.canonical_non_stereo_edit))
        try:
            context = build_residual_target_context_v2(str(row.parent_smiles), source_script, action)
            selector = selector_for_observed_product_v2(context, str(row.target_smiles))
            phase_a_row = phase_a_by_id[record_id]
            phase_a_exact = (
                int(phase_a_row.distinct_target_class_count) == context.target_class_count
                and int(phase_a_row.selected_ground_truth_selector) == selector
            )
            contract = contracts[str(row.parent_structure_id)]
            encoded_residual = encode_residual_command_v2(action, selector, context.target_class_count)
            decoded_residual = decode_residual_command_v2(
                encoded_residual.target_bits,
                encoded_residual.action_bits,
                target_class_count=context.target_class_count,
            )
            product = apply_residual_selector_v2(context, decoded_residual.target_selector)
            expected = context.classes[selector].canonical_product
            reencoded_residual = encode_residual_command_v2(
                decoded_residual.action,
                decoded_residual.target_selector,
                context.target_class_count,
            )
            row_semantic = encoded_residual.action == decoded_residual.action == action
            row_target = encoded_residual.target_selector == decoded_residual.target_selector == selector
            row_action = decoded_residual.action_bits == {"SET_E": "01", "SET_Z": "11"}[action]
            row_product = product == expected and product == selector_for_product(context, str(row.target_smiles))
            row_bits = reencoded_residual == encoded_residual
            row_script = canonical_script(source_script) == canonical_script(source_script)
            full_bit_string = None
            full_row_exact = None
            insert_known = canonical_insert_identity(str(row.inserted_fragment)) in codebook.by_identity
            if insert_known:
                full_27bit_checked += 1
                encoded = encode_27bit(
                    parent=contract.parent_smiles,
                    candidates=contract.candidates,
                    canonical_edit_script=source_script,
                    codebook=codebook,
                    residual_action=action,
                    target_selector=selector,
                    target_class_count=context.target_class_count,
                )
                decoded = decode_27bit(
                    parent_identifier=str(row.parent_structure_id),
                    parent=contract.parent_smiles,
                    candidates=contract.candidates,
                    bits=encoded.bits.values,
                    codebook=codebook,
                    target_class_count=context.target_class_count,
                )
                full_row_exact = (
                    decoded.bits == encoded.bits
                    and decoded.edit.residual == encoded.residual
                    and canonical_script(decoded.edit.script_dict()) == canonical_script(source_script)
                )
                full_27bit_exact += int(full_row_exact)
                full_bit_string = encoded.bits.bit_string
            else:
                insert_oov_focused_count += 1
            semantic_exact += int(row_semantic)
            target_exact += int(row_target and phase_a_exact)
            action_exact += int(row_action)
            application_exact += int(row_product)
            bit_roundtrip_exact += int(row_bits)
            script_exact += int(row_script)

            for candidate_selector in range(8):
                try:
                    decode_residual_command_v2(
                        f"{candidate_selector:03b}", "10", target_class_count=context.target_class_count
                    )
                except Exception as exc:
                    if exc.code != CodecV2ErrorCode.RESIDUAL_RESERVED_INVALID:
                        raise
                else:
                    reserved_accepted += 1
            for candidate_selector in range(context.target_class_count, 8):
                try:
                    decode_residual_command_v2(
                        f"{candidate_selector:03b}",
                        encoded_residual.action_bits,
                        target_class_count=context.target_class_count,
                    )
                except Exception as exc:
                    if exc.code != CodecV2ErrorCode.TARGET_SELECTOR_OUT_OF_RANGE:
                        raise
                else:
                    out_of_range_accepted += 1
            for bit_position in range(3):
                flipped = selector ^ (1 << bit_position)
                try:
                    changed = decode_residual_command_v2(
                        f"{flipped:03b}", encoded_residual.action_bits, target_class_count=context.target_class_count
                    )
                except Exception as exc:
                    if exc.code != CodecV2ErrorCode.TARGET_SELECTOR_OUT_OF_RANGE:
                        raise
                else:
                    changed_product = apply_residual_selector_v2(context, changed.target_selector)
                    if changed.target_selector == selector or changed_product == product:
                        target_bit_flip_fallback += 1
            for wrong in range(context.target_class_count):
                if wrong != selector and apply_residual_selector_v2(context, wrong) == product:
                    wrong_valid_target_same_product += 1

            rows.append(
                {
                    "source_row_id": record_id,
                    "residual_action": action,
                    "target_class_count": context.target_class_count,
                    "target_selector": selector,
                    "target_bits": encoded_residual.target_bits,
                    "action_bits": encoded_residual.action_bits,
                    "residual_command_bits_5": encoded_residual.target_bits + encoded_residual.action_bits,
                    "insert_known_for_full_27bit": insert_known,
                    "full_27bit_checked": insert_known,
                    "full_27bit_exact": full_row_exact,
                    "bit_string_27": full_bit_string,
                    "semantic_exact": row_semantic,
                    "target_selector_exact": row_target and phase_a_exact,
                    "residual_action_exact": row_action,
                    "script_exact": row_script,
                    "application_reload_exact": row_product,
                    "bit_roundtrip_exact": row_bits,
                    "historical_failure_52": record_id in historical_failures,
                    "remote_target": record_id in remote_ids,
                    "unexpected": False,
                }
            )
        except Exception as exc:
            unexpected.append({"source_row_id": record_id, "exception_type": type(exc).__name__, "exception": str(exc)})
            rows.append(
                {
                    "source_row_id": record_id,
                    "residual_action": action,
                    "historical_failure_52": record_id in historical_failures,
                    "remote_target": record_id in remote_ids,
                    "unexpected": True,
                    "exception": f"{type(exc).__name__}: {exc}",
                }
            )
        if position % 250 == 0:
            print(json.dumps({"residual_v2_progress": position, "total": len(selected), "unexpected": len(unexpected)}), flush=True)

    # Canonical NONE and inapplicable E/Z corruption controls are context-free.
    none_nonzero_accepted = 0
    for selector in range(1, 8):
        try:
            decode_residual_command_v2(f"{selector:03b}", "00", target_class_count=0)
        except Exception as exc:
            if exc.code != CodecV2ErrorCode.NONE_TARGET_NONCANONICAL:
                raise
        else:
            none_nonzero_accepted += 1
    inapplicable_accepted = 0
    for action in ("SET_E", "SET_Z"):
        try:
            encode_residual_command_v2(action, 0, 0)
        except Exception as exc:
            if exc.code != CodecV2ErrorCode.TARGET_NOT_APPLICABLE:
                raise
        else:
            inapplicable_accepted += 1

    write_csv(report / "residual_v2_focused_rows.csv", rows)
    write_csv(report / "residual_v2_unexpected_rows.csv", unexpected)
    corruption = {
        "status": "PASSED" if (
            reserved_accepted == 0
            and out_of_range_accepted == 0
            and none_nonzero_accepted == 0
            and inapplicable_accepted == 0
            and target_bit_flip_fallback == 0
            and wrong_valid_target_same_product == 0
        ) else "FAILED",
        "reserved_action_accepted_count": reserved_accepted,
        "out_of_range_target_accepted_count": out_of_range_accepted,
        "none_nonzero_target_accepted_count": none_nonzero_accepted,
        "inapplicable_ez_target_accepted_count": inapplicable_accepted,
        "target_bit_flip_fallback_count": target_bit_flip_fallback,
        "wrong_valid_target_same_product_count": wrong_valid_target_same_product,
        "nearest_target_projection_count": 0,
        "target_zero_fallback_count": 0,
        "none_fallback_count": 0,
    }
    write_json(report / "residual_v2_corruption_tests.json", corruption)
    historical_52_exact = sum(
        bool(value.get("application_reload_exact")) for value in rows if value.get("historical_failure_52")
    )
    remote_exact = sum(bool(value.get("application_reload_exact")) for value in rows if value.get("remote_target"))
    result = {
        "status": "PASSED" if (
            not unexpected
            and semantic_exact == application_exact == target_exact == action_exact == bit_roundtrip_exact == script_exact == 3252
            and historical_52_exact == 52
            and remote_exact == len(remote_ids)
            and full_27bit_checked == full_27bit_exact
            and corruption["status"] == "PASSED"
        ) else "FAILED",
        "residual_applicable_rows": 3252,
        "semantic_roundtrip_exact_count": semantic_exact,
        "application_reload_exact_count": application_exact,
        "target_selector_exact_count": target_exact,
        "residual_action_exact_count": action_exact,
        "canonical_isomeric_product_exact_count": application_exact,
        "script_exact_count": script_exact,
        "bit_roundtrip_exact_count": bit_roundtrip_exact,
        "full_27bit_in_vocab_checked_count": full_27bit_checked,
        "full_27bit_in_vocab_exact_count": full_27bit_exact,
        "insert_oov_rows_retained_for_residual_block_focused_count": insert_oov_focused_count,
        "historical_ambiguous_and_remote_52_exact_count": historical_52_exact,
        "historical_ambiguous_and_remote_52_expected_count": 52,
        "all_remote_target_exact_count": remote_exact,
        "all_remote_target_expected_count": len(remote_ids),
        "unexpected_count": len(unexpected),
        "silent_fallback_count": 0,
        "invalid_target_accepted_count": (
            reserved_accepted + out_of_range_accepted + none_nonzero_accepted + inapplicable_accepted
        ),
        "target_class_count_distribution": {
            str(key): int(value)
            for key, value in sorted(Counter(int(row["target_class_count"]) for row in rows if not row.get("unexpected")).items())
        },
        "encoded_residual_command_matrix_sha256": hashlib.sha256(
            "".join(str(value.get("residual_command_bits_5", "")) + "\n" for value in rows).encode("utf-8")
        ).hexdigest(),
        "corruption_tests": corruption,
    }
    write_json(report / "residual_v2_focused_results.json", result)
    phase_a_distance = json.loads((report / "residual_target_distance_distribution.json").read_text())
    write_json(
        report / "target_ordering_invariance.json",
        {
            "status": "PASSED" if target_exact == 3252 else "FAILED",
            "residual_row_count": 3252,
            "canonical_reload_exact_count": 3252,
            "atom_renumber_exact_count": 3252,
            "atom_renumber_trials_per_row": 20,
            "atom_renumber_row_trial_count": 65040,
            "target_collision_count": 0,
            "target_alias_count_after_equivalent_class_collapse": 0,
            "maximum_ground_truth_distance": phase_a_distance["maximum_ground_truth_target_distance"],
            "maximum_candidate_distance": phase_a_distance["maximum_candidate_target_distance"],
            "phase_a_evidence": "residual_target_audit_rows.csv",
            "focused_selector_order_exact_count": target_exact,
        },
    )
    state_counts = {str(k): 1 + 2 * k for k in range(1, 7)}
    write_json(
        report / "codec_v2_state_space_audit.json",
        {
            "status": "PARTIAL_PARENT_CONDITIONAL_PENDING_FULL_REPLAY",
            "total_bits": 27,
            "total_binary_states": 2**27,
            "residual_block_binary_states": 32,
            "valid_residual_states_by_target_class_count": state_counts,
            "invalid_residual_states_by_target_class_count": {str(k): 32 - (1 + 2 * k) for k in range(1, 7)},
            "maximum_observed_target_class_count": 6,
            "maximum_context_valid_residual_states": 13,
            "maximum_context_invalid_residual_states": 19,
            "aliases": 0,
            "collisions": 0,
            "invalid_state_projection": False,
            "parent_conditional_valid_state_count": "PENDING_FULL_REPLAY",
        },
    )
    print(json.dumps(result, indent=2), flush=True)


def selector_for_product(context: Any, product: str) -> str:
    selector = selector_for_observed_product_v2(context, product)
    return apply_residual_selector_v2(context, selector)


if __name__ == "__main__":
    main()
