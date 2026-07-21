#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd
import pyarrow.parquet as pq
import yaml
from rdkit import Chem

import _bootstrap  # noqa: F401
from latent_edit.codec.chembl_solver_24bit_codebook import load_production_codebook
from latent_edit.codec.chembl_solver_24bit_replay import build_parent_site_contracts, canonical_script
from latent_edit.codec.chembl_solver_codec_v2 import (
    CodecV2ContractError,
    decode_27bit,
    decode_residual_command_v2,
    encode_27bit,
)
from latent_edit.codec.chembl_solver_codec_v2_manifest import sha256_file, validate_layout_v2
from latent_edit.codec.chembl_solver_codec_v2_target_ordering import (
    apply_residual_selector_v2,
    build_residual_target_context_v2,
    selector_for_observed_product_v2,
)
from latent_edit.data.insert_vocabulary_audit import extend_component_split
from latent_edit.data.stereo_identity import canonical_unmapped_smiles
from latent_edit.fm.representability import canonical_insert_identity, residual_action_from_labels


EXPECTED_SOURCE_ROWS = 492_028
EXPECTED_PARENT_COUNT = 129_295
EXPECTED_V1_IN_DOMAIN = 464_261
EXPECTED_V2_IN_DOMAIN = 464_309
EXPECTED_V2_OUT_OF_DOMAIN = 27_719
EXPECTED_RECOVERED_RESIDUAL = 48


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the single authorized 492,028-row codec-v2 replay")
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> None:
    pd.DataFrame([dict(value) for value in rows], columns=list(columns)).to_csv(path, index=False)


def canonical_target(smiles: str) -> str:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise ValueError("target product failed to parse")
    return canonical_unmapped_smiles(mol)


def nonstereo(smiles: str) -> str:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise ValueError("product failed to parse")
    Chem.RemoveStereochemistry(mol)
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)


def primary_reason(reasons: Sequence[str], priority: Sequence[str]) -> str:
    return next((value for value in priority if value in reasons), "OTHER")


def protection_audit(root: Path, report: Path) -> dict[str, Any]:
    before = read_json(report / "protected_artifacts_before.json")
    after_rows: list[dict[str, Any]] = []
    changed: list[dict[str, Any]] = []
    missing: list[str] = []
    for expected in before["artifacts"]:
        path = root / expected["path"]
        if not path.is_file():
            missing.append(str(expected["path"]))
            continue
        current = {
            **expected,
            "absolute_path": str(path.resolve()),
            "size_bytes": int(path.stat().st_size),
            "mtime_epoch_seconds": float(path.stat().st_mtime),
            "sha256": sha256_file(path),
        }
        after_rows.append(current)
        if current["sha256"] != expected["sha256"] or current["size_bytes"] != expected["size_bytes"]:
            changed.append(
                {
                    "path": expected["path"],
                    "before_sha256": expected["sha256"],
                    "after_sha256": current["sha256"],
                    "before_size_bytes": expected["size_bytes"],
                    "after_size_bytes": current["size_bytes"],
                }
            )
    after = {
        "schema_version": "chembl_versioned_codec_v2_control_v1.protected_artifacts.v1",
        "artifact_count": len(after_rows),
        "artifacts": after_rows,
    }
    audit = {
        "status": "PASSED" if not missing and not changed and len(after_rows) == before["artifact_count"] else "FAILED",
        "before_artifact_count": int(before["artifact_count"]),
        "after_artifact_count": len(after_rows),
        "missing_protected_paths": missing,
        "mutated_protected_paths": changed,
        "mutation_count": len(missing) + len(changed),
    }
    write_json(report / "protected_artifacts_after.json", after)
    write_json(report / "protected_artifact_mutation_audit.json", audit)
    return audit


def require_prerequisites(root: Path, config_path: Path, config: Mapping[str, Any], report: Path) -> dict[str, Any]:
    required = {
        "residual_focused": read_json(report / "residual_v2_focused_results.json").get("status") == "PASSED",
        "v1_v2_compatibility": read_json(report / "v1_v2_compatibility_summary.json").get("status") == "PASSED",
        "site_full": read_json(report / "site_full_invariance_results.json").get("status") == "PASSED",
        "site_slot_mismatch_zero": read_json(report / "site_full_invariance_results.json").get("slot_mismatch_count") == 0,
        "related_regression": read_json(report / "related_regression_results.json").get("failed") == 0,
        "full_regression": read_json(report / "full_regression_results.json").get("failed") == 0,
        "phase_b_approved": read_json(report / "phase_b_approval.json").get("status") == "APPROVED",
    }
    manifest_path = report / "codec_v2_manifest.json"
    manifest = read_json(manifest_path)
    bindings = manifest["bindings"]
    source = root / config["inputs"]["replay_valid_source"]
    production = root / config["inputs"]["production_root"]
    required.update(
        {
            "manifest_layout": validate_layout_v2(manifest).get("status") == "PASSED",
            "manifest_checksum": read_json(report / "codec_v2_manifest_checksum.json").get("sha256") == sha256_file(manifest_path),
            "source_binding": bindings.get("source_dataset_sha256") == sha256_file(source),
            "v1_manifest_binding": bindings.get("immutable_v1_codec_manifest_sha256") == sha256_file(production / "codec_24bit_manifest.json"),
            "v1_codebook_binding": bindings.get("immutable_v1_codebook_sha256") == sha256_file(production / "insert_codebook.csv"),
            "configuration_binding": bindings.get("configuration_sha256") == sha256_file(config_path),
        }
    )
    protection = protection_audit(root, report)
    required["protected_v1_unchanged"] = protection["status"] == "PASSED"
    state = strict_state_space_audit()
    write_json(report / "codec_v2_state_space_audit.json", state)
    required["strict_state_space"] = state["status"] == "PASSED"
    result = {
        "status": "PASSED" if all(required.values()) else "FAILED",
        "checks": required,
        "configuration_path": str(config_path.resolve()),
        "configuration_sha256": sha256_file(config_path),
        "codec_v2_manifest_path": str(manifest_path.resolve()),
        "codec_v2_manifest_sha256": sha256_file(manifest_path),
        "protected_artifact_mutation_count": protection["mutation_count"],
    }
    write_json(report / "phase_b_full_replay_preflight.json", result)
    if result["status"] != "PASSED":
        raise RuntimeError(f"full replay prerequisite failed: {required}")
    return result


def strict_state_space_audit() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    accepted_total = 0
    unexpected_accept = 0
    unexpected_reject = 0
    for count in range(7):
        accepted = 0
        for selector in range(8):
            for action_bits, action in (("00", "NONE"), ("01", "SET_E"), ("10", "RESERVED_INVALID"), ("11", "SET_Z")):
                expected = (action == "NONE" and selector == 0) or (
                    action in {"SET_E", "SET_Z"} and count > 0 and selector < count
                )
                try:
                    decode_residual_command_v2(f"{selector:03b}", action_bits, target_class_count=count)
                    observed = True
                except CodecV2ContractError:
                    observed = False
                accepted += int(observed)
                unexpected_accept += int(observed and not expected)
                unexpected_reject += int(expected and not observed)
        accepted_total += accepted
        rows.append(
            {
                "target_class_count": count,
                "binary_states": 32,
                "valid_states": accepted,
                "expected_valid_states": 1 + 2 * count,
                "invalid_states": 32 - accepted,
            }
        )
    return {
        "status": "PASSED" if unexpected_accept == unexpected_reject == 0 else "FAILED",
        "total_bits": 27,
        "residual_block_binary_states": 32,
        "contexts": rows,
        "unexpected_accept_count": unexpected_accept,
        "unexpected_reject_count": unexpected_reject,
        "invalid_state_projection": False,
        "target_zero_fallback": False,
        "nearest_target_fallback": False,
        "none_fallback": False,
        "accepted_state_observations": accepted_total,
    }


def split_rows(root: Path, config: Mapping[str, Any], source: pd.DataFrame) -> tuple[pd.Series, dict[str, Any]]:
    nodes = pd.read_parquet(
        root / config["inputs"]["molecule_nodes"],
        columns=["canonical_structure_id", "component_id"],
    )
    grouped = read_json(root / config["inputs"]["grouped_split_manifest"])
    assignment, assignment_audit = extend_component_split(
        nodes.component_id.astype(str).tolist(),
        grouped["component_assignments"],
        seed=20260720,
        ratios=[0.8, 0.1, 0.1],
    )
    node_component = dict(zip(nodes.canonical_structure_id.astype(str), nodes.component_id.astype(str)))
    parent_component = source.parent_structure_id.astype(str).map(node_component)
    product_component = source.product_structure_id.astype(str).map(node_component)
    if parent_component.isna().any() or product_component.isna().any() or not parent_component.equals(product_component):
        raise RuntimeError("component split source contract failed")
    split = parent_component.map(assignment).astype(str)
    leakage = {
        "parent_split_leakage_count": int((pd.DataFrame({"id": source.parent_structure_id, "split": split}).groupby("id").split.nunique() > 1).sum()),
        "product_split_leakage_count": int((pd.DataFrame({"id": source.product_structure_id, "split": split}).groupby("id").split.nunique() > 1).sum()),
        "reverse_pair_split_leakage_count": int((pd.DataFrame({"id": source.undirected_pair_id, "split": split}).groupby("id").split.nunique() > 1).sum()),
    }
    counts = {str(key): int(value) for key, value in split.value_counts().items()}
    expected = {"train": 398200, "validation": 43488, "test": 50340}
    if counts != expected or any(leakage.values()):
        raise RuntimeError(f"split reproduction failed: counts={counts}, leakage={leakage}")
    digest = hashlib.sha256()
    for record_id, split_name in zip(source.record_id.astype(str), split):
        digest.update(f"{record_id}\t{split_name}\n".encode("utf-8"))
    return split, {
        "counts": counts,
        "leakage": leakage,
        "ordered_record_split_checksum": digest.hexdigest(),
        "assignment_audit": assignment_audit,
    }


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    config_path = args.config if args.config.is_absolute() else root / args.config
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    report = root / config["output_root"]
    marker_path = report / "full_replay_run_marker.json"
    if marker_path.exists():
        marker = read_json(marker_path)
        raise RuntimeError(f"full replay is single-run and marker already exists: {marker}")
    placeholder = read_json(report / "full_replay_metrics.json")
    if placeholder.get("status") != "NOT_RUN_PREREQUISITE_FAILED":
        raise RuntimeError("full replay output is not the untouched Phase-A placeholder")
    preflight = require_prerequisites(root, config_path, config, report)

    source_path = root / config["inputs"]["replay_valid_source"]
    component_path = root / config["inputs"]["component_table"]
    source_columns = [
        "record_id",
        "undirected_pair_id",
        "parent_structure_id",
        "product_structure_id",
        "parent_smiles",
        "target_smiles",
        "canonical_non_stereo_edit",
        "valid_edit_script_set",
        "valid_graph",
        "connectivity_exact",
        "stereo_complete_exact",
    ]
    component_columns = ["record_id", "stereo_action_list"]
    source = pq.read_table(source_path, columns=source_columns).to_pandas()
    components = pq.read_table(component_path, columns=component_columns).to_pandas()
    if len(source) != EXPECTED_SOURCE_ROWS or not source.record_id.astype(str).equals(components.record_id.astype(str)):
        raise RuntimeError("source/component full row order mismatch")
    splits, split_audit = split_rows(root, config, source)
    contracts = build_parent_site_contracts(source)
    if len(contracts) != EXPECTED_PARENT_COUNT:
        raise RuntimeError(f"parent contract count mismatch: {len(contracts)}")
    production = root / config["inputs"]["production_root"]
    codebook = load_production_codebook(
        production / "insert_codebook.csv",
        read_json(production / "insert_codebook_manifest.json"),
    )
    historical_v1_ids = set(
        pd.read_csv(report / "v1_v2_compatibility_rows.csv", usecols=["source_row_id"]).source_row_id.astype(str)
    )
    if len(historical_v1_ids) != EXPECTED_V1_IN_DOMAIN:
        raise RuntimeError("historical v1 in-domain evidence count mismatch")
    priority = read_json(root / config["inputs"]["v1_report_root"] / "out_of_domain_taxonomy.json")["primary_priority"]

    marker = {
        "schema_version": "chembl_solver_codec_v2.full_replay_run_marker.v1",
        "run_ordinal": 1,
        "rerun_allowed": False,
        "status": "RUNNING",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_path": str(source_path.resolve()),
        "source_sha256": sha256_file(source_path),
        "source_rows": len(source),
        "codec_v2_manifest_sha256": preflight["codec_v2_manifest_sha256"],
    }
    write_json(marker_path, marker)

    started = time.perf_counter()
    counters: Counter[str] = Counter()
    split_counters = {name: Counter() for name in ("train", "validation", "test")}
    ood_rows: list[dict[str, Any]] = []
    mismatch_rows: list[dict[str, Any]] = []
    unexpected_rows: list[dict[str, Any]] = []
    target_class_distribution: Counter[int] = Counter()
    classification_digest = hashlib.sha256()
    bit_digest = hashlib.sha256()
    replay_digest = hashlib.sha256()
    record_digest = hashlib.sha256()

    for index, (row, component, split_name) in enumerate(
        zip(source.itertuples(index=False), components.itertuples(index=False), splits),
        start=1,
    ):
        record_id = str(row.record_id)
        split_name = str(split_name)
        split_counter = split_counters[split_name]
        counters["source_rows"] += 1
        split_counter["source_rows"] += 1
        record_digest.update((record_id + "\n").encode("utf-8"))
        script = json.loads(str(row.canonical_non_stereo_edit))
        action = residual_action_from_labels(str(component.stereo_action_list))
        parent_id = str(row.parent_structure_id)
        contract = contracts.get(parent_id)
        insert_identity = canonical_insert_identity(str(script["inserted_fragment"]))
        target_signature = json.dumps(
            {
                "attachment_atom": script.get("attachment_atom"),
                "removed_atoms": sorted(str(value) for value in script.get("removed_atoms", [])),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        reasons: list[str] = []
        if not bool(row.valid_graph and row.connectivity_exact and row.stereo_complete_exact):
            reasons.append("SOURCE_INVALID")
        if action == "UNSUPPORTED":
            reasons.append("RESIDUAL_SCOPE_EXCLUDED")
        if insert_identity not in codebook.by_identity:
            reasons.append("INSERT_OOV_15BIT")
        if contract is None or len(contract.candidates) > 7 or target_signature not in {value.signature for value in contract.candidates}:
            reasons.append("SITE_UNREPRESENTABLE")
        if reasons:
            primary = primary_reason(reasons, priority)
            counters["out_of_domain_rows"] += 1
            split_counter["out_of_domain_rows"] += 1
            counters[f"reason:{primary}"] += 1
            counters["multi_label_out_of_domain_rows"] += int(len(reasons) > 1)
            classification_digest.update(f"{record_id}\tOUT_OF_DOMAIN\t{primary}\t{','.join(sorted(reasons))}\n".encode("utf-8"))
            ood_rows.append(
                {
                    "record_id": record_id,
                    "split": split_name,
                    "primary_reason": primary,
                    "all_reasons": json.dumps(sorted(reasons)),
                    "residual_action": action,
                    "insert_identity": insert_identity,
                }
            )
            if index % 25_000 == 0:
                print(json.dumps({"full_replay_progress": index, "total": len(source), "in_domain": counters["in_domain_rows"], "out_of_domain": counters["out_of_domain_rows"], "unexpected": counters["unexpected_failure_rows"]}), flush=True)
            continue

        try:
            source_context = build_residual_target_context_v2(str(row.parent_smiles), script, action)
            selector = selector_for_observed_product_v2(source_context, str(row.target_smiles))
            target_class_distribution[source_context.target_class_count] += 1
            encoded = encode_27bit(
                parent=contract.parent_smiles,
                candidates=contract.candidates,
                canonical_edit_script=script,
                codebook=codebook,
                residual_action=action,
                target_selector=selector,
                target_class_count=source_context.target_class_count,
            )
            decoded = decode_27bit(
                parent_identifier=parent_id,
                parent=contract.parent_smiles,
                candidates=contract.candidates,
                bits=encoded.bits.values,
                codebook=codebook,
                target_class_count=source_context.target_class_count,
            )
            decoded_script = decoded.edit.script_dict()
            script_is_exact = canonical_script(decoded_script) == canonical_script(script)
            decoded_context = (
                source_context
                if script_is_exact and decoded.edit.residual.action == action
                else build_residual_target_context_v2(
                    str(row.parent_smiles), decoded_script, decoded.edit.residual.action
                )
            )
            observed = apply_residual_selector_v2(decoded_context, decoded.edit.residual.target_selector)
            expected = canonical_target(str(row.target_smiles))
            reencoded = encode_27bit(
                parent=contract.parent_smiles,
                candidates=contract.candidates,
                canonical_edit_script=decoded_script,
                codebook=codebook,
                residual_action=decoded.edit.residual.action,
                target_selector=decoded.edit.residual.target_selector,
                target_class_count=decoded_context.target_class_count,
            )
            checks = {
                "site_exact": decoded.edit.selected_candidate.signature == target_signature,
                "insert_exact": decoded.edit.insert.insert_identity == insert_identity,
                "residual_action_exact": decoded.edit.residual.action == action,
                "residual_target_exact": decoded.edit.residual.target_selector == selector,
                "target_class_count_exact": decoded_context.target_class_count == source_context.target_class_count,
                "script_exact": script_is_exact,
                "connectivity_exact": nonstereo(observed) == nonstereo(expected),
                "strict_isomeric_product_exact": observed == expected,
                "canonical_reload_exact": canonical_target(observed) == observed,
                "bit_roundtrip_exact": reencoded.bits == encoded.bits,
            }
            counters["in_domain_rows"] += 1
            split_counter["in_domain_rows"] += 1
            for name, passed in checks.items():
                counters[name] += int(passed)
                split_counter[name] += int(passed)
            counters["historical_v1_in_domain_replayed"] += int(record_id in historical_v1_ids)
            counters["historical_v1_product_exact"] += int(record_id in historical_v1_ids and checks["strict_isomeric_product_exact"])
            counters["recovered_historical_v1_ood"] += int(record_id not in historical_v1_ids)
            counters["recovered_historical_v1_ood_product_exact"] += int(record_id not in historical_v1_ids and checks["strict_isomeric_product_exact"])
            classification_digest.update(f"{record_id}\tIN_DOMAIN\n".encode("utf-8"))
            bit_digest.update(f"{record_id}\t{encoded.bits.bit_string}\n".encode("utf-8"))
            replay_digest.update(f"{record_id}\t{observed}\n".encode("utf-8"))
            if not all(checks.values()):
                mismatch_rows.append(
                    {
                        "record_id": record_id,
                        "split": split_name,
                        "checks": json.dumps(checks, sort_keys=True),
                        "expected_product": expected,
                        "observed_product": observed,
                    }
                )
        except Exception as exc:
            counters["unexpected_failure_rows"] += 1
            split_counter["unexpected_failure_rows"] += 1
            classification_digest.update(f"{record_id}\tUNEXPECTED\t{type(exc).__name__}\n".encode("utf-8"))
            unexpected_rows.append(
                {
                    "record_id": record_id,
                    "split": split_name,
                    "exception_type": type(exc).__name__,
                    "exception": str(exc),
                }
            )
        if index % 25_000 == 0:
            print(json.dumps({"full_replay_progress": index, "total": len(source), "in_domain": counters["in_domain_rows"], "out_of_domain": counters["out_of_domain_rows"], "unexpected": counters["unexpected_failure_rows"]}), flush=True)

    elapsed = time.perf_counter() - started
    in_domain = int(counters["in_domain_rows"])
    out_of_domain = int(counters["out_of_domain_rows"])
    unexpected = int(counters["unexpected_failure_rows"])
    accounted = in_domain + out_of_domain + unexpected
    exact_fields = [
        "site_exact",
        "insert_exact",
        "residual_action_exact",
        "residual_target_exact",
        "target_class_count_exact",
        "script_exact",
        "connectivity_exact",
        "strict_isomeric_product_exact",
        "canonical_reload_exact",
        "bit_roundtrip_exact",
    ]
    gate_passed = (
        accounted == EXPECTED_SOURCE_ROWS
        and in_domain == EXPECTED_V2_IN_DOMAIN
        and out_of_domain == EXPECTED_V2_OUT_OF_DOMAIN
        and unexpected == 0
        and not mismatch_rows
        and all(int(counters[name]) == in_domain for name in exact_fields)
        and int(counters["historical_v1_in_domain_replayed"]) == EXPECTED_V1_IN_DOMAIN
        and int(counters["historical_v1_product_exact"]) == EXPECTED_V1_IN_DOMAIN
        and int(counters["recovered_historical_v1_ood"]) == EXPECTED_RECOVERED_RESIDUAL
        and int(counters["recovered_historical_v1_ood_product_exact"]) == EXPECTED_RECOVERED_RESIDUAL
    )
    status = "PASSED" if gate_passed else "FAILED"
    metrics = {
        "status": status,
        "source_rows": EXPECTED_SOURCE_ROWS,
        "in_domain_rows": in_domain,
        "out_of_domain_rows": out_of_domain,
        "unexpected_failure_rows": unexpected,
        "silent_drop_count": EXPECTED_SOURCE_ROWS - accounted,
        "mismatch_row_count": len(mismatch_rows),
        "exact_metrics": {name: {"count": int(counters[name]), "rows": in_domain, "rate": int(counters[name]) / max(1, in_domain)} for name in exact_fields},
        "residual_applicable_total_evidence": 3252,
        "residual_full_27bit_in_domain_count": sum(value for key, value in target_class_distribution.items() if key > 0),
        "residual_insert_oov_focused_evidence_count": 549,
        "historical_residual_failure_52_exact_evidence_count": 52,
        "target_class_count_distribution_in_domain": {str(key): int(value) for key, value in sorted(target_class_distribution.items())},
        "elapsed_seconds": elapsed,
        "full_replay_execution_count": 1,
        "target_used_for_selector_label_construction_and_evaluation": True,
        "target_used_by_decode_or_application": False,
        "model_generation_claimed": False,
    }
    accounting = {
        "status": "PASSED" if accounted == EXPECTED_SOURCE_ROWS and unexpected == 0 else "FAILED",
        "source_rows": EXPECTED_SOURCE_ROWS,
        "accounted_rows": accounted,
        "in_domain_rows": in_domain,
        "out_of_domain_rows": out_of_domain,
        "unexpected_failure_rows": unexpected,
        "silent_drop_count": EXPECTED_SOURCE_ROWS - accounted,
        "primary_reason_counts": {key.split(":", 1)[1]: int(value) for key, value in counters.items() if key.startswith("reason:")},
        "multi_label_out_of_domain_rows": int(counters["multi_label_out_of_domain_rows"]),
        "split_audit": split_audit,
    }
    comparison = {
        "status": "PASSED" if gate_passed else "FAILED",
        "historical_v1_in_domain_rows": EXPECTED_V1_IN_DOMAIN,
        "v2_in_domain_rows": in_domain,
        "in_domain_gain": in_domain - EXPECTED_V1_IN_DOMAIN,
        "historical_v1_in_domain_replayed_count": int(counters["historical_v1_in_domain_replayed"]),
        "historical_v1_product_exact_count": int(counters["historical_v1_product_exact"]),
        "historical_v1_product_mismatch_count": EXPECTED_V1_IN_DOMAIN - int(counters["historical_v1_product_exact"]),
        "recovered_historical_residual_failure_rows": int(counters["recovered_historical_v1_ood"]),
        "recovered_historical_residual_failure_product_exact_count": int(counters["recovered_historical_v1_ood_product_exact"]),
        "newly_lost_historical_v1_rows": EXPECTED_V1_IN_DOMAIN - int(counters["historical_v1_in_domain_replayed"]),
    }
    checksums = {
        "status": status,
        "source_ordered_record_id_sha256": record_digest.hexdigest(),
        "classification_sha256": classification_digest.hexdigest(),
        "encoded_in_domain_27bit_matrix_sha256": bit_digest.hexdigest(),
        "strict_isomeric_replay_sha256": replay_digest.hexdigest(),
        "codec_v2_manifest_sha256": preflight["codec_v2_manifest_sha256"],
        "site_ordering_sha256": sha256_file(root / "src/latent_edit/codec/chembl_solver_codec_v2_site_ordering.py"),
        "target_ordering_sha256": sha256_file(root / "src/latent_edit/codec/chembl_solver_codec_v2_target_ordering.py"),
        "v1_codebook_sha256": sha256_file(production / "insert_codebook.csv"),
        "full_replay_execution_count": 1,
    }
    write_json(report / "full_replay_metrics.json", metrics)
    write_json(report / "full_replay_accounting.json", accounting)
    write_json(report / "full_replay_regression_comparison.json", comparison)
    write_json(report / "deterministic_replay_checksums.json", checksums)
    write_csv(report / "full_replay_out_of_domain_rows.csv", ood_rows, ["record_id", "split", "primary_reason", "all_reasons", "residual_action", "insert_identity"])
    write_csv(report / "full_replay_mismatch_rows.csv", mismatch_rows, ["record_id", "split", "checks", "expected_product", "observed_product"])
    write_csv(report / "full_replay_unexpected_rows.csv", unexpected_rows, ["record_id", "split", "exception_type", "exception"])
    split_rows_output = []
    for name in ("train", "validation", "test"):
        value = split_counters[name]
        split_rows_output.append(
            {
                "split": name,
                "source_rows": int(value["source_rows"]),
                "in_domain_rows": int(value["in_domain_rows"]),
                "out_of_domain_rows": int(value["out_of_domain_rows"]),
                "unexpected_failure_rows": int(value["unexpected_failure_rows"]),
                **{field: int(value[field]) for field in exact_fields},
            }
        )
    write_csv(report / "full_replay_by_split.csv", split_rows_output, ["split", "source_rows", "in_domain_rows", "out_of_domain_rows", "unexpected_failure_rows", *exact_fields])
    marker.update(
        {
            "status": "COMPLETED" if status == "PASSED" else "COMPLETED_FAILED_GATE",
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": elapsed,
            "result_status": status,
            "in_domain_rows": in_domain,
            "out_of_domain_rows": out_of_domain,
            "unexpected_failure_rows": unexpected,
            "result_checksum": sha256_file(report / "full_replay_metrics.json"),
        }
    )
    write_json(marker_path, marker)
    print(json.dumps({"status": status, "metrics": metrics, "accounting": accounting, "comparison": comparison, "checksums": checksums}, indent=2), flush=True)
    if status != "PASSED":
        raise RuntimeError("single full replay completed but the gate failed")


if __name__ == "__main__":
    main()
