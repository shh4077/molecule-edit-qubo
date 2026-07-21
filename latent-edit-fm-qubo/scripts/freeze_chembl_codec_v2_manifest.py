#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml
from rdkit import rdBase

import _bootstrap  # noqa: F401
from latent_edit.codec.chembl_solver_codec_v2_manifest import (
    bit_order_contract_v2,
    build_codec_v2_manifest,
    sha256_file,
    validate_layout_v2,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Freeze the approved 27-bit codec-v2 manifest after focused gates")
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def require_passed(path: Path) -> dict[str, Any]:
    value = read_json(path)
    if value.get("status") != "PASSED":
        raise RuntimeError(f"required gate is not PASSED: {path}")
    return value


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    config_path = args.config if args.config.is_absolute() else root / args.config
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    report = root / config["output_root"]
    production = root / config["inputs"]["production_root"]
    source = root / config["inputs"]["replay_valid_source"]
    split = root / config["inputs"]["grouped_split_manifest"]
    phase_a = report / "phase_a_decision.json"
    approval = read_json(report / "phase_b_approval.json")
    if approval.get("status") != "APPROVED" or approval.get("approved_total_bits") != 27:
        raise RuntimeError("Phase B 27-bit approval is missing")
    require_passed(report / "residual_v2_focused_results.json")
    require_passed(report / "v1_v2_compatibility_summary.json")
    site = require_passed(report / "site_full_invariance_results.json")
    if site.get("slot_mismatch_count") != 0 or site.get("stable_identity_mismatch_count") != 0:
        raise RuntimeError("site semantic invariance is not exact")

    v1_manifest_path = production / "codec_24bit_manifest.json"
    v1_codebook_path = production / "insert_codebook.csv"
    v1_manifest = read_json(v1_manifest_path)
    target_ordering_path = root / "src/latent_edit/codec/chembl_solver_codec_v2_target_ordering.py"
    site_ordering_path = root / "src/latent_edit/codec/chembl_solver_codec_v2_site_ordering.py"
    manifest = build_codec_v2_manifest(
        source_path=source.resolve(),
        source_sha256=sha256_file(source),
        split_sha256=sha256_file(split),
        v1_codec_manifest_path=v1_manifest_path.resolve(),
        v1_codec_manifest_sha256=sha256_file(v1_manifest_path),
        v1_codebook_path=v1_codebook_path.resolve(),
        v1_codebook_sha256=sha256_file(v1_codebook_path),
        v1_codebook_semantic_sha256=str(v1_manifest["binding"]["codebook_semantic_checksum"]),
        target_ordering_path=target_ordering_path.resolve(),
        target_ordering_sha256=sha256_file(target_ordering_path),
        site_ordering_path=site_ordering_path.resolve(),
        site_ordering_sha256=sha256_file(site_ordering_path),
        phase_a_decision_path=phase_a.resolve(),
        phase_a_decision_sha256=sha256_file(phase_a),
        rdkit_version=rdBase.rdkitVersion,
    )
    manifest["bindings"].update(
        {
            "configuration_path": str(config_path.resolve()),
            "configuration_sha256": sha256_file(config_path),
            "phase_b_approval_path": str((report / "phase_b_approval.json").resolve()),
            "phase_b_approval_sha256": sha256_file(report / "phase_b_approval.json"),
            "residual_focused_evidence_path": str((report / "residual_v2_focused_results.json").resolve()),
            "residual_focused_evidence_sha256": sha256_file(report / "residual_v2_focused_results.json"),
            "v1_v2_compatibility_evidence_path": str((report / "v1_v2_compatibility_summary.json").resolve()),
            "v1_v2_compatibility_evidence_sha256": sha256_file(report / "v1_v2_compatibility_summary.json"),
            "site_invariance_evidence_path": str((report / "site_full_invariance_results.json").resolve()),
            "site_invariance_evidence_sha256": sha256_file(report / "site_full_invariance_results.json"),
        }
    )
    validation = validate_layout_v2(manifest)
    if validation["status"] != "PASSED":
        raise RuntimeError(f"manifest layout validation failed: {validation}")
    manifest_path = report / "codec_v2_manifest.json"
    write_json(manifest_path, manifest)
    manifest_sha256 = sha256_file(manifest_path)
    write_json(
        report / "codec_v2_manifest_checksum.json",
        {
            "schema_version": "chembl_solver_codec_v2.manifest_checksum.v1",
            "path": str(manifest_path.resolve()),
            "sha256": manifest_sha256,
            "layout_validation": validation,
            "status": "PASSED",
        },
    )
    write_json(
        report / "codec_v2_bit_layout.json",
        {
            "status": "ACTIVE_VERSIONED_CODEC_V2",
            "codec_version": manifest["codec_version"],
            "layout_name": manifest["layout_name"],
            "total_bits": manifest["logical_variables"],
            "bit_order_contract": bit_order_contract_v2(),
            "bit_order_checksum": manifest["bit_order_checksum"],
            "manifest_sha256": manifest_sha256,
        },
    )
    write_json(
        report / "site_ordering_manifest.json",
        {
            "schema_version": "chembl_solver_codec_v2.site_ordering.v1",
            "status": "ACTIVE_FOR_CODEC_V2",
            "path": str(site_ordering_path.resolve()),
            "sha256": sha256_file(site_ordering_path),
            "algorithm": "complete frozen v1 chemical-key orbit under canonical graph transport",
            "equivalent_orbit_policy": "one semantic chemical site class",
            "atom_index_tie_break": False,
            "bond_index_tie_break": False,
            "v1_source_modified": False,
            "full_parent_evidence_path": str((report / "site_full_invariance_results.json").resolve()),
            "full_parent_evidence_sha256": sha256_file(report / "site_full_invariance_results.json"),
        },
    )
    print(json.dumps({"status": "PASSED", "manifest_sha256": manifest_sha256, "validation": validation}, indent=2))


if __name__ == "__main__":
    main()
