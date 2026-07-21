from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


CODEC_V2_VERSION = "chembl_solver_codec_v2"
CODEC_V2_LAYOUT = "SITE7_INSERT15_RESIDUAL_TARGET3_RESIDUAL_ACTION2_TOTAL27"
TOTAL_BITS_V2 = 27
SITE_SLICE_V2 = slice(0, 7)
INSERT_SLICE_V2 = slice(7, 22)
TARGET_SLICE_V2 = slice(22, 25)
ACTION_SLICE_V2 = slice(25, 27)
ACTION_MAPPING_V2 = {
    "00": "NONE",
    "01": "SET_E",
    "11": "SET_Z",
    "10": "RESERVED_INVALID",
}


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def semantic_checksum(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(dict(value)).encode("utf-8")).hexdigest()


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def bit_order_contract_v2() -> dict[str, Any]:
    return {
        "schema_version": "chembl_solver_codec_v2.bit_order.v1",
        "codec_version": CODEC_V2_VERSION,
        "layout_name": CODEC_V2_LAYOUT,
        "total_bits": TOTAL_BITS_V2,
        "vector_index_order": "ascending_0_to_26",
        "display_order": "vector_index_0_is_leftmost",
        "full_integer_order": "big_endian_msb_first",
        "concatenation": [
            "site[0:7]",
            "insert[7:22]",
            "residual_target[22:25]",
            "residual_action[25:27]",
        ],
        "site": {"offset": 0, "length": 7, "indices": list(range(0, 7))},
        "insert": {
            "offset": 7,
            "length": 15,
            "indices": list(range(7, 22)),
            "integer_relation": "code_integer == int(bit_string_15, 2)",
            "bit_string_order": "most_significant_bit_first",
        },
        "residual_target": {
            "offset": 22,
            "length": 3,
            "indices": [22, 23, 24],
            "integer_relation": "selector == int(bit_string_3, 2)",
            "ordering": "stable_site_relative_distinct_product_target_class_order",
            "unused_and_out_of_range": "STRICT_INVALID",
        },
        "residual_action": {
            "offset": 25,
            "length": 2,
            "indices": [25, 26],
            "mapping": ACTION_MAPPING_V2,
        },
        "canonical_state_rules": {
            "NONE": "target_selector_must_equal_000",
            "SET_E_SET_Z": "selector_must_be_less_than_parent_edit_context_target_class_count",
            "RESERVED_INVALID": "invalid_for_all_target_selectors",
            "fallback": "forbidden",
        },
    }


def build_codec_v2_manifest(
    *,
    source_path: Path,
    source_sha256: str,
    split_sha256: str,
    v1_codec_manifest_path: Path,
    v1_codec_manifest_sha256: str,
    v1_codebook_path: Path,
    v1_codebook_sha256: str,
    v1_codebook_semantic_sha256: str,
    target_ordering_path: Path,
    target_ordering_sha256: str,
    site_ordering_path: Path,
    site_ordering_sha256: str,
    phase_a_decision_path: Path,
    phase_a_decision_sha256: str,
    rdkit_version: str,
) -> dict[str, Any]:
    bit_order = bit_order_contract_v2()
    return {
        "schema_version": "chembl_solver_codec_v2.manifest.v1",
        "codec_version": CODEC_V2_VERSION,
        "codec_implementation_version": "latent_edit.codec.chembl_solver_codec_v2.r1",
        "layout_name": CODEC_V2_LAYOUT,
        "logical_variables": TOTAL_BITS_V2,
        "blocks": {
            "site": {
                "offset": 0,
                "length": 7,
                "type": "v2_canonical_transport_frozen_v1_key_orbit_one_hot",
                "raw_equivalent_orbit_permutation_is_semantic_change": False,
            },
            "insert": {"offset": 7, "length": 15, "type": "immutable_v1_bijective_codebook"},
            "residual_target": {
                "offset": 22,
                "length": 3,
                "capacity": 8,
                "observed_maximum_distinct_target_classes": 6,
                "out_of_range_policy": "STRICT_INVALID",
            },
            "residual_action": {
                "offset": 25,
                "length": 2,
                "mapping": ACTION_MAPPING_V2,
                "reserved_invalid": "10",
            },
        },
        "canonical_state_rules": bit_order["canonical_state_rules"],
        "bit_order_contract": bit_order,
        "bit_order_checksum": semantic_checksum(bit_order),
        "bindings": {
            "source_dataset_path": str(source_path),
            "source_dataset_sha256": source_sha256,
            "split_sha256": split_sha256,
            "immutable_v1_codec_manifest_path": str(v1_codec_manifest_path),
            "immutable_v1_codec_manifest_sha256": v1_codec_manifest_sha256,
            "immutable_v1_codebook_path": str(v1_codebook_path),
            "immutable_v1_codebook_sha256": v1_codebook_sha256,
            "immutable_v1_codebook_semantic_sha256": v1_codebook_semantic_sha256,
            "target_ordering_path": str(target_ordering_path),
            "target_ordering_sha256": target_ordering_sha256,
            "site_ordering_path": str(site_ordering_path),
            "site_ordering_sha256": site_ordering_sha256,
            "phase_a_decision_path": str(phase_a_decision_path),
            "phase_a_decision_sha256": phase_a_decision_sha256,
            "rdkit_version": rdkit_version,
        },
        "v1_immutable": True,
        "v1_command_semantics_mutated": False,
        "invalid_state_projection": False,
        "nearest_target_fallback": False,
        "none_fallback": False,
        "model_trained": False,
        "fm_executed": False,
        "qubo_generated": False,
        "solver_executed": False,
    }


def validate_layout_v2(manifest: Mapping[str, Any]) -> dict[str, Any]:
    blocks = manifest.get("blocks", {})
    checks = {
        "codec_version_exact": manifest.get("codec_version") == CODEC_V2_VERSION,
        "layout_name_exact": manifest.get("layout_name") == CODEC_V2_LAYOUT,
        "total_bits_27": manifest.get("logical_variables") == 27,
        "site_exact": blocks.get("site", {}).get("offset") == 0 and blocks.get("site", {}).get("length") == 7,
        "insert_exact": blocks.get("insert", {}).get("offset") == 7 and blocks.get("insert", {}).get("length") == 15,
        "target_exact": blocks.get("residual_target", {}).get("offset") == 22 and blocks.get("residual_target", {}).get("length") == 3,
        "action_exact": blocks.get("residual_action", {}).get("offset") == 25 and blocks.get("residual_action", {}).get("length") == 2,
        "action_mapping_exact": blocks.get("residual_action", {}).get("mapping") == ACTION_MAPPING_V2,
        "bit_order_exact": manifest.get("bit_order_contract") == bit_order_contract_v2(),
        "v1_immutable": manifest.get("v1_immutable") is True,
        "fallback_disabled": manifest.get("invalid_state_projection") is False,
    }
    return {"checks": checks, "status": "PASSED" if all(checks.values()) else "FAILED"}
