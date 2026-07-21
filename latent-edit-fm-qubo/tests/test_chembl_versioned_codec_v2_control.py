from __future__ import annotations

import json
from pathlib import Path

from rdkit import Chem

from latent_edit.codec.chembl_solver_codec_v2_target_audit import (
    required_target_bits,
    stable_target_key,
    strict_product_reload,
)
from latent_edit.codec.chembl_solver_codec_v2 import (
    CodecV2ErrorCode,
    decode_residual_command_v2,
    encode_residual_command_v2,
    parse_bits27,
)
from latent_edit.codec.chembl_solver_codec_v2_manifest import (
    ACTION_MAPPING_V2,
    CODEC_V2_LAYOUT,
    TOTAL_BITS_V2,
    bit_order_contract_v2,
)


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/chembl_observed_mmp_v1/chembl_versioned_codec_v2_control_v1"


def read_json(name: str) -> dict:
    return json.loads((REPORT / name).read_text())


def mapped_toy() -> tuple[Chem.Mol, Chem.Bond, Chem.Bond]:
    mol = Chem.MolFromSmiles("[CH3:1]/[CH:2]=[CH:3]/[CH2:4][CH3:5]")
    assert mol is not None
    attachment = mol.GetBondBetweenAtoms(2, 3)
    target = mol.GetBondBetweenAtoms(1, 2)
    assert attachment is not None and target is not None
    return mol, attachment, target


def test_unit_001_required_target_bits() -> None:
    assert required_target_bits(1) == 0
    assert required_target_bits(2) == 1
    assert required_target_bits(3) == 2
    assert required_target_bits(4) == 2
    assert required_target_bits(5) == 3


def test_unit_002_target_key_renumber_invariant() -> None:
    mol, attachment, target = mapped_toy()
    before = stable_target_key(mol, attachment=attachment, target=target, parent_atom_count=3)
    moved = Chem.RenumberAtoms(mol, list(reversed(range(mol.GetNumAtoms()))))
    moved_attachment = next(
        bond
        for bond in moved.GetBonds()
        if sorted((bond.GetBeginAtom().GetAtomMapNum(), bond.GetEndAtom().GetAtomMapNum())) == [3, 4]
    )
    moved_target = next(
        bond
        for bond in moved.GetBonds()
        if sorted((bond.GetBeginAtom().GetAtomMapNum(), bond.GetEndAtom().GetAtomMapNum())) == [2, 3]
    )
    after = stable_target_key(
        moved,
        attachment=moved_attachment,
        target=moved_target,
        parent_atom_count=3,
    )
    assert before == after


def test_unit_003_target_key_excludes_map_numbers() -> None:
    mol, attachment, target = mapped_toy()
    before = stable_target_key(mol, attachment=attachment, target=target, parent_atom_count=3)
    changed = Chem.Mol(mol)
    replacement = {1: 3, 2: 1, 3: 2, 4: 5, 5: 4}
    for atom in changed.GetAtoms():
        atom.SetAtomMapNum(replacement[atom.GetAtomMapNum()])
    changed_attachment = changed.GetBondWithIdx(attachment.GetIdx())
    changed_target = changed.GetBondWithIdx(target.GetIdx())
    after = stable_target_key(
        changed,
        attachment=changed_attachment,
        target=changed_target,
        parent_atom_count=3,
    )
    assert before == after


def test_unit_004_strict_reload_exact() -> None:
    canonical, reloaded = strict_product_reload("C/C=C/C")
    assert canonical == reloaded


def test_phase_b_unit_001_layout_exact() -> None:
    assert TOTAL_BITS_V2 == 27
    assert CODEC_V2_LAYOUT == "SITE7_INSERT15_RESIDUAL_TARGET3_RESIDUAL_ACTION2_TOTAL27"
    assert bit_order_contract_v2()["concatenation"] == [
        "site[0:7]",
        "insert[7:22]",
        "residual_target[22:25]",
        "residual_action[25:27]",
    ]


def test_phase_b_unit_002_action_mapping_exact() -> None:
    assert ACTION_MAPPING_V2 == {
        "00": "NONE",
        "01": "SET_E",
        "11": "SET_Z",
        "10": "RESERVED_INVALID",
    }


def test_phase_b_unit_003_parse_27_exact() -> None:
    value = parse_bits27("1" + "0" * 26)
    assert value.bit_string == "1" + "0" * 26
    assert value.integer == 2**26


def test_phase_b_unit_004_none_zero_canonical() -> None:
    value = encode_residual_command_v2("NONE", 0, 0)
    assert value.target_bits == "000" and value.action_bits == "00"
    assert decode_residual_command_v2("000", "00", target_class_count=0) == value


def test_phase_b_unit_005_none_nonzero_rejected() -> None:
    for selector in range(1, 8):
        try:
            decode_residual_command_v2(f"{selector:03b}", "00", target_class_count=0)
        except Exception as exc:
            assert exc.code == CodecV2ErrorCode.NONE_TARGET_NONCANONICAL
        else:
            raise AssertionError(f"NONE selector {selector} was accepted")


def test_phase_b_unit_006_ez_range_exact() -> None:
    for action, bits in (("SET_E", "01"), ("SET_Z", "11")):
        for selector in range(6):
            encoded = encode_residual_command_v2(action, selector, 6)
            decoded = decode_residual_command_v2(encoded.target_bits, bits, target_class_count=6)
            assert decoded == encoded


def test_phase_b_unit_007_out_of_range_rejected() -> None:
    for selector in (6, 7):
        try:
            decode_residual_command_v2(f"{selector:03b}", "01", target_class_count=6)
        except Exception as exc:
            assert exc.code == CodecV2ErrorCode.TARGET_SELECTOR_OUT_OF_RANGE
        else:
            raise AssertionError(f"out-of-range selector {selector} was accepted")


def test_phase_b_unit_008_reserved_rejected_for_every_target() -> None:
    for selector in range(8):
        try:
            decode_residual_command_v2(f"{selector:03b}", "10", target_class_count=6)
        except Exception as exc:
            assert exc.code == CodecV2ErrorCode.RESIDUAL_RESERVED_INVALID
        else:
            raise AssertionError(f"reserved action with selector {selector} was accepted")


def test_phase_b_unit_009_inapplicable_target_rejected() -> None:
    for action in ("SET_E", "SET_Z"):
        try:
            encode_residual_command_v2(action, 0, 0)
        except Exception as exc:
            assert exc.code == CodecV2ErrorCode.TARGET_NOT_APPLICABLE
        else:
            raise AssertionError(f"{action} without target classes was accepted")


def test_report_001_prerequisite_passed() -> None:
    assert read_json("prerequisite_audit.json")["status"] == "PASSED"


def test_report_002_phase_a_accounting_exact() -> None:
    value = read_json("phase_a_decision.json")
    assert value["RESIDUAL_APPLICABLE_ROW_COUNT"] == 3252
    assert value["ACCOUNTED_ROW_COUNT"] == 3252
    assert value["SILENT_DROP_COUNT"] == 0


def test_report_003_phase_a_unexpected_zero() -> None:
    assert read_json("phase_a_decision.json")["UNEXPECTED_COUNT"] == 0


def test_report_004_ground_truth_targets_identified() -> None:
    value = read_json("phase_a_decision.json")
    assert value["GROUND_TRUTH_TARGET_IDENTIFIED_COUNT"] == value["RESIDUAL_APPLICABLE_ROW_COUNT"]


def test_report_005_target_identity_invariant() -> None:
    value = read_json("phase_a_decision.json")
    assert value["TARGET_RELOAD_INVARIANCE_FAILURE_COUNT"] == 0
    assert value["TARGET_RENUMBER_INVARIANCE_FAILURE_COUNT"] == 0


def test_report_006_target_collision_alias_zero() -> None:
    value = read_json("phase_a_decision.json")
    assert value["TARGET_COLLISION_COUNT"] == 0
    assert value["TARGET_ALIAS_COUNT_AFTER_EQUIVALENT_CLASS_COLLAPSE"] == 0


def test_report_007_capacity_matches_distribution() -> None:
    decision = read_json("phase_a_decision.json")
    distribution = read_json("residual_target_multiplicity_distribution.json")
    assert decision["MAXIMUM_RAW_TARGET_COUNT"] == distribution["maximum_raw_target_count"]
    assert decision["MAXIMUM_DISTINCT_TARGET_CLASS_COUNT"] == distribution["maximum_distinct_target_class_count"]
    assert decision["REQUIRED_TARGET_BITS"] == required_target_bits(distribution["maximum_distinct_target_class_count"])


def test_report_008_v1_protected() -> None:
    value = read_json("protected_artifact_mutation_audit.json")
    assert value["status"] == "PASSED"
    assert value["mutation_count"] == 0


def test_report_009_full_replay_not_run_before_gates() -> None:
    value = read_json("full_replay_metrics.json")
    assert value["status"] in {"NOT_RUN_PREREQUISITE_FAILED", "PASSED"}
    if value["status"] == "PASSED":
        assert value["source_rows"] == 492028
        assert value["unexpected_failure_rows"] == 0
        assert value["silent_drop_count"] == 0


def test_report_010_historical_v1_gate_preserved() -> None:
    assert read_json("final_decision.json")["READY_FOR_24BIT_FM_DATASET"] == "NO"


def test_phase_b_report_001_residual_focused_exact() -> None:
    value = read_json("residual_v2_focused_results.json")
    assert value["status"] == "PASSED"
    assert value["canonical_isomeric_product_exact_count"] == 3252
    assert value["historical_ambiguous_and_remote_52_exact_count"] == 52
    assert value["invalid_target_accepted_count"] == 0


def test_phase_b_report_002_v1_conversion_exact() -> None:
    value = read_json("v1_v2_compatibility_summary.json")
    assert value["status"] == "PASSED"
    assert value["v1_product_exact_preservation_count"] == 464261
    assert value["v1_product_mismatch_count"] == 0
    assert value["v1_command_semantics_mutation_count"] == 0


def test_phase_b_report_003_site_semantic_invariance_exact() -> None:
    value = read_json("site_full_invariance_results.json")
    assert value["status"] == "PASSED"
    assert value["canonical_reload_exact_count"] == 129295
    assert value["atom_renumber_exact_count"] == 129295
    assert value["slot_mismatch_count"] == 0
    assert value["raw_original_position_permutation_count"] == 4


def test_phase_b_report_004_manifest_is_bound_and_27_bit() -> None:
    value = read_json("codec_v2_manifest.json")
    assert value["codec_version"] == "chembl_solver_codec_v2"
    assert value["logical_variables"] == 27
    assert value["v1_immutable"] is True
    assert value["invalid_state_projection"] is False


def test_phase_b_report_005_full_replay_marker_is_single_run() -> None:
    marker = REPORT / "full_replay_run_marker.json"
    if marker.exists():
        value = json.loads(marker.read_text())
        assert value["run_ordinal"] == 1
        assert value["rerun_allowed"] is False
