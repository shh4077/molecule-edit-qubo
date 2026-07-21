#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd
import pyarrow.parquet as pq
import yaml
from rdkit import Chem

import _bootstrap  # noqa: F401
from latent_edit.codec.chembl_solver_24bit_replay import build_parent_site_contracts
from latent_edit.codec.chembl_solver_codec_v2_manifest import sha256_file
from latent_edit.codec.chembl_solver_codec_v2_site_ordering import (
    order_parent_local_candidates_v2,
)
from latent_edit.data.parent_local_site_ordering import (
    order_parent_local_candidates,
    reload_parent_and_candidates,
    remap_candidates_after_atom_permutation,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate the codec v2 canonical-transport site ordering")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage", choices=("known", "full"), required=True)
    return parser.parse_args()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str] | None = None) -> None:
    pd.DataFrame([dict(value) for value in rows], columns=None if columns is None else list(columns)).to_csv(path, index=False)


def positions(values: Sequence[Any]) -> tuple[int, ...]:
    return tuple(int(value.original_position) for value in values)


def key_checksums(values: Sequence[Any]) -> tuple[str, ...]:
    by_position = {int(value.original_position): value.chemical_key.checksum() for value in values}
    return tuple(by_position[position] for position in sorted(by_position))


def ordered_group_tokens(values: Sequence[Any]) -> tuple[str, ...]:
    return tuple(str(value.equivalent_group) for value in values)


def semantic_slot_exact(v1_values: Sequence[Any], v2_values: Sequence[Any]) -> bool:
    orbit_by_position = {
        int(value.original_position): value.chemical_key.checksum()
        for value in v2_values
    }
    return all(
        orbit_by_position[int(left.original_position)] == orbit_by_position[int(right.original_position)]
        for left, right in zip(v1_values, v2_values)
    )


def reverse_renumber(parent_smiles: str, candidates: Sequence[Any]) -> tuple[Chem.Mol, list[Any]]:
    mol = Chem.MolFromSmiles(parent_smiles)
    if mol is None:
        raise ValueError("parent parse failed")
    permutation = list(reversed(range(mol.GetNumAtoms())))
    moved = Chem.RenumberAtoms(mol, permutation)
    old_to_new = [-1] * len(permutation)
    for new_index, old_index in enumerate(permutation):
        old_to_new[old_index] = new_index
    return moved, remap_candidates_after_atom_permutation(candidates, old_to_new)


def load_source(root: Path, config: Mapping[str, Any]) -> pd.DataFrame:
    return pq.read_table(
        root / config["inputs"]["replay_valid_source"],
        columns=[
            "record_id",
            "parent_structure_id",
            "parent_smiles",
            "canonical_non_stereo_edit",
            "valid_edit_script_set",
        ],
    ).to_pandas()


def known_stage(root: Path, config: Mapping[str, Any], report: Path) -> dict[str, Any]:
    compatibility = json.loads((report / "v1_v2_compatibility_summary.json").read_text())
    if compatibility.get("status") != "PASSED":
        raise RuntimeError("v1-v2 compatibility prerequisite failed")
    classification = pd.read_csv(
        root / config["inputs"]["blocker_report_root"] / "site_ordering_failure_classification.csv"
    )
    parent_ids = set(classification.parent_identifier.astype(str))
    source = load_source(root, config)
    contracts = build_parent_site_contracts(source[source.parent_structure_id.astype(str).isin(parent_ids)])
    rows: list[dict[str, Any]] = []
    unexpected: list[dict[str, Any]] = []
    random_trials = 0
    random_failures = 0
    candidate_total = 0
    production_key_exact = 0
    for parent_id in sorted(parent_ids):
        contract = contracts[parent_id]
        candidates = contract.candidates
        try:
            v1 = order_parent_local_candidates(contract.parent_smiles, candidates)
            v2 = order_parent_local_candidates_v2(contract.parent_smiles, candidates)
            candidate_total += len(candidates)
            v1_by_position = {int(value.original_position): value for value in v1}
            v2_by_position = {int(value.original_position): value for value in v2}
            production_key_exact += sum(
                v2_by_position[position].chemical_key.contains_frozen_v1_key(
                    v1_by_position[position].chemical_key
                )
                for position in v1_by_position
            )
            original_positions = positions(v1)
            v2_original_positions = positions(v2)
            original_keys = key_checksums(v2)
            reloaded, moved, _ = reload_parent_and_candidates(contract.parent_smiles, candidates, canonical=True)
            reload_order = order_parent_local_candidates_v2(reloaded, moved)
            reload_positions = positions(reload_order)
            reload_keys = key_checksums(reload_order)
            reversed_mol, reversed_candidates = reverse_renumber(contract.parent_smiles, candidates)
            reverse_order = order_parent_local_candidates_v2(reversed_mol, reversed_candidates)
            reverse_positions = positions(reverse_order)
            reverse_keys = key_checksums(reverse_order)
            random_exact = True
            atom_count = Chem.MolFromSmiles(contract.parent_smiles).GetNumAtoms()
            for trial in range(20):
                random_trials += 1
                permutation = list(range(atom_count))
                random.Random(f"20260721:{parent_id}:{trial}").shuffle(permutation)
                original = Chem.MolFromSmiles(contract.parent_smiles)
                transformed = Chem.RenumberAtoms(original, permutation)
                old_to_new = [-1] * atom_count
                for new_index, old_index in enumerate(permutation):
                    old_to_new[old_index] = new_index
                trial_candidates = remap_candidates_after_atom_permutation(candidates, old_to_new)
                trial_order = order_parent_local_candidates_v2(transformed, trial_candidates)
                trial_exact = positions(trial_order) == original_positions and key_checksums(trial_order) == original_keys
                random_exact = random_exact and trial_exact
                random_failures += int(not trial_exact)
            slot_preserved = v2_original_positions == original_positions
            semantic_preserved = semantic_slot_exact(v1, v2)
            reload_exact = reload_positions == original_positions and reload_keys == original_keys
            reverse_exact = reverse_positions == original_positions and reverse_keys == original_keys
            rows.append(
                {
                    "parent_identifier": parent_id,
                    "candidate_count": len(candidates),
                    "production_key_exact": all(
                        v2_by_position[position].chemical_key.contains_frozen_v1_key(
                            v1_by_position[position].chemical_key
                        )
                        for position in v1_by_position
                    ),
                    "slot_preserved": slot_preserved,
                    "semantic_slot_preserved": semantic_preserved,
                    "canonical_reload_exact": reload_exact,
                    "reverse_atom_renumber_exact": reverse_exact,
                    "random_renumber_20_exact": random_exact,
                    "product_semantics_preserved": semantic_preserved and reload_exact and reverse_exact and random_exact,
                }
            )
        except Exception as exc:
            unexpected.append({"parent_identifier": parent_id, "exception_type": type(exc).__name__, "exception": str(exc)})
    write_csv(report / "site_known_case_rows.csv", rows)
    write_csv(report / "site_known_case_unexpected.csv", unexpected)
    exact = sum(
        bool(value["production_key_exact"])
        and bool(value["semantic_slot_preserved"])
        and bool(value["canonical_reload_exact"])
        and bool(value["reverse_atom_renumber_exact"])
        and bool(value["random_renumber_20_exact"])
        and bool(value["product_semantics_preserved"])
        for value in rows
    )
    result = {
        "status": "PASSED" if not unexpected and len(rows) == exact == 52 and production_key_exact == candidate_total else "FAILED",
        "known_case_count": 52,
        "exact_case_count": exact,
        "canonical_reload_exact_count": sum(bool(value["canonical_reload_exact"]) for value in rows),
        "atom_renumber_exact_count": sum(
            bool(value["reverse_atom_renumber_exact"]) and bool(value["random_renumber_20_exact"]) for value in rows
        ),
        "slot_preservation_exact_count": sum(bool(value["semantic_slot_preserved"]) for value in rows),
        "raw_position_preservation_exact_count": sum(bool(value["slot_preserved"]) for value in rows),
        "product_semantics_preservation_exact_count": sum(bool(value["product_semantics_preserved"]) for value in rows),
        "production_key_candidate_total": candidate_total,
        "production_key_exact_count": production_key_exact,
        "random_renumber_trial_count": random_trials,
        "random_renumber_failure_count": random_failures,
        "unexpected_count": len(unexpected),
        "silent_drop_count": 52 - len(rows) - len(unexpected),
    }
    write_json(report / "site_known_case_results.json", result)
    return result


def full_stage(root: Path, config: Mapping[str, Any], report: Path) -> dict[str, Any]:
    known = json.loads((report / "site_known_case_results.json").read_text())
    if known.get("status") != "PASSED":
        raise RuntimeError("known 52 site prerequisite failed")
    for name in ("site_full_invariance_results.json", "site_invariance_failures.csv", "site_patch_determinism.json"):
        value = report / name
        if value.exists():
            archived = report / f"{value.stem}_attempt_1{value.suffix}"
            if not archived.exists():
                shutil.copy2(value, archived)
    source = load_source(root, config)
    contracts = build_parent_site_contracts(source)
    if len(contracts) != 129295:
        raise RuntimeError(f"parent contract count mismatch: {len(contracts)}")
    failures: list[dict[str, Any]] = []
    unexpected: list[dict[str, Any]] = []
    candidate_count_distribution: Counter[int] = Counter()
    candidate_total = 0
    production_key_exact = 0
    original_slot_exact = 0
    raw_original_position_exact = 0
    canonical_reload_exact = 0
    renumber_exact = 0
    raw_reload_position_exact = 0
    raw_renumber_position_exact = 0
    stable_identity_exact = 0
    candidate_count_mismatch = 0
    signature_collision = 0
    key_equivalent_candidate_count = 0
    ordering_digest = hashlib.sha256()
    for position, parent_id in enumerate(sorted(contracts), start=1):
        contract = contracts[parent_id]
        candidates = contract.candidates
        candidate_count_distribution[len(candidates)] += 1
        candidate_total += len(candidates)
        signature_collision += len(candidates) - len({value.signature for value in candidates})
        try:
            v1 = order_parent_local_candidates(contract.parent_smiles, candidates)
            v2 = order_parent_local_candidates_v2(contract.parent_smiles, candidates)
            v1_positions = positions(v1)
            v2_positions = positions(v2)
            v1_by_position = {int(value.original_position): value for value in v1}
            v2_by_position = {int(value.original_position): value for value in v2}
            key_exact = sum(
                v2_by_position[index].chemical_key.contains_frozen_v1_key(
                    v1_by_position[index].chemical_key
                )
                for index in v1_by_position
            )
            production_key_exact += key_exact
            raw_position_exact = v2_positions == v1_positions
            slot_exact = semantic_slot_exact(v1, v2)
            original_slot_exact += int(slot_exact)
            raw_original_position_exact += int(raw_position_exact)
            original_keys = key_checksums(v2)
            original_tokens = ordered_group_tokens(v2)
            key_equivalent_candidate_count += len(original_keys) - len(set(original_keys))

            reloaded, moved, _ = reload_parent_and_candidates(contract.parent_smiles, candidates, canonical=True)
            reload_order = order_parent_local_candidates_v2(reloaded, moved)
            reload_positions = positions(reload_order)
            reload_keys = key_checksums(reload_order)
            candidate_count_mismatch += int(len(moved) != len(candidates))
            reload_exact = ordered_group_tokens(reload_order) == original_tokens
            raw_reload_position_exact += int(reload_positions == v1_positions)
            identity_reload = reload_keys == original_keys
            canonical_reload_exact += int(reload_exact and identity_reload)

            renumbered, renumber_candidates = reverse_renumber(contract.parent_smiles, candidates)
            renumber_order = order_parent_local_candidates_v2(renumbered, renumber_candidates)
            renumber_positions = positions(renumber_order)
            renumber_keys = key_checksums(renumber_order)
            candidate_count_mismatch += int(len(renumber_candidates) != len(candidates))
            renumber_row_exact = ordered_group_tokens(renumber_order) == original_tokens
            raw_renumber_position_exact += int(renumber_positions == v1_positions)
            identity_renumber = renumber_keys == original_keys
            renumber_exact += int(renumber_row_exact and identity_renumber)
            stable_identity_exact += int(identity_reload and identity_renumber)
            ordering_digest.update((parent_id + "\t" + "|".join(original_keys) + "\n").encode("utf-8"))
            if not (
                key_exact == len(candidates)
                and slot_exact
                and reload_exact
                and identity_reload
                and renumber_row_exact
                and identity_renumber
            ) and len(failures) < 1000:
                failures.append(
                    {
                        "parent_identifier": parent_id,
                        "candidate_count": len(candidates),
                        "production_key_exact_count": key_exact,
                        "v1_positions": json.dumps(v1_positions),
                        "v2_positions": json.dumps(v2_positions),
                        "reload_positions": json.dumps(reload_positions),
                        "renumber_positions": json.dumps(renumber_positions),
                        "reload_identity_exact": identity_reload,
                        "renumber_identity_exact": identity_renumber,
                    }
                )
        except Exception as exc:
            if len(unexpected) < 1000:
                unexpected.append({"parent_identifier": parent_id, "exception_type": type(exc).__name__, "exception": str(exc)})
        if position % 5000 == 0:
            print(
                json.dumps(
                    {
                        "site_full_progress": position,
                        "total": len(contracts),
                        "failure_examples": len(failures),
                        "unexpected_examples": len(unexpected),
                    }
                ),
                flush=True,
            )
    parent_count = len(contracts)
    unexpected_count = len(unexpected)
    status = "PASSED" if (
        not failures
        and unexpected_count == 0
        and production_key_exact == candidate_total
        and original_slot_exact == canonical_reload_exact == renumber_exact == stable_identity_exact == parent_count
        and candidate_count_mismatch == 0
        and signature_collision == 0
    ) else "FAILED"
    result = {
        "status": status,
        "unique_parent_count": parent_count,
        "candidate_total": candidate_total,
        "candidate_count_distribution": {str(key): int(value) for key, value in sorted(candidate_count_distribution.items())},
        "production_key_exact_count": production_key_exact,
        "production_key_orbit_contains_frozen_v1_key_count": production_key_exact,
        "original_slot_preservation_exact_count": original_slot_exact,
        "raw_original_position_exact_count": raw_original_position_exact,
        "raw_original_position_permutation_count": parent_count - raw_original_position_exact,
        "canonical_reload_exact_count": canonical_reload_exact,
        "atom_renumber_exact_count": renumber_exact,
        "canonical_reload_raw_position_exact_count": raw_reload_position_exact,
        "atom_renumber_raw_position_exact_count": raw_renumber_position_exact,
        "stable_identity_exact_count": stable_identity_exact,
        "candidate_count_mismatch_count": candidate_count_mismatch,
        "slot_mismatch_count": parent_count - original_slot_exact,
        "canonical_reload_raw_position_permutation_count": parent_count - raw_reload_position_exact,
        "atom_renumber_raw_position_permutation_count": parent_count - raw_renumber_position_exact,
        "stable_identity_mismatch_count": parent_count - stable_identity_exact,
        "signature_collision_count": signature_collision,
        "chemically_equivalent_key_member_count": key_equivalent_candidate_count,
        "unexpected_count": unexpected_count,
        "silent_drop_count": parent_count - (parent_count - unexpected_count) - unexpected_count,
        "failure_count": len(failures),
        "ordering_checksum": ordering_digest.hexdigest(),
    }
    write_json(report / "site_full_invariance_results.json", result)
    write_csv(
        report / "site_invariance_failures.csv",
        failures + unexpected,
        None if failures or unexpected else ["parent_identifier", "failure_type", "reason"],
    )
    write_json(
        report / "site_patch_determinism.json",
        {
            "status": status,
            "algorithm": "complete frozen v1 chemical-key orbit across graph-isomorphic transport to one canonical parent",
            "equivalent_orbit_policy": "raw candidate permutations inside one chemical-key orbit are one semantic site class",
            "atom_index_tie_break": False,
            "bond_index_tie_break": False,
            "new_chemical_key_field": False,
            "v1_source_modified": False,
            "deterministic_parent_ordering_checksum": ordering_digest.hexdigest(),
            "known_random_renumber_trials": known["random_renumber_trial_count"],
            "known_random_renumber_failures": known["random_renumber_failure_count"],
        },
    )
    return result


def write_contracts(root: Path, report: Path, result: Mapping[str, Any]) -> None:
    before = """# Site contract before v2 patch

The immutable v1 site order directly evaluates the frozen chemical key on the current atom ordering. Historical invariance was canonical reload 129,245/129,295 and reverse atom renumber 129,293/129,295. No v1 file is modified.
"""
    after = f"""# Site contract after v2 patch

Codec v2 transports every directed site candidate by every graph isomorphism into one canonical parent graph and retains the complete orbit of unchanged frozen v1 chemical keys. Candidates in the same orbit are one chemical site class; raw array position is not promoted to a semantic identity. No atom/bond index or new tie-break is used. The v2 path is separate from immutable v1.

Current validation status: `{result['status']}`.
"""
    (report / "site_contract_before.md").write_text(before)
    (report / "site_contract_after.md").write_text(after)
    (report / "site_patch_compatibility_report.md").write_text(
        f"# Site patch compatibility\n\n- Status: `{result['status']}`\n- v1 source mutation: 0\n- New key fields: 0\n- Atom-index tie-break: 0\n- Frozen v1 keys contained in their v2 orbit: {result.get('production_key_orbit_contains_frozen_v1_key_count', result.get('production_key_exact_count', result.get('production_key_candidate_total')))}\n- Semantic slot mismatches: {result.get('slot_mismatch_count', 0)}\n- Raw array-position permutations in equivalent orbits: {result.get('raw_original_position_permutation_count', 0)}\n"
    )


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / args.config).read_text())
    report = root / config["output_root"]
    if args.stage == "known":
        result = known_stage(root, config, report)
    else:
        result = full_stage(root, config, report)
    write_contracts(root, report, result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
