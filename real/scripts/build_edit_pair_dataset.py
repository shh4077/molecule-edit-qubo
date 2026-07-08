#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import itertools
import json
import logging
import math
import random
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Optional

from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, QED, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REAL_DIR = PROJECT_ROOT / "real"
DEFAULT_NORMALIZED = REAL_DIR / "data" / "candidates" / "normalized_edits.jsonl"
DEFAULT_CANDIDATES = REAL_DIR / "data" / "candidates" / "crem_candidates.jsonl"
DEFAULT_CONFIG = REAL_DIR / "configs" / "edit_pair_baseline.json"
DEFAULT_OUTPUT_DIR = REAL_DIR / "data" / "edit_pairs"
DEFAULT_REPORT_DIR = REAL_DIR / "reports"

LOGGER = logging.getLogger("build_edit_pair_dataset")
DESCRIPTOR_KEYS = ["mw", "logp", "qed", "tpsa", "hbd", "hba", "rotatable_bonds"]


@dataclass(frozen=True)
class EditRecord:
    candidate_id: str
    molecule_id: str
    normalized: dict[str, Any]
    candidate: dict[str, Any]


@dataclass(frozen=True)
class StaticConflictResult:
    hard_conflict: bool
    hard_conflict_reasons: list[str]
    soft_overlap: bool
    soft_overlap_reasons: list[str]
    minimum_edit_distance: Optional[int]


@dataclass(frozen=True)
class FragmentSpec:
    mol: Chem.Mol
    inserted_query_indices: list[int]
    dummy_map_to_query_idx: dict[int, int]
    map_num_to_attachment: dict[int, int]
    source_product_atom_map: dict[int, Optional[int]]
    map_method: str


@dataclass(frozen=True)
class ApplyResult:
    status: str
    mol: Optional[Chem.Mol]
    error_type: Optional[str]
    error: Optional[str]
    stage: Optional[str]
    provenance: list[dict[str, Any]]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build unordered edit-pair conflict and double-edit product dataset.")
    parser.add_argument("--normalized-edits", type=Path, default=DEFAULT_NORMALIZED)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--check-edit-order", action="store_true")
    parser.add_argument("--max-pairs-per-molecule", type=int)
    parser.add_argument("--molecule-id", action="append", default=[])
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def resolve_path(path: Path | str) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return candidate.resolve()


def load_json(path: Path) -> dict[str, Any]:
    resolved = resolve_path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Config does not exist: {resolved}")
    with resolved.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Config must be a JSON object: {resolved}")
    return payload


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    resolved = resolve_path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"JSONL file does not exist: {resolved}")
    records: list[dict[str, Any]] = []
    with resolved.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                records.append(json.loads(text))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {resolved}: {exc}") from exc
    return records


def load_and_join_records(normalized_path: Path, candidates_path: Path) -> list[EditRecord]:
    normalized = load_jsonl(normalized_path)
    candidates = load_jsonl(candidates_path)
    candidates_by_id = {str(record.get("candidate_id")): record for record in candidates}
    joined: list[EditRecord] = []
    for record in normalized:
        candidate_id = str(record.get("candidate_id"))
        candidate = candidates_by_id.get(candidate_id)
        if candidate is None:
            LOGGER.warning("Skipping normalized edit without candidate record: %s", candidate_id)
            continue
        molecule_id = str(record.get("input_id") or record.get("molecule_id"))
        joined.append(EditRecord(candidate_id=candidate_id, molecule_id=molecule_id, normalized=record, candidate=candidate))
    joined.sort(key=lambda item: (item.molecule_id, item.candidate_id))
    return joined


def group_edits_by_parent(edits: Iterable[EditRecord]) -> dict[str, list[EditRecord]]:
    grouped: dict[str, list[EditRecord]] = defaultdict(list)
    for edit in edits:
        grouped[edit.molecule_id].append(edit)
    for items in grouped.values():
        items.sort(key=lambda edit: edit.candidate_id)
    return dict(sorted(grouped.items()))


def int_list(value: Any) -> list[int]:
    if value is None:
        return []
    if isinstance(value, list):
        return [int(item) for item in value]
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return []
        if isinstance(parsed, list):
            return [int(item) for item in parsed]
    return []


def normalize_bond_key(record: dict[str, Any]) -> tuple[int, int]:
    return tuple(sorted((int(record["begin_original_atom_index"]), int(record["end_original_atom_index"]))))


def bond_keys_for(edit: EditRecord) -> set[tuple[int, int]]:
    keys: set[tuple[int, int]] = set()
    for item in edit.normalized.get("removed_bonds", []) or []:
        try:
            keys.add(normalize_bond_key(item))
        except Exception:
            continue
    return keys


def mol_from_smiles(smiles: str, label: str) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        raise ValueError(f"Invalid {label} SMILES: {smiles}")
    Chem.SanitizeMol(mol)
    return mol


def parent_mol_for(edit: EditRecord) -> Chem.Mol:
    smiles = str(edit.normalized.get("input_canonical_smiles") or edit.normalized.get("input_smiles"))
    mol = mol_from_smiles(smiles, f"parent {edit.molecule_id}")
    for atom in mol.GetAtoms():
        atom.SetProp("orig_idx", str(atom.GetIdx()))
    return mol


def product_mol_for(edit: EditRecord) -> Chem.Mol:
    smiles = str(edit.candidate.get("product_canonical_smiles") or edit.candidate.get("product_smiles"))
    return mol_from_smiles(smiles, f"product {edit.candidate_id}")


def safe_float(value: Any) -> Optional[float]:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(parsed) or math.isinf(parsed):
        return None
    return parsed


def descriptor_values(mol: Chem.Mol) -> dict[str, Optional[float]]:
    raw = {
        "mw": Descriptors.MolWt(mol),
        "logp": Crippen.MolLogP(mol),
        "qed": QED.qed(mol),
        "tpsa": rdMolDescriptors.CalcTPSA(mol),
        "hbd": rdMolDescriptors.CalcNumHBD(mol),
        "hba": rdMolDescriptors.CalcNumHBA(mol),
        "rotatable_bonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
    }
    return {key: safe_float(value) for key, value in raw.items()}


def calculate_pairwise_interactions(parent: dict[str, Optional[float]], edit_i: dict[str, Optional[float]], edit_j: dict[str, Optional[float]], combined: dict[str, Optional[float]]) -> dict[str, Optional[float]]:
    out: dict[str, Optional[float]] = {}
    for key in DESCRIPTOR_KEYS:
        p, i, j, c = parent.get(key), edit_i.get(key), edit_j.get(key), combined.get(key)
        out[f"parent_{key}"] = p
        out[f"edit_i_{key}"] = i
        out[f"edit_j_{key}"] = j
        out[f"combined_{key}"] = c
        out[f"delta_combined_{key}"] = safe_float(c - p) if p is not None and c is not None else None
        out[f"interaction_{key}"] = safe_float(c - i - j + p) if None not in {p, i, j, c} else None
    return out


def graph_distance_sets(distance_matrix: Any, a: set[int], b: set[int]) -> Optional[int]:
    if not a or not b:
        return None
    return min(int(distance_matrix[i, j]) for i in a for j in b)


def detect_static_conflict(parent_mol: Chem.Mol, edit_i: EditRecord, edit_j: EditRecord, config: dict[str, Any]) -> StaticConflictResult:
    reasons: list[str] = []
    soft: list[str] = []
    key_i = edit_i.normalized.get("edit_site_key")
    key_j = edit_j.normalized.get("edit_site_key")
    if key_i and key_i == key_j:
        reasons.append("same_edit_site")

    removed_i = set(int_list(edit_i.normalized.get("removed_atom_indices")))
    removed_j = set(int_list(edit_j.normalized.get("removed_atom_indices")))
    attach_i = set(int_list(edit_i.normalized.get("attachment_atom_indices")))
    attach_j = set(int_list(edit_j.normalized.get("attachment_atom_indices")))
    affected_i = set(int_list(edit_i.normalized.get("affected_original_atom_indices")))
    affected_j = set(int_list(edit_j.normalized.get("affected_original_atom_indices")))

    if removed_i & removed_j:
        reasons.append("removed_atom_overlap")
    if (attach_i & removed_j) or (attach_j & removed_i):
        reasons.append("attachment_removed_by_other")
    removed_bonds_i = bond_keys_for(edit_i)
    removed_bonds_j = bond_keys_for(edit_j)
    if removed_bonds_i & removed_bonds_j:
        reasons.append("removed_bond_overlap")
    if (attach_i & attach_j) and (removed_bonds_i & removed_bonds_j):
        reasons.append("incompatible_attachment")

    if affected_i & affected_j:
        soft.append("affected_original_atom_overlap")
    distance_matrix = Chem.GetDistanceMatrix(parent_mol)
    min_distance = graph_distance_sets(distance_matrix, affected_i, affected_j)
    threshold = int(config.get("soft_overlap_distance_threshold", 2))
    if min_distance is not None and min_distance <= threshold:
        soft.append(f"minimum_edit_distance_le_{threshold}")
    attachment_distance = graph_distance_sets(distance_matrix, attach_i, attach_j)
    if attachment_distance is not None and attachment_distance <= threshold:
        soft.append(f"attachment_distance_le_{threshold}")
    return StaticConflictResult(bool(reasons), sorted(set(reasons)), bool(soft), sorted(set(soft)), min_distance)


def parse_fragment_mol(fragment: str, label: str) -> Chem.Mol:
    mol = Chem.MolFromSmiles(fragment, sanitize=False)
    if mol is None:
        mol = Chem.MolFromSmarts(fragment)
    if mol is None:
        raise ValueError(f"Could not parse {label} fragment: {fragment}")
    return mol


def dummy_map_positions(mol: Chem.Mol) -> dict[int, int]:
    positions: dict[int, int] = {}
    for atom in mol.GetAtoms():
        map_num = atom.GetAtomMapNum()
        if atom.GetAtomicNum() == 0 and map_num > 0:
            if map_num in positions:
                raise ValueError(f"Duplicate dummy atom map number {map_num}")
            positions[map_num] = atom.GetIdx()
    return positions


def old_fragment_attachment_map(parent_mol: Chem.Mol, edit: EditRecord) -> tuple[dict[int, int], str]:
    old_fragment = edit.normalized.get("old_fragment")
    attachments = int_list(edit.normalized.get("attachment_atom_indices"))
    if not old_fragment:
        if len(attachments) == 1:
            return {1: attachments[0]}, "single_attachment_no_old_fragment"
        raise ValueError("missing old_fragment for multi-attachment edit")
    query = Chem.MolFromSmarts(str(old_fragment)) or Chem.MolFromSmiles(str(old_fragment), sanitize=False)
    if query is None:
        raise ValueError(f"could not parse old_fragment: {old_fragment}")
    dummy_positions = dummy_map_positions(query)
    if not dummy_positions:
        if len(attachments) == 1:
            return {1: attachments[0]}, "single_attachment_no_dummy"
        raise ValueError(f"old_fragment has no mapped dummy atoms: {old_fragment}")
    expected_removed = set(int_list(edit.normalized.get("removed_atom_indices")))
    expected_attach = set(attachments)
    dummy_qidx = set(dummy_positions.values())
    found: list[dict[int, int]] = []
    for match in parent_mol.GetSubstructMatches(query, uniquify=True):
        removed = {int(match[qidx]) for qidx in range(query.GetNumAtoms()) if qidx not in dummy_qidx}
        mapping = {map_num: int(match[qidx]) for map_num, qidx in dummy_positions.items()}
        if removed == expected_removed and set(mapping.values()) == expected_attach:
            found.append(mapping)
    unique = {tuple(sorted(item.items())): item for item in found}
    if len(unique) == 1:
        return next(iter(unique.values())), "old_fragment_substructure"
    if len(unique) > 1:
        raise ValueError(f"ambiguous old_fragment attachment mapping: {len(unique)} matches")
    map_nums = sorted(dummy_positions)
    if len(attachments) == 1 and len(map_nums) == 1:
        return {map_nums[0]: attachments[0]}, "single_attachment_fallback"
    raise ValueError("could not recover old_fragment attachment mapping")


def build_fragment_spec(parent_mol: Chem.Mol, edit: EditRecord) -> FragmentSpec:
    new_fragment = edit.normalized.get("new_fragment")
    if not new_fragment:
        raise ValueError("missing new_fragment")
    frag = parse_fragment_mol(str(new_fragment), "new_fragment")
    dummy_positions = dummy_map_positions(frag)
    map_num_to_attachment, map_method = old_fragment_attachment_map(parent_mol, edit)
    missing_maps = set(dummy_positions) - set(map_num_to_attachment)
    if missing_maps:
        raise ValueError(f"new_fragment dummy maps not present in old fragment mapping: {sorted(missing_maps)}")
    inserted_query_indices = [atom.GetIdx() for atom in frag.GetAtoms() if not (atom.GetAtomicNum() == 0 and atom.GetAtomMapNum() > 0)]
    source_indices = int_list(edit.normalized.get("inserted_atom_indices"))
    source_product_atom_map: dict[int, Optional[int]] = {}
    if len(source_indices) == len(inserted_query_indices):
        for qidx, pidx in zip(inserted_query_indices, source_indices):
            source_product_atom_map[qidx] = int(pidx)
    else:
        for qidx in inserted_query_indices:
            source_product_atom_map[qidx] = None
    return FragmentSpec(frag, inserted_query_indices, dummy_positions, map_num_to_attachment, source_product_atom_map, map_method)


def copy_atom(atom: Chem.Atom) -> Chem.Atom:
    new_atom = Chem.Atom(atom)
    new_atom.SetAtomMapNum(0)
    for prop in list(new_atom.GetPropNames(includePrivate=True, includeComputed=True)):
        try:
            new_atom.ClearProp(prop)
        except Exception:
            pass
    return new_atom


def add_bond_checked(rw: Chem.RWMol, begin: int, end: int, bond: Chem.Bond, stage: str) -> None:
    if begin == end:
        raise ValueError(f"self bond requested at {stage}: {begin}")
    if rw.GetBondBetweenAtoms(begin, end) is not None:
        raise ValueError(f"duplicate bond requested at {stage}: {begin}-{end}")
    rw.AddBond(begin, end, bond.GetBondType())
    added = rw.GetBondBetweenAtoms(begin, end)
    if added is not None:
        added.SetIsAromatic(bool(bond.GetIsAromatic()))
        added.SetStereo(bond.GetStereo())


def current_index_by_orig_idx(rw: Chem.RWMol) -> dict[int, int]:
    mapping: dict[int, int] = {}
    for atom in rw.GetAtoms():
        if atom.HasProp("orig_idx"):
            orig = int(atom.GetProp("orig_idx"))
            if orig in mapping:
                raise ValueError(f"duplicate orig_idx in working graph: {orig}")
            mapping[orig] = atom.GetIdx()
    return mapping


def remove_original_atoms(rw: Chem.RWMol, removed: set[int]) -> None:
    mapping = current_index_by_orig_idx(rw)
    missing = sorted(removed - set(mapping))
    if missing:
        raise ValueError(f"removed original atoms are not present in current graph: {missing}")
    for idx in sorted((mapping[orig] for orig in removed), reverse=True):
        rw.RemoveAtom(int(idx))


def add_fragment_to_graph(rw: Chem.RWMol, parent_mol: Chem.Mol, edit: EditRecord, edit_label: str) -> list[dict[str, Any]]:
    spec = build_fragment_spec(parent_mol, edit)
    orig_to_current = current_index_by_orig_idx(rw)
    query_to_current: dict[int, int] = {}
    provenance: list[dict[str, Any]] = []
    for qidx in spec.inserted_query_indices:
        atom = spec.mol.GetAtomWithIdx(qidx)
        new_atom = copy_atom(atom)
        new_atom.SetProp("source_candidate_id", edit.candidate_id)
        new_atom.SetProp("source_edit_index", edit_label)
        new_atom.SetProp("source_fragment_atom_idx", str(qidx))
        source_product_atom_idx = spec.source_product_atom_map.get(qidx)
        if source_product_atom_idx is not None:
            new_atom.SetProp("source_product_atom_idx", str(source_product_atom_idx))
        current_idx = int(rw.AddAtom(new_atom))
        query_to_current[qidx] = current_idx
        provenance.append({
            "candidate_id": edit.candidate_id,
            "source_edit_index": edit_label,
            "source_fragment_atom_idx": qidx,
            "source_product_atom_idx": source_product_atom_idx,
            "combined_atom_idx": current_idx,
            "symbol": atom.GetSymbol(),
            "fragment_map_method": spec.map_method,
        })
    for bond in spec.mol.GetBonds():
        begin_q = bond.GetBeginAtomIdx()
        end_q = bond.GetEndAtomIdx()
        begin_atom = spec.mol.GetAtomWithIdx(begin_q)
        end_atom = spec.mol.GetAtomWithIdx(end_q)
        begin_is_dummy = begin_atom.GetAtomicNum() == 0 and begin_atom.GetAtomMapNum() > 0
        end_is_dummy = end_atom.GetAtomicNum() == 0 and end_atom.GetAtomMapNum() > 0
        if begin_is_dummy and end_is_dummy:
            begin_current = orig_to_current[spec.map_num_to_attachment[begin_atom.GetAtomMapNum()]]
            end_current = orig_to_current[spec.map_num_to_attachment[end_atom.GetAtomMapNum()]]
        elif begin_is_dummy:
            begin_current = orig_to_current[spec.map_num_to_attachment[begin_atom.GetAtomMapNum()]]
            end_current = query_to_current[end_q]
        elif end_is_dummy:
            begin_current = query_to_current[begin_q]
            end_current = orig_to_current[spec.map_num_to_attachment[end_atom.GetAtomMapNum()]]
        else:
            begin_current = query_to_current[begin_q]
            end_current = query_to_current[end_q]
        add_bond_checked(rw, int(begin_current), int(end_current), bond, f"fragment {edit.candidate_id}")
    return provenance


def apply_edit_set(parent_mol: Chem.Mol, edits: list[EditRecord], edit_labels: list[str]) -> ApplyResult:
    try:
        rw = Chem.RWMol(parent_mol)
        all_removed: set[int] = set()
        for edit in edits:
            all_removed.update(int_list(edit.normalized.get("removed_atom_indices")))
        remove_original_atoms(rw, all_removed)
        provenance: list[dict[str, Any]] = []
        for edit, label in zip(edits, edit_labels):
            provenance.extend(add_fragment_to_graph(rw, parent_mol, edit, label))
        mol = rw.GetMol()
        Chem.SanitizeMol(mol)
        return ApplyResult("success", mol, None, None, None, provenance)
    except Exception as exc:
        message = str(exc)
        if "duplicate bond" in message:
            status, stage = "bond_conflict", "add_bond"
        elif "valence" in message.lower() or "sanitize" in message.lower():
            status, stage = "sanitize_failed", "sanitize"
        elif "mapping" in message.lower() or "attachment" in message.lower() or "orig_idx" in message.lower():
            status, stage = "mapping_failed", "mapping"
        else:
            status, stage = "application_failed", "graph_surgery"
        return ApplyResult(status, None, type(exc).__name__, message, stage, [])


def murcko_scaffold_smiles(mol: Chem.Mol) -> Optional[str]:
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    if scaffold is None or scaffold.GetNumAtoms() == 0:
        return None
    return Chem.MolToSmiles(scaffold, canonical=True, isomericSmiles=True)


def connected_component_count(mol: Chem.Mol) -> int:
    return len(Chem.GetMolFrags(mol, asMols=False, sanitizeFrags=False))


def protected_atoms_preserved(mol: Chem.Mol, protected: Iterable[int]) -> bool:
    existing = {int(atom.GetProp("orig_idx")) for atom in mol.GetAtoms() if atom.HasProp("orig_idx")}
    return set(int(idx) for idx in protected).issubset(existing)


def unsupported_elements(mol: Chem.Mol, allowed: set[str]) -> list[str]:
    return sorted({atom.GetSymbol() for atom in mol.GetAtoms() if atom.GetSymbol() not in allowed})


def validate_combined_product(mol: Chem.Mol, parent_mol: Chem.Mol, edit_i: EditRecord, edit_j: EditRecord, config: dict[str, Any]) -> dict[str, Any]:
    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    parent_canonical = Chem.MolToSmiles(parent_mol, canonical=True, isomericSmiles=True)
    edit_i_canonical = str(edit_i.candidate.get("product_canonical_smiles") or edit_i.candidate.get("product_smiles"))
    edit_j_canonical = str(edit_j.candidate.get("product_canonical_smiles") or edit_j.candidate.get("product_smiles"))
    parent_scaffold = murcko_scaffold_smiles(parent_mol)
    combined_scaffold = murcko_scaffold_smiles(mol)
    protected = set(int_list(edit_i.normalized.get("protected_ids"))).union(int_list(edit_j.normalized.get("protected_ids")))
    allowed = set(config.get("allowed_elements", []))
    disallowed = unsupported_elements(mol, allowed) if allowed else []
    component_count = connected_component_count(mol)
    protected_ok = protected_atoms_preserved(mol, protected)
    return {
        "combined_product_smiles": canonical,
        "combined_product_canonical_smiles": canonical,
        "combined_product_valid": True,
        "connected_component_count": component_count,
        "protected_original_atoms_preserved": protected_ok,
        "murcko_scaffold_identical": parent_scaffold == combined_scaffold,
        "parent_murcko_scaffold": parent_scaffold,
        "combined_murcko_scaffold": combined_scaffold,
        "same_as_parent": canonical == parent_canonical,
        "same_as_edit_i_product": canonical == edit_i_canonical,
        "same_as_edit_j_product": canonical == edit_j_canonical,
        "unsupported_elements": disallowed,
    }


def order_check(parent_mol: Chem.Mol, edit_i: EditRecord, edit_j: EditRecord) -> dict[str, Any]:
    ij = apply_edit_set(parent_mol, [edit_i, edit_j], ["i", "j"])
    ji = apply_edit_set(parent_mol, [edit_j, edit_i], ["j", "i"])
    ij_smiles = Chem.MolToSmiles(ij.mol, canonical=True, isomericSmiles=True) if ij.mol is not None else None
    ji_smiles = Chem.MolToSmiles(ji.mol, canonical=True, isomericSmiles=True) if ji.mol is not None else None
    if ij.mol is not None and ji.mol is not None:
        status = "both_orders_same" if ij_smiles == ji_smiles else "both_orders_different"
    elif ij.mol is not None:
        status = "only_ij_valid"
    elif ji.mol is not None:
        status = "only_ji_valid"
    else:
        status = "both_orders_failed"
    return {"order_check_status": status, "ij_smiles": ij_smiles, "ji_smiles": ji_smiles, "order_independent": status == "both_orders_same"}


def process_edit_pair(edit_i: EditRecord, edit_j: EditRecord, parent_mol: Chem.Mol, config: dict[str, Any]) -> dict[str, Any]:
    static = detect_static_conflict(parent_mol, edit_i, edit_j, config)
    base: dict[str, Any] = {
        "molecule_id": edit_i.molecule_id,
        "candidate_i": edit_i.candidate_id,
        "candidate_j": edit_j.candidate_id,
        "hard_conflict": static.hard_conflict,
        "hard_conflict_reasons": static.hard_conflict_reasons,
        "soft_overlap": static.soft_overlap,
        "soft_overlap_reasons": static.soft_overlap_reasons,
        "minimum_edit_distance": static.minimum_edit_distance,
        "edit_i_site_key": edit_i.normalized.get("edit_site_key"),
        "edit_j_site_key": edit_j.normalized.get("edit_site_key"),
        "edit_i_removed_atom_indices": int_list(edit_i.normalized.get("removed_atom_indices")),
        "edit_j_removed_atom_indices": int_list(edit_j.normalized.get("removed_atom_indices")),
        "edit_i_attachment_atom_indices": int_list(edit_i.normalized.get("attachment_atom_indices")),
        "edit_j_attachment_atom_indices": int_list(edit_j.normalized.get("attachment_atom_indices")),
    }
    if static.hard_conflict:
        return {**base, "pair_application_status": "hard_conflict", "pair_application_error_type": None, "pair_application_error": None, "pair_application_stage": None, "combined_product_smiles": None, "combined_product_canonical_smiles": None, "combined_product_valid": False, "order_check_status": "not_checked", "ij_smiles": None, "ji_smiles": None, "order_independent": None}

    apply = apply_edit_set(parent_mol, [edit_i, edit_j], ["i", "j"])
    if apply.mol is None:
        return {**base, "pair_application_status": apply.status, "pair_application_error_type": apply.error_type, "pair_application_error": apply.error, "pair_application_stage": apply.stage, "combined_product_smiles": None, "combined_product_canonical_smiles": None, "combined_product_valid": False, "order_check_status": "not_checked", "ij_smiles": None, "ji_smiles": None, "order_independent": None}

    validation = validate_combined_product(apply.mol, parent_mol, edit_i, edit_j, config)
    status, error_type, error, stage = "success", None, None, None
    if config.get("require_single_component", True) and validation["connected_component_count"] != 1:
        status, error_type, error, stage = "disconnected_product", "DisconnectedProduct", f"connected_component_count={validation['connected_component_count']}", "validation"
    elif config.get("require_protected_atoms", True) and not validation["protected_original_atoms_preserved"]:
        status, error_type, error, stage = "protected_atom_missing", "ProtectedAtomMissing", "not all protected original atoms were retained", "validation"
    elif validation["unsupported_elements"]:
        status, error_type, error, stage = "unsupported_element", "UnsupportedElement", f"unsupported elements: {validation['unsupported_elements']}", "validation"

    descriptors: dict[str, Optional[float]] = {}
    if status == "success" and config.get("calculate_descriptors", True):
        descriptors = calculate_pairwise_interactions(
            descriptor_values(parent_mol),
            descriptor_values(product_mol_for(edit_i)),
            descriptor_values(product_mol_for(edit_j)),
            descriptor_values(apply.mol),
        )
    order = order_check(parent_mol, edit_i, edit_j) if bool(config.get("check_edit_order", False)) and status == "success" else {"order_check_status": "not_checked", "ij_smiles": None, "ji_smiles": None, "order_independent": None}
    return {**base, **validation, **descriptors, **order, "pair_application_status": status, "pair_application_error_type": error_type, "pair_application_error": error, "pair_application_stage": stage, "combined_atom_provenance": apply.provenance}


def csv_value(value: Any) -> Any:
    if isinstance(value, (list, dict)):
        return json.dumps(value, sort_keys=True)
    return value


def write_jsonl_record(handle: Any, record: dict[str, Any]) -> None:
    handle.write(json.dumps(record, sort_keys=True) + "\n")


def descriptor_stats(records: list[dict[str, Any]]) -> dict[str, dict[str, Optional[float]]]:
    stats: dict[str, dict[str, Optional[float]]] = {}
    for key in DESCRIPTOR_KEYS:
        values = [safe_float(record.get(f"interaction_{key}")) for record in records if record.get("pair_application_status") == "success"]
        clean = [value for value in values if value is not None]
        stats[f"interaction_{key}"] = {"count": len(clean), "min": min(clean) if clean else None, "max": max(clean) if clean else None, "mean": mean(clean) if clean else None}
    return stats


def build_summary(records: list[dict[str, Any]], grouped: dict[str, list[EditRecord]], elapsed_sec: float) -> dict[str, Any]:
    status_counts = Counter(str(record.get("pair_application_status")) for record in records)
    reason_counts: Counter[str] = Counter()
    for record in records:
        for reason in record.get("hard_conflict_reasons", []) or []:
            reason_counts[str(reason)] += 1
    order_counts = Counter(str(record.get("order_check_status")) for record in records)
    by_molecule_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_molecule_records[str(record.get("molecule_id"))].append(record)
    molecule_summary: dict[str, dict[str, Any]] = {}
    for molecule_id, edits in grouped.items():
        mol_records = by_molecule_records.get(molecule_id, [])
        pair_count = len(mol_records)
        hard = sum(1 for record in mol_records if record.get("hard_conflict"))
        success = sum(1 for record in mol_records if record.get("pair_application_status") == "success")
        molecule_summary[molecule_id] = {
            "edit_count": len(edits),
            "unordered_pair_count": pair_count,
            "hard_conflict_count": hard,
            "non_conflict_pair_count": pair_count - hard,
            "successful_double_edit_count": success,
            "failed_double_edit_count": sum(1 for record in mol_records if (not record.get("hard_conflict")) and record.get("pair_application_status") != "success"),
            "valid_pair_count": success,
        }
    hard_conflict_count = sum(1 for record in records if record.get("hard_conflict"))
    success_count = sum(1 for record in records if record.get("pair_application_status") == "success")
    failed_count = sum(1 for record in records if (not record.get("hard_conflict")) and record.get("pair_application_status") != "success")
    return {
        "total_molecules": len(grouped),
        "total_edits": sum(len(items) for items in grouped.values()),
        "total_unordered_pairs": len(records),
        "hard_conflict_count": hard_conflict_count,
        "non_conflict_pair_count": len(records) - hard_conflict_count,
        "successful_double_edit_count": success_count,
        "failed_double_edit_count": failed_count,
        "status_counts": dict(status_counts),
        "conflict_reason_counts": dict(reason_counts),
        "order_check_status_counts": dict(order_counts),
        "order_dependent_count": sum(1 for record in records if record.get("order_check_status") == "both_orders_different"),
        "molecule_summary": molecule_summary,
        "zero_valid_pair_molecules": [mol_id for mol_id, row in molecule_summary.items() if row["valid_pair_count"] == 0],
        "descriptor_interaction_stats": descriptor_stats(records),
        "interaction_qed_examples": [{"molecule_id": r.get("molecule_id"), "candidate_i": r.get("candidate_i"), "candidate_j": r.get("candidate_j"), "interaction_qed": r.get("interaction_qed")} for r in records if r.get("pair_application_status") == "success" and r.get("interaction_qed") is not None][:10],
        "double_edit_product_examples": [{"molecule_id": r.get("molecule_id"), "candidate_i": r.get("candidate_i"), "candidate_j": r.get("candidate_j"), "combined_product_smiles": r.get("combined_product_smiles")} for r in records if r.get("pair_application_status") == "success"][:10],
        "elapsed_seconds": elapsed_sec,
    }


def write_outputs(output_dir: Path, report_dir: Path, records: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    conflict_columns = ["molecule_id", "candidate_i", "candidate_j", "hard_conflict", "hard_conflict_reasons", "soft_overlap", "pair_application_status", "combined_product_smiles", "interaction_qed", "interaction_logp", "interaction_tpsa"]
    valid_columns = ["molecule_id", "candidate_i", "candidate_j", "combined_product_smiles", "combined_product_canonical_smiles", "interaction_qed", "interaction_logp", "interaction_tpsa", "minimum_edit_distance", "order_check_status"]
    with (output_dir / "edit_pairs.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            write_jsonl_record(handle, record)
    with (output_dir / "conflict_edges.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=conflict_columns)
        writer.writeheader()
        for record in records:
            writer.writerow({key: csv_value(record.get(key)) for key in conflict_columns})
    with (output_dir / "valid_pair_products.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=valid_columns)
        writer.writeheader()
        for record in records:
            if record.get("pair_application_status") == "success":
                writer.writerow({key: csv_value(record.get(key)) for key in valid_columns})
    with (report_dir / "edit_pair_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    summary_columns = ["molecule_id", "edit_count", "unordered_pair_count", "hard_conflict_count", "non_conflict_pair_count", "successful_double_edit_count", "failed_double_edit_count", "valid_pair_count"]
    with (report_dir / "edit_pair_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_columns)
        writer.writeheader()
        for molecule_id, row in summary["molecule_summary"].items():
            writer.writerow({"molecule_id": molecule_id, **{key: row.get(key) for key in summary_columns if key != "molecule_id"}})


def select_pairs(edits: list[EditRecord], max_pairs: Optional[int], seed: int) -> list[tuple[EditRecord, EditRecord]]:
    pairs = list(itertools.combinations(edits, 2))
    if max_pairs is not None and len(pairs) > max_pairs:
        rng = random.Random(seed)
        indices = sorted(rng.sample(range(len(pairs)), max_pairs))
        return [pairs[idx] for idx in indices]
    return pairs


def apply_cli_overrides(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    merged = dict(config)
    if args.check_edit_order:
        merged["check_edit_order"] = True
    if args.max_pairs_per_molecule is not None:
        merged["max_pairs_per_molecule"] = args.max_pairs_per_molecule
    return merged


def main() -> int:
    args = build_parser().parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(levelname)s: %(message)s")
    start = time.perf_counter()
    try:
        config = apply_cli_overrides(load_json(args.config), args)
        edits = load_and_join_records(args.normalized_edits, args.candidates)
        if args.molecule_id:
            allowed_ids = set(args.molecule_id)
            edits = [edit for edit in edits if edit.molecule_id in allowed_ids]
        grouped = group_edits_by_parent(edits)
        LOGGER.info("Loaded %s edits across %s molecule(s)", len(edits), len(grouped))
        records: list[dict[str, Any]] = []
        max_pairs = config.get("max_pairs_per_molecule")
        max_pairs_int = int(max_pairs) if max_pairs is not None else None
        seed = int(config.get("seed", 42))
        for molecule_id, mol_edits in grouped.items():
            parent_mol = parent_mol_for(mol_edits[0])
            pairs = select_pairs(mol_edits, max_pairs_int, seed)
            LOGGER.info("%s: processing %s edits -> %s unordered pairs", molecule_id, len(mol_edits), len(pairs))
            for edit_i, edit_j in pairs:
                try:
                    records.append(process_edit_pair(edit_i, edit_j, parent_mol, config))
                except Exception as exc:
                    LOGGER.exception("Unexpected failure for pair %s/%s", edit_i.candidate_id, edit_j.candidate_id)
                    records.append({"molecule_id": molecule_id, "candidate_i": edit_i.candidate_id, "candidate_j": edit_j.candidate_id, "hard_conflict": False, "hard_conflict_reasons": [], "soft_overlap": None, "soft_overlap_reasons": [], "minimum_edit_distance": None, "pair_application_status": "application_failed", "pair_application_error_type": type(exc).__name__, "pair_application_error": str(exc), "pair_application_stage": "unexpected", "combined_product_smiles": None, "combined_product_canonical_smiles": None, "combined_product_valid": False, "order_check_status": "not_checked", "ij_smiles": None, "ji_smiles": None, "order_independent": None})
        elapsed = time.perf_counter() - start
        summary = build_summary(records, grouped, elapsed)
        write_outputs(resolve_path(args.output_dir), resolve_path(args.report_dir), records, summary)
    except Exception as exc:
        LOGGER.error("Failed to build edit pair dataset: %s", exc)
        return 1
    LOGGER.info("Finished %s pairs in %.2f sec", len(records), summary["elapsed_seconds"])
    LOGGER.info("Status counts: %s", summary["status_counts"])
    LOGGER.info("Hard conflict reasons: %s", summary["conflict_reason_counts"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
