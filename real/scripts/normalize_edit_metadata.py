#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

from rdkit import Chem
from rdkit.Chem import rdFMCS

try:
    from crem.crem import mutate_mol
except Exception as exc:  # pragma: no cover - runtime environment guard
    raise SystemExit(f"Failed to import CReM. Activate the molgen environment first. Details: {exc}") from exc

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REAL_DIR = PROJECT_ROOT / "real"
DEFAULT_CONFIG = REAL_DIR / "configs" / "crem_baseline.json"
DEFAULT_INPUT_JSONL = REAL_DIR / "data" / "candidates" / "crem_candidates.jsonl"
DEFAULT_OUTPUT_JSONL = REAL_DIR / "data" / "candidates" / "normalized_edits.jsonl"
DEFAULT_SUMMARY_JSON = REAL_DIR / "reports" / "edit_metadata_summary.json"

LOGGER = logging.getLogger("normalize_edit_metadata")

STATUS_SUCCESS = "success"
STATUS_AMBIGUOUS = "ambiguous"
STATUS_FAILED = "failed"


@dataclass(frozen=True)
class OldFragmentMatch:
    attachment_atom_indices: list[int]
    removed_atom_indices: list[int]
    map_num_to_attachment: dict[int, int]


@dataclass(frozen=True)
class RerunProduct:
    product_mol: Chem.Mol
    product_canonical_smiles: str
    reaction: Optional[str]
    fragment_frequency: Optional[int]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Normalize CReM candidate metadata into explicit edit primitives in original graph atom indices."
        )
    )
    parser.add_argument("--input-jsonl", type=Path, default=DEFAULT_INPUT_JSONL, help="CReM candidate JSONL input.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="CReM baseline JSON config.")
    parser.add_argument("--output-jsonl", type=Path, default=DEFAULT_OUTPUT_JSONL, help="Normalized edit JSONL output.")
    parser.add_argument("--summary-json", type=Path, default=DEFAULT_SUMMARY_JSON, help="Summary JSON output.")
    parser.add_argument("--no-rerun-crem", action="store_true", help="Disable CReM rerun atom-property recovery.")
    parser.add_argument("--mcs-timeout", type=int, default=5, help="RDKit MCS fallback timeout in seconds.")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"], help="Logging level.")
    return parser


def resolve_path(path: Path | str) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return candidate.resolve()


def load_config(path: Path) -> dict[str, Any]:
    resolved = resolve_path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Config file does not exist: {resolved}")
    with resolved.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Config must be a JSON object: {resolved}")
    if "db_path" in payload:
        payload["db_path"] = str(resolve_path(payload["db_path"]))
    return payload


def load_candidates(path: Path) -> list[dict[str, Any]]:
    resolved = resolve_path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Candidate JSONL does not exist: {resolved}")
    records: list[dict[str, Any]] = []
    with resolved.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {resolved}: {exc}") from exc
            records.append(record)
    return records


def mol_from_smiles(smiles: str, label: str) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        raise ValueError(f"Invalid {label} SMILES: {smiles}")
    Chem.SanitizeMol(mol)
    return mol


def split_reaction(reaction: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    if not reaction:
        return None, None
    if ">>" not in reaction:
        raise ValueError(f"CReM reaction is missing '>>': {reaction}")
    old_fragment, new_fragment = reaction.split(">>", 1)
    if not old_fragment or not new_fragment:
        raise ValueError(f"CReM reaction has an empty side: {reaction}")
    return old_fragment, new_fragment


def parse_template(fragment: str, label: str) -> Chem.Mol:
    query = Chem.MolFromSmarts(fragment)
    if query is None:
        query = Chem.MolFromSmiles(fragment, sanitize=False)
    if query is None:
        raise ValueError(f"Could not parse {label} fragment as SMARTS/SMILES: {fragment}")
    return query


def dummy_atom_map_positions(query: Chem.Mol) -> dict[int, int]:
    positions: dict[int, int] = {}
    for atom in query.GetAtoms():
        map_num = atom.GetAtomMapNum()
        if atom.GetAtomicNum() == 0 and map_num > 0:
            if map_num in positions:
                raise ValueError(f"Duplicate mapped dummy atom number in fragment: {map_num}")
            positions[map_num] = atom.GetIdx()
    return positions


def bond_record_from_mol(mol: Chem.Mol, begin_idx: int, end_idx: int) -> dict[str, Any]:
    bond = mol.GetBondBetweenAtoms(int(begin_idx), int(end_idx))
    return {
        "begin_original_atom_index": int(begin_idx),
        "end_original_atom_index": int(end_idx),
        "bond_type": str(bond.GetBondType()) if bond is not None else None,
        "is_aromatic": bool(bond.GetIsAromatic()) if bond is not None else None,
    }


def removed_bonds_for(input_mol: Chem.Mol, removed: Iterable[int], attachments: Iterable[int]) -> list[dict[str, Any]]:
    removed_set = set(int(idx) for idx in removed)
    attachment_set = set(int(idx) for idx in attachments)
    records: list[dict[str, Any]] = []
    for bond in input_mol.GetBonds():
        begin = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()
        if begin in removed_set or end in removed_set:
            if begin in removed_set or end in removed_set or begin in attachment_set or end in attachment_set:
                records.append(
                    {
                        "begin_original_atom_index": begin,
                        "end_original_atom_index": end,
                        "bond_type": str(bond.GetBondType()),
                        "is_aromatic": bool(bond.GetIsAromatic()),
                    }
                )
    return records


def edit_site_key(attachments: Iterable[int], removed: Iterable[int], old_fragment: Optional[str]) -> str:
    attachment_text = ",".join(str(idx) for idx in sorted(set(int(x) for x in attachments)))
    removed_text = ",".join(str(idx) for idx in sorted(set(int(x) for x in removed)))
    return f"att={attachment_text}|removed={removed_text}|old={old_fragment or ''}"


def normalize_old_fragment_matches(
    input_mol: Chem.Mol,
    old_fragment: str,
    protected_ids: list[int],
) -> tuple[Optional[OldFragmentMatch], str, Optional[str], list[dict[str, Any]]]:
    query = parse_template(old_fragment, "old")
    map_positions = dummy_atom_map_positions(query)
    if not map_positions:
        return None, STATUS_FAILED, "old fragment has no mapped dummy attachment atom", []

    raw_matches = input_mol.GetSubstructMatches(query, uniquify=True)
    if not raw_matches:
        return None, STATUS_FAILED, "old fragment did not match input molecule", []

    protected = set(int(idx) for idx in protected_ids)
    unique: dict[tuple[tuple[int, ...], tuple[int, ...], tuple[tuple[int, int], ...]], OldFragmentMatch] = {}
    filtered_out = 0
    debug_matches: list[dict[str, Any]] = []

    dummy_query_indices = set(map_positions.values())
    for match in raw_matches:
        map_num_to_attachment = {map_num: int(match[qidx]) for map_num, qidx in map_positions.items()}
        attachments = [map_num_to_attachment[map_num] for map_num in sorted(map_num_to_attachment)]
        removed = sorted(int(match[qidx]) for qidx in range(query.GetNumAtoms()) if qidx not in dummy_query_indices)
        debug_item = {
            "attachment_atom_indices": attachments,
            "removed_atom_indices": removed,
            "map_num_to_attachment": map_num_to_attachment,
        }
        debug_matches.append(debug_item)
        if protected and set(removed).intersection(protected):
            filtered_out += 1
            continue
        key = (tuple(attachments), tuple(removed), tuple(sorted(map_num_to_attachment.items())))
        unique[key] = OldFragmentMatch(
            attachment_atom_indices=attachments,
            removed_atom_indices=removed,
            map_num_to_attachment=map_num_to_attachment,
        )

    if len(unique) == 1:
        return next(iter(unique.values())), STATUS_SUCCESS, None, debug_matches
    if len(unique) > 1:
        return None, STATUS_AMBIGUOUS, f"old fragment matched {len(unique)} distinct unprotected edit sites", debug_matches

    if filtered_out:
        return None, STATUS_AMBIGUOUS, "all old-fragment matches removed protected atoms", debug_matches
    return None, STATUS_FAILED, "old fragment match normalization failed", debug_matches


def endpoint_from_product_atom(product_mol: Chem.Mol, atom_idx: int, inserted: set[int]) -> dict[str, Any]:
    atom = product_mol.GetAtomWithIdx(int(atom_idx))
    record: dict[str, Any] = {
        "product_atom_index": int(atom_idx),
        "symbol": atom.GetSymbol(),
    }
    if int(atom_idx) in inserted:
        record["role"] = "inserted"
        record["original_atom_index"] = None
    elif atom.HasProp("orig_idx"):
        record["role"] = "retained"
        record["original_atom_index"] = int(atom.GetProp("orig_idx"))
    else:
        record["role"] = "unknown"
        record["original_atom_index"] = None
    return record


def added_bonds_from_product(product_mol: Chem.Mol, inserted_atom_indices: list[int]) -> list[dict[str, Any]]:
    inserted = set(int(idx) for idx in inserted_atom_indices)
    records: list[dict[str, Any]] = []
    for bond in product_mol.GetBonds():
        begin = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()
        if begin not in inserted and end not in inserted:
            continue
        records.append(
            {
                "begin": endpoint_from_product_atom(product_mol, begin, inserted),
                "end": endpoint_from_product_atom(product_mol, end, inserted),
                "bond_type": str(bond.GetBondType()),
                "is_aromatic": bool(bond.GetIsAromatic()),
                "source": "product_mol_with_crem_atom_props",
            }
        )
    return records


def added_bonds_from_new_fragment_template(
    new_fragment: Optional[str],
    map_num_to_attachment: dict[int, int],
) -> list[dict[str, Any]]:
    if not new_fragment:
        return []
    query = parse_template(new_fragment, "new")
    inserted_template_indices = {
        atom.GetIdx()
        for atom in query.GetAtoms()
        if not (atom.GetAtomicNum() == 0 and atom.GetAtomMapNum() > 0)
    }

    def endpoint(atom_idx: int) -> dict[str, Any]:
        atom = query.GetAtomWithIdx(int(atom_idx))
        map_num = atom.GetAtomMapNum()
        if atom.GetAtomicNum() == 0 and map_num > 0:
            return {
                "role": "attachment",
                "attachment_map_num": int(map_num),
                "original_atom_index": map_num_to_attachment.get(int(map_num)),
                "new_fragment_atom_index": int(atom_idx),
                "symbol": "*",
            }
        return {
            "role": "inserted_template_atom",
            "new_fragment_atom_index": int(atom_idx),
            "symbol": atom.GetSymbol(),
            "original_atom_index": None,
            "product_atom_index": None,
        }

    records: list[dict[str, Any]] = []
    for bond in query.GetBonds():
        begin = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()
        if begin not in inserted_template_indices and end not in inserted_template_indices:
            continue
        records.append(
            {
                "begin": endpoint(begin),
                "end": endpoint(end),
                "bond_type": str(bond.GetBondType()),
                "is_aromatic": bool(bond.GetIsAromatic()),
                "source": "new_fragment_template",
            }
        )
    return records


def recover_from_rerun_product(
    input_mol: Chem.Mol,
    product_mol: Chem.Mol,
    old_fragment: Optional[str],
) -> dict[str, Any]:
    retained_original: set[int] = set()
    inserted_product = sorted(atom.GetIdx() for atom in product_mol.GetAtoms() if atom.HasProp("__crem"))
    for atom in product_mol.GetAtoms():
        if atom.HasProp("orig_idx"):
            retained_original.add(int(atom.GetProp("orig_idx")))

    if not retained_original:
        raise ValueError("rerun product Mol does not contain retained orig_idx atom properties")
    if not inserted_product:
        raise ValueError("rerun product Mol does not contain __crem inserted atom properties")

    inserted_set = set(inserted_product)
    attachments: set[int] = set()
    for idx in inserted_product:
        atom = product_mol.GetAtomWithIdx(idx)
        for neighbor in atom.GetNeighbors():
            nbr_idx = neighbor.GetIdx()
            if nbr_idx in inserted_set:
                continue
            if neighbor.HasProp("orig_idx"):
                attachments.add(int(neighbor.GetProp("orig_idx")))

    all_original = set(range(input_mol.GetNumAtoms()))
    removed = sorted(all_original - retained_original)
    attachment_list = sorted(attachments)
    if not removed:
        raise ValueError("rerun atom-property recovery found no removed original atoms")
    if not attachment_list:
        raise ValueError("rerun atom-property recovery found no attachment original atoms")

    return {
        "attachment_atom_indices": attachment_list,
        "removed_atom_indices": removed,
        "inserted_atom_indices": inserted_product,
        "affected_original_atom_indices": sorted(set(removed).union(attachment_list)),
        "removed_bonds": removed_bonds_for(input_mol, removed, attachment_list),
        "added_bonds": added_bonds_from_product(product_mol, inserted_product),
        "edit_site_key": edit_site_key(attachment_list, removed, old_fragment),
        "metadata_recovery_method": "crem_rerun_atom_props",
    }


def recover_from_reaction_substructure(
    input_mol: Chem.Mol,
    record: dict[str, Any],
    old_fragment: Optional[str],
    new_fragment: Optional[str],
) -> tuple[dict[str, Any], str, Optional[str], list[dict[str, Any]]]:
    if old_fragment is None:
        return {}, STATUS_FAILED, "candidate has no CReM reaction string", []
    match, status, error, debug_matches = normalize_old_fragment_matches(
        input_mol=input_mol,
        old_fragment=old_fragment,
        protected_ids=[int(idx) for idx in record.get("protected_ids", [])],
    )
    if status != STATUS_SUCCESS or match is None:
        return {}, status, error, debug_matches

    inserted = [int(idx) for idx in record.get("inserted_atom_indices", [])]
    attachments = match.attachment_atom_indices
    removed = match.removed_atom_indices
    recovered = {
        "attachment_atom_indices": attachments,
        "removed_atom_indices": removed,
        "inserted_atom_indices": inserted,
        "affected_original_atom_indices": sorted(set(removed).union(attachments)),
        "removed_bonds": removed_bonds_for(input_mol, removed, attachments),
        "added_bonds": added_bonds_from_new_fragment_template(new_fragment, match.map_num_to_attachment),
        "edit_site_key": edit_site_key(attachments, removed, old_fragment),
        "metadata_recovery_method": "reaction_substructure",
        "map_num_to_attachment": match.map_num_to_attachment,
    }
    return recovered, STATUS_SUCCESS, None, debug_matches


def recover_from_mcs(
    input_mol: Chem.Mol,
    record: dict[str, Any],
    old_fragment: Optional[str],
    timeout: int,
) -> tuple[dict[str, Any], str, Optional[str]]:
    product_smiles = record.get("product_canonical_smiles") or record.get("product_smiles")
    if not product_smiles:
        return {}, STATUS_FAILED, "MCS fallback has no product SMILES"
    product_mol = mol_from_smiles(str(product_smiles), "product")
    result = rdFMCS.FindMCS(
        [input_mol, product_mol],
        timeout=int(timeout),
        ringMatchesRingOnly=True,
        completeRingsOnly=True,
    )
    if result.canceled or not result.smartsString:
        return {}, STATUS_FAILED, "MCS fallback failed or timed out"
    query = Chem.MolFromSmarts(result.smartsString)
    if query is None:
        return {}, STATUS_FAILED, "MCS fallback produced unparsable SMARTS"
    input_matches = input_mol.GetSubstructMatches(query, uniquify=True)
    product_matches = product_mol.GetSubstructMatches(query, uniquify=True)
    if len(input_matches) != 1 or len(product_matches) != 1:
        return {}, STATUS_AMBIGUOUS, f"MCS fallback produced {len(input_matches)} input and {len(product_matches)} product matches"
    retained = set(int(idx) for idx in input_matches[0])
    removed = sorted(set(range(input_mol.GetNumAtoms())) - retained)
    attachments = sorted(
        {
            nbr.GetIdx()
            for idx in removed
            for nbr in input_mol.GetAtomWithIdx(idx).GetNeighbors()
            if nbr.GetIdx() not in removed
        }
    )
    if not removed or not attachments:
        return {}, STATUS_FAILED, "MCS fallback did not identify removed atoms and attachments"
    recovered = {
        "attachment_atom_indices": attachments,
        "removed_atom_indices": removed,
        "inserted_atom_indices": [int(idx) for idx in record.get("inserted_atom_indices", [])],
        "affected_original_atom_indices": sorted(set(removed).union(attachments)),
        "removed_bonds": removed_bonds_for(input_mol, removed, attachments),
        "added_bonds": [],
        "edit_site_key": edit_site_key(attachments, removed, old_fragment),
        "metadata_recovery_method": "mcs_fallback",
    }
    return recovered, STATUS_SUCCESS, None


def mutate_kwargs(config: dict[str, Any], db_path: Path, protected_ids: list[int]) -> dict[str, Any]:
    return {
        "db_name": str(db_path),
        "radius": int(config.get("radius", 3)),
        "min_size": int(config.get("min_size", 0)),
        "max_size": int(config.get("max_size", 10)),
        "min_rel_size": int(config.get("min_rel_size", 0)),
        "max_rel_size": int(config.get("max_rel_size", 1)),
        "min_inc": int(config.get("min_inc", -2)),
        "max_inc": int(config.get("max_inc", 2)),
        "max_replacements": int(config.get("max_replacements", 200)),
        "replace_cycles": str(config.get("replace_cycles", "no")),
        "protected_ids": protected_ids if bool(config.get("scaffold_protection", True)) else None,
        "symmetry_fixes": bool(config.get("symmetry_fixes", False)),
        "min_freq": int(config.get("min_freq", 10)),
        "return_rxn": True,
        "return_rxn_freq": True,
        "return_mol": True,
        "ncores": int(config.get("ncores", 1)),
        "seed": int(config.get("seed", 42)),
    }


def extract_rerun_item(item: Any) -> RerunProduct:
    values = list(item) if isinstance(item, (list, tuple)) else [item]
    product_smiles: Optional[str] = None
    reaction: Optional[str] = None
    frequency: Optional[int] = None
    product_mol: Optional[Chem.Mol] = None
    for value in values:
        if hasattr(value, "GetAtoms"):
            product_mol = value
        elif isinstance(value, int):
            frequency = value
        elif isinstance(value, str):
            if product_smiles is None:
                product_smiles = value
            else:
                reaction = value
    if product_mol is None:
        raise ValueError(f"rerun CReM item has no product Mol: {item!r}")
    Chem.SanitizeMol(product_mol)
    canonical = Chem.MolToSmiles(product_mol, canonical=True)
    return RerunProduct(
        product_mol=product_mol,
        product_canonical_smiles=canonical,
        reaction=reaction,
        fragment_frequency=frequency,
    )


def rerun_lookup_key(input_id: str, product_canonical: Any, reaction: Any, frequency: Any) -> tuple[str, str, str, Optional[int]]:
    freq: Optional[int]
    try:
        freq = int(frequency) if frequency is not None else None
    except (TypeError, ValueError):
        freq = None
    return (str(input_id), str(product_canonical), str(reaction or ""), freq)


def build_rerun_product_index(
    candidates: list[dict[str, Any]],
    config: dict[str, Any],
) -> dict[tuple[str, str, str, Optional[int]], list[Chem.Mol]]:
    db_path = Path(str(config["db_path"])).expanduser().resolve()
    if not db_path.exists():
        raise FileNotFoundError(f"CReM DB does not exist: {db_path}")

    by_input: dict[str, dict[str, Any]] = {}
    for record in candidates:
        input_id = str(record.get("input_id"))
        by_input.setdefault(input_id, record)

    index: dict[tuple[str, str, str, Optional[int]], list[Chem.Mol]] = defaultdict(list)
    for input_id, record in by_input.items():
        smiles = str(record.get("input_canonical_smiles") or record.get("input_smiles"))
        input_mol = mol_from_smiles(smiles, f"input {input_id}")
        for atom in input_mol.GetAtoms():
            atom.SetProp("orig_idx", str(atom.GetIdx()))
        protected_ids = [int(idx) for idx in record.get("protected_ids", [])]
        kwargs = mutate_kwargs(config, db_path, protected_ids)
        LOGGER.info("Rerunning CReM for atom-property recovery: %s", input_id)
        try:
            for item in mutate_mol(input_mol, **kwargs):
                product = extract_rerun_item(item)
                key = rerun_lookup_key(
                    input_id,
                    product.product_canonical_smiles,
                    product.reaction,
                    product.fragment_frequency,
                )
                index[key].append(product.product_mol)
        except Exception as exc:
            LOGGER.warning("CReM rerun failed for %s; fallback matching will be used. Error: %s", input_id, exc)
    return index


def recover_one_record(
    record: dict[str, Any],
    rerun_index: dict[tuple[str, str, str, Optional[int]], list[Chem.Mol]],
    mcs_timeout: int,
) -> dict[str, Any]:
    input_id = str(record.get("input_id"))
    input_smiles = str(record.get("input_canonical_smiles") or record.get("input_smiles"))
    input_mol = mol_from_smiles(input_smiles, f"input {input_id}")
    old_fragment: Optional[str]
    new_fragment: Optional[str]
    try:
        old_fragment, new_fragment = split_reaction(record.get("reaction"))
    except Exception as exc:
        old_fragment, new_fragment = None, None
        reaction_parse_error = str(exc)
    else:
        reaction_parse_error = None

    base: dict[str, Any] = {
        "input_id": record.get("input_id"),
        "candidate_id": record.get("candidate_id"),
        "input_smiles": record.get("input_smiles"),
        "input_canonical_smiles": record.get("input_canonical_smiles"),
        "product_smiles": record.get("product_smiles"),
        "product_canonical_smiles": record.get("product_canonical_smiles"),
        "reaction": record.get("reaction"),
        "fragment_frequency": record.get("fragment_frequency"),
        "old_fragment": old_fragment,
        "new_fragment": new_fragment,
        "protected_ids": record.get("protected_ids", []),
        "source_database": record.get("source_database"),
        "radius": record.get("radius"),
        "min_freq": record.get("min_freq"),
        "original_inserted_atom_indices_from_candidate": record.get("inserted_atom_indices", []),
        "original_attachment_atom_indices_from_candidate_product": record.get("attachment_atom_indices", []),
    }

    errors: list[str] = []
    debug_matches: list[dict[str, Any]] = []

    key = rerun_lookup_key(
        input_id,
        record.get("product_canonical_smiles"),
        record.get("reaction"),
        record.get("fragment_frequency"),
    )
    matched_products = rerun_index.get(key, [])
    if len(matched_products) == 1:
        try:
            recovered = recover_from_rerun_product(input_mol, matched_products[0], old_fragment)
            return {
                **base,
                **recovered,
                "metadata_recovery_status": STATUS_SUCCESS,
                "metadata_recovery_error": None,
            }
        except Exception as exc:
            errors.append(f"crem_rerun_atom_props failed: {exc}")
    elif len(matched_products) > 1:
        errors.append(f"crem_rerun_atom_props ambiguous: {len(matched_products)} matching rerun products")
    else:
        errors.append("crem_rerun_atom_props unavailable: no matching rerun product")

    recovered, status, error, debug_matches = recover_from_reaction_substructure(
        input_mol=input_mol,
        record=record,
        old_fragment=old_fragment,
        new_fragment=new_fragment,
    )
    if status == STATUS_SUCCESS:
        return {
            **base,
            **recovered,
            "metadata_recovery_status": STATUS_SUCCESS,
            "metadata_recovery_error": None if not errors else "; ".join(errors),
            "reaction_match_debug": debug_matches,
        }
    errors.append(f"reaction_substructure {status}: {error or 'unknown error'}")

    if status != STATUS_AMBIGUOUS:
        mcs_recovered, mcs_status, mcs_error = recover_from_mcs(input_mol, record, old_fragment, mcs_timeout)
        if mcs_status == STATUS_SUCCESS:
            return {
                **base,
                **mcs_recovered,
                "metadata_recovery_status": STATUS_SUCCESS,
                "metadata_recovery_error": None if not errors else "; ".join(errors),
                "reaction_match_debug": debug_matches,
            }
        errors.append(f"mcs_fallback {mcs_status}: {mcs_error or 'unknown error'}")
        status = mcs_status if mcs_status == STATUS_AMBIGUOUS else STATUS_FAILED

    return {
        **base,
        "attachment_atom_indices": [],
        "removed_atom_indices": [],
        "inserted_atom_indices": [int(idx) for idx in record.get("inserted_atom_indices", [])],
        "affected_original_atom_indices": [],
        "removed_bonds": [],
        "added_bonds": [],
        "edit_site_key": None,
        "metadata_recovery_method": None,
        "metadata_recovery_status": STATUS_AMBIGUOUS if status == STATUS_AMBIGUOUS else STATUS_FAILED,
        "metadata_recovery_error": "; ".join(error for error in errors if error) or reaction_parse_error,
        "reaction_match_debug": debug_matches,
    }


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    status_counts = Counter(str(record.get("metadata_recovery_status")) for record in records)
    method_counts = Counter(str(record.get("metadata_recovery_method")) for record in records)
    by_input: dict[str, Counter[str]] = defaultdict(Counter)
    for record in records:
        by_input[str(record.get("input_id"))][str(record.get("metadata_recovery_status"))] += 1
    examples = [
        {
            "candidate_id": record.get("candidate_id"),
            "old_fragment": record.get("old_fragment"),
            "new_fragment": record.get("new_fragment"),
            "attachment_atom_indices": record.get("attachment_atom_indices"),
            "removed_atom_indices": record.get("removed_atom_indices"),
            "inserted_atom_indices": record.get("inserted_atom_indices"),
            "affected_original_atom_indices": record.get("affected_original_atom_indices"),
            "edit_site_key": record.get("edit_site_key"),
            "metadata_recovery_method": record.get("metadata_recovery_method"),
        }
        for record in records
        if record.get("metadata_recovery_status") == STATUS_SUCCESS
    ][:10]
    failures = [
        {
            "candidate_id": record.get("candidate_id"),
            "status": record.get("metadata_recovery_status"),
            "error": record.get("metadata_recovery_error"),
        }
        for record in records
        if record.get("metadata_recovery_status") != STATUS_SUCCESS
    ][:20]
    return {
        "total_records": len(records),
        "status_counts": dict(status_counts),
        "method_counts": dict(method_counts),
        "by_input_status_counts": {key: dict(value) for key, value in sorted(by_input.items())},
        "success_examples": examples,
        "non_success_examples": failures,
    }


def main() -> int:
    args = build_parser().parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(levelname)s: %(message)s")
    try:
        config = load_config(args.config)
        candidates = load_candidates(args.input_jsonl)
        rerun_index: dict[tuple[str, str, str, Optional[int]], list[Chem.Mol]] = {}
        if not args.no_rerun_crem:
            rerun_index = build_rerun_product_index(candidates, config)
        normalized = [recover_one_record(record, rerun_index, args.mcs_timeout) for record in candidates]
        output_jsonl = resolve_path(args.output_jsonl)
        summary_json = resolve_path(args.summary_json)
        write_jsonl(output_jsonl, normalized)
        summary = summarize(normalized)
        summary_json.parent.mkdir(parents=True, exist_ok=True)
        with summary_json.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, sort_keys=True)
            handle.write("\n")
    except Exception as exc:
        LOGGER.error("Edit metadata normalization failed: %s", exc)
        return 1

    LOGGER.info("Normalized %s records", summary["total_records"])
    LOGGER.info("Status counts: %s", summary["status_counts"])
    LOGGER.info("Method counts: %s", summary["method_counts"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())