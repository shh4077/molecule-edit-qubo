#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from typing import Any, Iterable, Optional

from rdkit import Chem, DataStructs
from rdkit.Chem import Crippen, Descriptors, QED, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

try:
    from crem.crem import mutate_mol
except Exception as exc:  # pragma: no cover - runtime environment guard
    raise SystemExit(f"Failed to import CReM. Activate the molgen environment first. Details: {exc}") from exc

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REAL_DIR = PROJECT_ROOT / "real"
DEFAULT_CONFIG = REAL_DIR / "configs" / "crem_baseline.json"
DEFAULT_INPUT_CSV = REAL_DIR / "data" / "input" / "test_molecules.csv"
DEFAULT_JSONL = REAL_DIR / "data" / "candidates" / "crem_candidates.jsonl"
DEFAULT_CSV = REAL_DIR / "data" / "candidates" / "crem_candidates.csv"
DEFAULT_SUMMARY_JSON = REAL_DIR / "reports" / "crem_generation_summary.json"
DEFAULT_SUMMARY_CSV = REAL_DIR / "reports" / "crem_generation_summary.csv"
DEFAULT_REJECTIONS_JSONL = REAL_DIR / "reports" / "crem_generation_rejections.jsonl"

CSV_COLUMNS = [
    "input_id",
    "candidate_id",
    "input_canonical_smiles",
    "product_canonical_smiles",
    "reaction",
    "fragment_frequency",
    "protected_ids",
    "inserted_atom_indices",
    "attachment_atom_indices",
    "radius",
    "min_freq",
    "source_database",
    "valid",
    "scaffold_preserved",
    "heavy_atom_delta",
    "mol_wt",
    "logp",
    "qed",
    "tpsa",
    "hbd",
    "hba",
    "rotatable_bonds",
    "similarity_to_input",
    "delta_mol_wt",
    "delta_logp",
    "delta_qed",
    "delta_tpsa",
]

SUMMARY_COLUMNS = [
    "input_id",
    "input_smiles",
    "input_canonical_smiles",
    "input_scaffold_smiles",
    "protected_ids",
    "raw_candidate_count",
    "sanitized_count",
    "valid_count",
    "accepted_count",
    "sanitize_failed_count",
    "disallowed_element_count",
    "size_rejected_count",
    "identical_removed_count",
    "duplicate_removed_count",
    "scaffold_preserved_count",
    "crem_error",
]

LOGGER = logging.getLogger("generate_crem_candidates")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate scaffold-protected CReM single-edit candidates and RDKit descriptor deltas."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="JSON config path.")
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT_CSV, help="Input CSV with molecule_id,smiles.")
    parser.add_argument("--output-jsonl", type=Path, default=DEFAULT_JSONL, help="Candidate metadata JSONL output.")
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_CSV, help="Candidate summary CSV output.")
    parser.add_argument("--summary-json", type=Path, default=DEFAULT_SUMMARY_JSON, help="Per-input generation summary JSON.")
    parser.add_argument("--summary-csv", type=Path, default=DEFAULT_SUMMARY_CSV, help="Per-input generation summary CSV.")
    parser.add_argument("--rejections-jsonl", type=Path, default=DEFAULT_REJECTIONS_JSONL, help="Rejected candidate/error JSONL output.")
    parser.add_argument("--db", type=Path, help="Override CReM SQLite DB path.")
    parser.add_argument("--radius", type=int, help="Override CReM context radius.")
    parser.add_argument("--min-freq", type=int, help="Override CReM minimum fragment frequency.")
    parser.add_argument("--max-replacements", type=int, help="Override max CReM replacements per input molecule.")
    parser.add_argument("--seed", type=int, help="Override CReM random seed.")
    parser.add_argument("--limit", type=int, help="Only process the first N input molecules.")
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
        config = json.load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config must be a JSON object: {resolved}")
    return config


def apply_overrides(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    merged = dict(config)
    if args.db is not None:
        merged["db_path"] = str(args.db)
    for key in ["radius", "min_freq", "max_replacements", "seed"]:
        value = getattr(args, key)
        if value is not None:
            merged[key] = value
    return merged


def read_inputs(path: Path, limit: Optional[int]) -> list[dict[str, str]]:
    resolved = resolve_path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Input CSV does not exist: {resolved}")
    rows: list[dict[str, str]] = []
    with resolved.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"molecule_id", "smiles"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Input CSV is missing required columns: {sorted(missing)}")
        for row in reader:
            molecule_id = (row.get("molecule_id") or "").strip()
            smiles = (row.get("smiles") or "").strip()
            if not molecule_id or not smiles:
                raise ValueError(f"Input row has empty molecule_id or smiles: {row}")
            rows.append({"molecule_id": molecule_id, "smiles": smiles})
            if limit is not None and len(rows) >= limit:
                break
    return rows


def mol_from_smiles_checked(smiles: str, label: str) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        raise ValueError(f"Invalid {label} SMILES: {smiles}")
    try:
        Chem.SanitizeMol(mol)
    except Exception as exc:
        raise ValueError(f"Failed to sanitize {label} SMILES {smiles}: {exc}") from exc
    return mol


def murcko_scaffold_smiles(mol: Chem.Mol) -> Optional[str]:
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    if scaffold is None or scaffold.GetNumAtoms() == 0:
        return None
    return Chem.MolToSmiles(scaffold, canonical=True)


def murcko_protected_ids(mol: Chem.Mol) -> list[int]:
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    if scaffold is None or scaffold.GetNumAtoms() == 0:
        return []
    matches = mol.GetSubstructMatches(scaffold, uniquify=True)
    return sorted({idx for match in matches for idx in match})


def get_fingerprint_generator(config: dict[str, Any]) -> Any:
    radius = int(config.get("fingerprint_radius", 2))
    nbits = int(config.get("fingerprint_nbits", 2048))
    return rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=nbits)


def descriptors_for_mol(mol: Chem.Mol, fp_generator: Any) -> dict[str, Any]:
    return {
        "heavy_atoms": int(mol.GetNumHeavyAtoms()),
        "mol_wt": float(Descriptors.MolWt(mol)),
        "logp": float(Crippen.MolLogP(mol)),
        "qed": float(QED.qed(mol)),
        "tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
        "hbd": int(rdMolDescriptors.CalcNumHBD(mol)),
        "hba": int(rdMolDescriptors.CalcNumHBA(mol)),
        "rotatable_bonds": int(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        "fingerprint": fp_generator.GetFingerprint(mol),
    }


def numeric_descriptor_view(desc: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in desc.items() if key != "fingerprint"}


def tanimoto_similarity(input_desc: dict[str, Any], product_desc: dict[str, Any]) -> float:
    return float(DataStructs.TanimotoSimilarity(input_desc["fingerprint"], product_desc["fingerprint"]))


def extract_crem_item(item: Any) -> dict[str, Any]:
    product_smiles: Optional[str] = None
    reaction: Optional[str] = None
    frequency: Optional[int] = None
    product_mol: Optional[Chem.Mol] = None

    values: list[Any]
    if isinstance(item, (list, tuple)):
        values = list(item)
    else:
        values = [item]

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

    if product_smiles is None and product_mol is not None:
        product_smiles = Chem.MolToSmiles(product_mol, canonical=True)
    if product_smiles is None:
        raise ValueError(f"Could not extract product SMILES from CReM item: {item!r}")

    return {
        "product_smiles": product_smiles,
        "reaction": reaction,
        "fragment_frequency": frequency,
        "product_mol": product_mol,
    }


def sanitize_product(product_smiles: str, product_mol: Optional[Chem.Mol]) -> Chem.Mol:
    if product_mol is not None:
        mol = Chem.Mol(product_mol)
    else:
        mol = Chem.MolFromSmiles(product_smiles, sanitize=False)
        if mol is None:
            raise ValueError(f"Invalid product SMILES: {product_smiles}")
    Chem.SanitizeMol(mol)
    return mol


def crem_atom_metadata(product_mol: Chem.Mol) -> dict[str, Any]:
    inserted = sorted(atom.GetIdx() for atom in product_mol.GetAtoms() if atom.HasProp("__crem"))
    inserted_set = set(inserted)
    attachments = sorted(
        {
            nbr.GetIdx()
            for idx in inserted
            for nbr in product_mol.GetAtomWithIdx(idx).GetNeighbors()
            if nbr.GetIdx() not in inserted_set
        }
    )
    props = []
    for idx in inserted:
        atom = product_mol.GetAtomWithIdx(idx)
        props.append(
            {
                "atom_index": idx,
                "symbol": atom.GetSymbol(),
                "props": {name: atom.GetProp(name) for name in atom.GetPropNames(includePrivate=True, includeComputed=False)},
            }
        )
    return {
        "inserted_atom_indices": inserted,
        "attachment_atom_indices": attachments,
        "crem_atom_props": props,
    }


def disallowed_elements(mol: Chem.Mol, allowed_elements: set[str]) -> list[str]:
    return sorted({atom.GetSymbol() for atom in mol.GetAtoms() if atom.GetSymbol() not in allowed_elements})


def write_jsonl_record(handle: Any, record: dict[str, Any]) -> None:
    handle.write(json.dumps(record, sort_keys=True) + "\n")


def csv_value(value: Any) -> Any:
    if isinstance(value, (list, dict)):
        return json.dumps(value, sort_keys=True)
    return value


def candidate_to_csv_row(record: dict[str, Any]) -> dict[str, Any]:
    return {key: csv_value(record.get(key)) for key in CSV_COLUMNS}


def init_stats(input_id: str, smiles: str) -> dict[str, Any]:
    return {
        "input_id": input_id,
        "input_smiles": smiles,
        "input_canonical_smiles": None,
        "input_scaffold_smiles": None,
        "protected_ids": [],
        "raw_candidate_count": 0,
        "sanitized_count": 0,
        "valid_count": 0,
        "accepted_count": 0,
        "sanitize_failed_count": 0,
        "disallowed_element_count": 0,
        "size_rejected_count": 0,
        "identical_removed_count": 0,
        "duplicate_removed_count": 0,
        "scaffold_preserved_count": 0,
        "crem_error": None,
    }


def build_candidate_record(
    *,
    input_id: str,
    input_smiles: str,
    input_canonical_smiles: str,
    input_scaffold_smiles: Optional[str],
    input_desc: dict[str, Any],
    product_smiles: str,
    product_mol: Chem.Mol,
    product_canonical_smiles: str,
    product_scaffold_smiles: Optional[str],
    product_desc: dict[str, Any],
    candidate_index: int,
    protected_ids: list[int],
    config: dict[str, Any],
    reaction: Optional[str],
    fragment_frequency: Optional[int],
) -> dict[str, Any]:
    heavy_atom_delta = int(product_desc["heavy_atoms"] - input_desc["heavy_atoms"])
    metadata = crem_atom_metadata(product_mol)
    scaffold_preserved = input_scaffold_smiles == product_scaffold_smiles
    similarity = tanimoto_similarity(input_desc, product_desc)

    return {
        "record_type": "candidate",
        "input_id": input_id,
        "input_smiles": input_smiles,
        "input_canonical_smiles": input_canonical_smiles,
        "input_scaffold_smiles": input_scaffold_smiles,
        "candidate_id": f"{input_id}_edit_{candidate_index:04d}",
        "product_smiles": product_smiles,
        "product_canonical_smiles": product_canonical_smiles,
        "product_scaffold_smiles": product_scaffold_smiles,
        "protected_ids": protected_ids,
        "radius": int(config["radius"]),
        "min_freq": int(config["min_freq"]),
        "fragment_frequency": fragment_frequency,
        "reaction": reaction,
        "valid": True,
        "heavy_atom_delta": heavy_atom_delta,
        "source_database": str(config.get("source_database", Path(str(config["db_path"])).stem)),
        "scaffold_preserved": scaffold_preserved,
        "removed_atom_indices": None,
        "changed_bonds": None,
        **metadata,
        **numeric_descriptor_view(product_desc),
        "similarity_to_input": similarity,
        "delta_mol_wt": float(product_desc["mol_wt"] - input_desc["mol_wt"]),
        "delta_logp": float(product_desc["logp"] - input_desc["logp"]),
        "delta_qed": float(product_desc["qed"] - input_desc["qed"]),
        "delta_tpsa": float(product_desc["tpsa"] - input_desc["tpsa"]),
    }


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


def process_inputs(
    inputs: list[dict[str, str]],
    config: dict[str, Any],
    db_path: Path,
    output_jsonl: Path,
    output_csv: Path,
    summary_json: Path,
    summary_csv: Path,
    rejections_jsonl: Path,
) -> list[dict[str, Any]]:
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    rejections_jsonl.parent.mkdir(parents=True, exist_ok=True)

    fp_generator = get_fingerprint_generator(config)
    allowed = set(config.get("allowed_elements", ["C", "N", "O", "S", "P", "F", "Cl", "Br", "I"]))
    min_heavy_delta = int(config.get("min_heavy_atom_delta", -5))
    max_heavy_delta = int(config.get("max_heavy_atom_delta", 5))
    summaries: list[dict[str, Any]] = []

    with output_jsonl.open("w", encoding="utf-8") as jsonl_handle, output_csv.open("w", encoding="utf-8", newline="") as csv_handle, rejections_jsonl.open("w", encoding="utf-8") as reject_handle:
        csv_writer = csv.DictWriter(csv_handle, fieldnames=CSV_COLUMNS)
        csv_writer.writeheader()

        for row in inputs:
            input_id = row["molecule_id"]
            input_smiles = row["smiles"]
            stats = init_stats(input_id, input_smiles)
            LOGGER.info("Generating CReM candidates for %s", input_id)

            try:
                input_mol = mol_from_smiles_checked(input_smiles, "input")
                input_canonical = Chem.MolToSmiles(input_mol, canonical=True)
                input_scaffold = murcko_scaffold_smiles(input_mol)
                protected_ids = murcko_protected_ids(input_mol) if bool(config.get("scaffold_protection", True)) else []
                input_desc = descriptors_for_mol(input_mol, fp_generator)
                stats.update(
                    {
                        "input_canonical_smiles": input_canonical,
                        "input_scaffold_smiles": input_scaffold,
                        "protected_ids": protected_ids,
                    }
                )
            except Exception as exc:
                stats["crem_error"] = str(exc)
                write_jsonl_record(reject_handle, {"record_type": "input_error", "input_id": input_id, "error": str(exc)})
                summaries.append(stats)
                LOGGER.error("Skipping %s: %s", input_id, exc)
                continue

            seen_products: set[str] = set()
            accepted_index = 1
            kwargs = mutate_kwargs(config, db_path, protected_ids)
            try:
                generated: Iterable[Any] = mutate_mol(input_mol, **kwargs)
                for item in generated:
                    stats["raw_candidate_count"] += 1
                    try:
                        parsed = extract_crem_item(item)
                        product_mol = sanitize_product(parsed["product_smiles"], parsed["product_mol"])
                        product_canonical = Chem.MolToSmiles(product_mol, canonical=True)
                        stats["sanitized_count"] += 1
                    except Exception as exc:
                        stats["sanitize_failed_count"] += 1
                        write_jsonl_record(
                            reject_handle,
                            {
                                "record_type": "rejection",
                                "input_id": input_id,
                                "reason": "sanitize_failed",
                                "error": str(exc),
                                "raw_item": repr(item),
                            },
                        )
                        continue

                    bad_elements = disallowed_elements(product_mol, allowed)
                    if bad_elements:
                        stats["disallowed_element_count"] += 1
                        write_jsonl_record(
                            reject_handle,
                            {
                                "record_type": "rejection",
                                "input_id": input_id,
                                "product_canonical_smiles": product_canonical,
                                "reason": "disallowed_elements",
                                "disallowed_elements": bad_elements,
                            },
                        )
                        continue

                    product_desc = descriptors_for_mol(product_mol, fp_generator)
                    heavy_delta = int(product_desc["heavy_atoms"] - input_desc["heavy_atoms"])
                    if heavy_delta < min_heavy_delta or heavy_delta > max_heavy_delta:
                        stats["size_rejected_count"] += 1
                        write_jsonl_record(
                            reject_handle,
                            {
                                "record_type": "rejection",
                                "input_id": input_id,
                                "product_canonical_smiles": product_canonical,
                                "reason": "heavy_atom_delta_out_of_range",
                                "heavy_atom_delta": heavy_delta,
                                "min_heavy_atom_delta": min_heavy_delta,
                                "max_heavy_atom_delta": max_heavy_delta,
                            },
                        )
                        continue

                    stats["valid_count"] += 1

                    if product_canonical == input_canonical:
                        stats["identical_removed_count"] += 1
                        write_jsonl_record(
                            reject_handle,
                            {
                                "record_type": "rejection",
                                "input_id": input_id,
                                "product_canonical_smiles": product_canonical,
                                "reason": "identical_to_input",
                            },
                        )
                        continue

                    if product_canonical in seen_products:
                        stats["duplicate_removed_count"] += 1
                        write_jsonl_record(
                            reject_handle,
                            {
                                "record_type": "rejection",
                                "input_id": input_id,
                                "product_canonical_smiles": product_canonical,
                                "reason": "duplicate_product",
                            },
                        )
                        continue
                    seen_products.add(product_canonical)

                    product_scaffold = murcko_scaffold_smiles(product_mol)
                    record = build_candidate_record(
                        input_id=input_id,
                        input_smiles=input_smiles,
                        input_canonical_smiles=input_canonical,
                        input_scaffold_smiles=input_scaffold,
                        input_desc=input_desc,
                        product_smiles=parsed["product_smiles"],
                        product_mol=product_mol,
                        product_canonical_smiles=product_canonical,
                        product_scaffold_smiles=product_scaffold,
                        product_desc=product_desc,
                        candidate_index=accepted_index,
                        protected_ids=protected_ids,
                        config=config,
                        reaction=parsed["reaction"],
                        fragment_frequency=parsed["fragment_frequency"],
                    )
                    accepted_index += 1
                    stats["accepted_count"] += 1
                    if record["scaffold_preserved"]:
                        stats["scaffold_preserved_count"] += 1
                    write_jsonl_record(jsonl_handle, record)
                    csv_writer.writerow(candidate_to_csv_row(record))
            except Exception as exc:
                stats["crem_error"] = str(exc)
                write_jsonl_record(reject_handle, {"record_type": "crem_error", "input_id": input_id, "error": str(exc)})
                LOGGER.error("CReM failed for %s: %s", input_id, exc)

            summaries.append(stats)
            LOGGER.info(
                "%s: raw=%s valid=%s accepted=%s duplicates=%s",
                input_id,
                stats["raw_candidate_count"],
                stats["valid_count"],
                stats["accepted_count"],
                stats["duplicate_removed_count"],
            )

    with summary_json.open("w", encoding="utf-8") as handle:
        json.dump({"records": summaries}, handle, indent=2, sort_keys=True)
        handle.write("\n")
    with summary_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for summary in summaries:
            writer.writerow({key: csv_value(summary.get(key)) for key in SUMMARY_COLUMNS})

    return summaries


def main() -> int:
    args = build_parser().parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(levelname)s: %(message)s")
    try:
        config = apply_overrides(load_config(args.config), args)
        db_path = resolve_path(config["db_path"])
        if not db_path.exists():
            raise FileNotFoundError(f"CReM DB does not exist: {db_path}")
        config["db_path"] = str(db_path)
        inputs = read_inputs(args.input_csv, args.limit)
        summaries = process_inputs(
            inputs=inputs,
            config=config,
            db_path=db_path,
            output_jsonl=resolve_path(args.output_jsonl),
            output_csv=resolve_path(args.output_csv),
            summary_json=resolve_path(args.summary_json),
            summary_csv=resolve_path(args.summary_csv),
            rejections_jsonl=resolve_path(args.rejections_jsonl),
        )
    except Exception as exc:
        LOGGER.error("Candidate generation failed: %s", exc)
        return 1

    total_accepted = sum(int(item["accepted_count"]) for item in summaries)
    LOGGER.info("Finished %s input molecules with %s accepted candidates", len(summaries), total_accepted)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())