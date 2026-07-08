#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


def parse_smiles(smiles: str, label: str) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid {label} SMILES: {smiles}")
    return mol


def parse_smarts(smarts: str, label: str) -> Chem.Mol:
    mol = Chem.MolFromSmarts(smarts)
    if mol is None:
        raise ValueError(f"Invalid {label} SMARTS: {smarts}")
    return mol


def atom_mapped_display_smiles(mol: Chem.Mol) -> str:
    display_mol = Chem.Mol(mol)
    for atom in display_mol.GetAtoms():
        atom.SetAtomMapNum(atom.GetIdx() + 1)
    return Chem.MolToSmiles(display_mol, canonical=True)


def matches_for_query(mol: Chem.Mol, query: Chem.Mol) -> list[list[int]]:
    return [list(match) for match in mol.GetSubstructMatches(query, uniquify=True)]


def union_matches(matches: Iterable[Iterable[int]]) -> list[int]:
    return sorted({idx for match in matches for idx in match})


def murcko_report(mol: Chem.Mol) -> dict[str, Any]:
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    if scaffold is None or scaffold.GetNumAtoms() == 0:
        return {
            "scaffold_smiles": None,
            "matches": [],
            "protected_ids": [],
            "warning": "No Bemis-Murcko scaffold was found. Acyclic molecules may have no automatic protected atoms.",
        }

    scaffold_smiles = Chem.MolToSmiles(scaffold, canonical=True)
    matches = matches_for_query(mol, scaffold)
    return {
        "scaffold_smiles": scaffold_smiles,
        "matches": matches,
        "protected_ids": union_matches(matches),
    }


def user_query_report(
    mol: Chem.Mol,
    query_text: str,
    query_type: str,
    allow_missing: bool,
) -> dict[str, Any]:
    if query_type == "smiles":
        query = parse_smiles(query_text, "protected core")
        query_smiles = Chem.MolToSmiles(query, canonical=True)
    elif query_type == "smarts":
        query = parse_smarts(query_text, "protected core")
        query_smiles = None
    else:
        raise ValueError(f"Unsupported query type: {query_type}")

    matches = matches_for_query(mol, query)
    if not matches and not allow_missing:
        raise ValueError(f"Protected core {query_type.upper()} did not match the input molecule: {query_text}")

    return {
        "type": query_type,
        "query": query_text,
        "canonical_query_smiles": query_smiles,
        "matches": matches,
        "protected_ids": union_matches(matches),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Find Bemis-Murcko and user-specified protected atoms. "
            "The returned protected_ids are 0-based atom indices suitable for CReM protected_ids."
        )
    )
    parser.add_argument("--smiles", required=True, help="Input molecule SMILES.")
    parser.add_argument(
        "--protect-mode",
        default="auto_plus_user",
        choices=["auto", "user", "auto_plus_user", "none"],
        help="How protected atom indices are selected.",
    )
    parser.add_argument(
        "--protect-core-smiles",
        action="append",
        default=[],
        help="A substructure SMILES to protect. May be provided multiple times.",
    )
    parser.add_argument(
        "--protect-core-smarts",
        action="append",
        default=[],
        help="A substructure SMARTS to protect. May be provided multiple times.",
    )
    parser.add_argument(
        "--allow-missing-user-core",
        action="store_true",
        help="Do not fail when a user-provided SMILES/SMARTS has no match.",
    )
    parser.add_argument("--output", type=Path, help="Optional path to write the JSON report.")
    return parser


def main() -> int:
    args = build_parser().parse_args()

    try:
        mol = parse_smiles(args.smiles, "input")
        canonical_smiles = Chem.MolToSmiles(mol, canonical=True)
        protected_ids: set[int] = set()
        report: dict[str, Any] = {
            "ok": True,
            "input_smiles": args.smiles,
            "canonical_smiles": canonical_smiles,
            "protect_mode": args.protect_mode,
            "display_atom_mapped_smiles": atom_mapped_display_smiles(mol),
            "note": "The input molecule used for CReM is not atom-mapped; atom maps are only added to the display copy.",
        }

        if args.protect_mode in {"auto", "auto_plus_user"}:
            auto = murcko_report(mol)
            report["bemis_murcko"] = auto
            protected_ids.update(auto["protected_ids"])

        user_reports: list[dict[str, Any]] = []
        if args.protect_mode in {"user", "auto_plus_user"}:
            for query_text in args.protect_core_smiles:
                user_reports.append(
                    user_query_report(mol, query_text, "smiles", args.allow_missing_user_core)
                )
            for query_text in args.protect_core_smarts:
                user_reports.append(
                    user_query_report(mol, query_text, "smarts", args.allow_missing_user_core)
                )
            report["user_protected_cores"] = user_reports
            for item in user_reports:
                protected_ids.update(item["protected_ids"])

        if args.protect_mode == "none":
            report["bemis_murcko"] = None
            report["user_protected_cores"] = []

        sorted_ids = sorted(protected_ids)
        report["protected_ids"] = sorted_ids
        report["protected_atom_map_numbers_for_display"] = [idx + 1 for idx in sorted_ids]
        report["num_protected_atoms"] = len(sorted_ids)

        output = json.dumps(report, indent=2)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(output + "\n", encoding="utf-8")
        print(output)
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())