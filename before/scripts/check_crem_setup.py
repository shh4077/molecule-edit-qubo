#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.metadata
import itertools
import json
import platform
import sqlite3
import sys
from pathlib import Path
from typing import Any, Iterable

from rdkit import Chem, rdBase

try:
    import crem
    from crem.crem import mutate_mol
except Exception as exc:  # pragma: no cover - import error path is runtime-specific
    raise SystemExit(f"Failed to import CReM. Activate the molgen environment first. Details: {exc}") from exc


def default_db_path() -> Path:
    return Path(__file__).resolve().parents[1] / "databases" / "crem" / "chembl33_sa2_f5.db"


def crem_version() -> str:
    version = getattr(crem, "__version__", None)
    if version:
        return str(version)
    try:
        return importlib.metadata.version("crem")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def connect_sqlite(db_path: Path) -> list[str]:
    if not db_path.exists():
        raise FileNotFoundError(f"CReM database does not exist: {db_path}")
    if not db_path.is_file():
        raise ValueError(f"CReM database path is not a file: {db_path}")

    try:
        with sqlite3.connect(str(db_path)) as conn:
            rows = conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"
            ).fetchall()
    except sqlite3.Error as exc:
        raise RuntimeError(f"Failed to open SQLite database {db_path}: {exc}") from exc

    tables = [str(row[0]) for row in rows]
    if not tables:
        raise RuntimeError(f"SQLite database has no tables: {db_path}")
    return tables


def smiles_from_mutate_item(item: Any) -> str:
    if isinstance(item, Chem.Mol):
        return Chem.MolToSmiles(item, canonical=True)
    if isinstance(item, str):
        return item
    if isinstance(item, tuple) and item:
        first = item[0]
        if isinstance(first, Chem.Mol):
            return Chem.MolToSmiles(first, canonical=True)
        return str(first)
    return str(item)


def smoke_test_mutate(
    db_path: Path,
    smiles: str,
    radius: int,
    min_freq: int,
    max_replacements: int,
    max_results: int,
    seed: int,
) -> list[str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid smoke-test SMILES: {smiles}")

    try:
        generated: Iterable[Any] = mutate_mol(
            mol,
            db_name=str(db_path),
            radius=radius,
            min_size=0,
            max_size=10,
            min_inc=-2,
            max_inc=2,
            max_replacements=max_replacements,
            min_freq=min_freq,
            return_mol=False,
            ncores=1,
            seed=seed,
        )
        products = [smiles_from_mutate_item(item) for item in itertools.islice(generated, max_results)]
    except Exception as exc:
        raise RuntimeError(f"CReM mutate_mol smoke test failed: {exc}") from exc

    if not products:
        raise RuntimeError(
            "CReM mutate_mol smoke test returned no products. "
            "Try lowering --min-freq or changing --smoke-smiles."
        )
    return products


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check Python/RDKit/CReM versions, SQLite DB structure, and a CReM mutate smoke test."
    )
    parser.add_argument("--db", type=Path, default=default_db_path(), help="Path to decompressed CReM .db file.")
    parser.add_argument("--smoke-smiles", default="Cc1ccccc1", help="SMILES used for the mutate_mol smoke test.")
    parser.add_argument("--radius", type=int, default=3, help="CReM context radius for smoke test.")
    parser.add_argument("--min-freq", type=int, default=1, help="Minimum fragment frequency for smoke test.")
    parser.add_argument("--max-replacements", type=int, default=25, help="Maximum replacements sampled in smoke test.")
    parser.add_argument("--max-results", type=int, default=5, help="Maximum products to print from smoke test.")
    parser.add_argument("--seed", type=int, default=1, help="Random seed passed to CReM.")
    parser.add_argument("--skip-smoke", action="store_true", help="Only inspect versions and SQLite tables.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    db_path = args.db.expanduser().resolve()

    try:
        tables = connect_sqlite(db_path)
        products = [] if args.skip_smoke else smoke_test_mutate(
            db_path=db_path,
            smiles=args.smoke_smiles,
            radius=args.radius,
            min_freq=args.min_freq,
            max_replacements=args.max_replacements,
            max_results=args.max_results,
            seed=args.seed,
        )
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, indent=2), file=sys.stderr)
        return 1

    report: dict[str, Any] = {
        "ok": True,
        "python": platform.python_version(),
        "rdkit": rdBase.rdkitVersion,
        "crem": crem_version(),
        "db_path": str(db_path),
        "db_tables": tables,
        "smoke_test": {
            "skipped": bool(args.skip_smoke),
            "input_smiles": args.smoke_smiles,
            "products": products,
        },
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())