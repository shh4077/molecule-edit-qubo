#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REAL_DIR = PROJECT_ROOT / "real"
DEFAULT_CANDIDATES = REAL_DIR / "data" / "candidates" / "crem_candidates.jsonl"
DEFAULT_GENERATION_SUMMARY = REAL_DIR / "reports" / "crem_generation_summary.csv"
DEFAULT_OUTPUT_JSON = REAL_DIR / "reports" / "crem_candidate_analysis.json"
DEFAULT_OUTPUT_CSV = REAL_DIR / "reports" / "crem_candidate_analysis.csv"

LOGGER = logging.getLogger("analyze_crem_candidates")

ANALYSIS_COLUMNS = [
    "input_id",
    "input_smiles",
    "input_canonical_smiles",
    "generated_candidates",
    "valid_candidates",
    "accepted_candidates",
    "duplicate_removed_count",
    "scaffold_preserved_rate",
    "mean_similarity_to_input",
    "min_similarity_to_input",
    "max_similarity_to_input",
    "delta_mol_wt_min",
    "delta_mol_wt_max",
    "delta_logp_min",
    "delta_logp_max",
    "delta_qed_min",
    "delta_qed_max",
    "delta_tpsa_min",
    "delta_tpsa_max",
    "zero_candidates",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Summarize CReM candidate generation outputs.")
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES, help="Candidate JSONL or CSV file.")
    parser.add_argument(
        "--generation-summary",
        type=Path,
        default=DEFAULT_GENERATION_SUMMARY,
        help="Optional generation summary CSV or JSON produced by generate_crem_candidates.py.",
    )
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON, help="Analysis JSON output.")
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV, help="Per-molecule analysis CSV output.")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"], help="Logging level.")
    return parser


def resolve_path(path: Path | str) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return candidate.resolve()


def parse_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(parsed) or math.isinf(parsed):
        return None
    return parsed


def parse_int(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return None


def parse_bool(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if value is None or value == "":
        return None
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    return None


def load_candidates(path: Path) -> list[dict[str, Any]]:
    resolved = resolve_path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Candidate file does not exist: {resolved}")

    records: list[dict[str, Any]] = []
    if resolved.suffix.lower() == ".jsonl":
        with resolved.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                record = json.loads(stripped)
                if record.get("record_type", "candidate") == "candidate":
                    records.append(record)
                else:
                    LOGGER.debug("Skipping non-candidate JSONL record on line %s", line_no)
    elif resolved.suffix.lower() == ".csv":
        with resolved.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            records.extend(dict(row) for row in reader)
    else:
        raise ValueError(f"Candidate file must be .jsonl or .csv: {resolved}")
    return records


def load_generation_summary(path: Path) -> dict[str, dict[str, Any]]:
    resolved = resolve_path(path)
    if not resolved.exists():
        LOGGER.warning("Generation summary not found; duplicate and zero-candidate counts may be incomplete: %s", resolved)
        return {}

    rows: list[dict[str, Any]] = []
    if resolved.suffix.lower() == ".json":
        with resolved.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        loaded = payload.get("records", payload)
        if not isinstance(loaded, list):
            raise ValueError(f"Generation summary JSON must contain a list or records list: {resolved}")
        rows = [dict(item) for item in loaded]
    elif resolved.suffix.lower() == ".csv":
        with resolved.open("r", encoding="utf-8", newline="") as handle:
            rows = [dict(row) for row in csv.DictReader(handle)]
    else:
        raise ValueError(f"Generation summary must be .csv or .json: {resolved}")

    by_input: dict[str, dict[str, Any]] = {}
    for row in rows:
        input_id = str(row.get("input_id", "")).strip()
        if input_id:
            by_input[input_id] = row
    return by_input


def finite_values(records: list[dict[str, Any]], key: str) -> list[float]:
    values = [parse_float(record.get(key)) for record in records]
    return [value for value in values if value is not None]


def range_values(records: list[dict[str, Any]], key: str) -> tuple[Optional[float], Optional[float]]:
    values = finite_values(records, key)
    if not values:
        return None, None
    return min(values), max(values)


def summary_int(summary: dict[str, Any], key: str, fallback: int) -> int:
    value = parse_int(summary.get(key))
    return fallback if value is None else value


def summarize_candidates(
    candidates: list[dict[str, Any]], generation_summary: dict[str, dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in candidates:
        grouped[str(record.get("input_id", ""))].append(record)

    input_ids = sorted(set(grouped).union(generation_summary))
    per_input: list[dict[str, Any]] = []

    for input_id in input_ids:
        records = grouped.get(input_id, [])
        summary = generation_summary.get(input_id, {})
        similarities = finite_values(records, "similarity_to_input")
        scaffold_flags = [parse_bool(record.get("scaffold_preserved")) for record in records]
        scaffold_known = [flag for flag in scaffold_flags if flag is not None]
        scaffold_rate = None
        if scaffold_known:
            scaffold_rate = sum(1 for flag in scaffold_known if flag) / len(scaffold_known)

        delta_mw_min, delta_mw_max = range_values(records, "delta_mol_wt")
        delta_logp_min, delta_logp_max = range_values(records, "delta_logp")
        delta_qed_min, delta_qed_max = range_values(records, "delta_qed")
        delta_tpsa_min, delta_tpsa_max = range_values(records, "delta_tpsa")

        accepted = len(records)
        row = {
            "input_id": input_id,
            "input_smiles": summary.get("input_smiles") or (records[0].get("input_smiles") if records else None),
            "input_canonical_smiles": summary.get("input_canonical_smiles") or (records[0].get("input_canonical_smiles") if records else None),
            "generated_candidates": summary_int(summary, "raw_candidate_count", accepted),
            "valid_candidates": summary_int(summary, "valid_count", accepted),
            "accepted_candidates": summary_int(summary, "accepted_count", accepted),
            "duplicate_removed_count": summary_int(summary, "duplicate_removed_count", 0),
            "scaffold_preserved_rate": scaffold_rate,
            "mean_similarity_to_input": mean(similarities) if similarities else None,
            "min_similarity_to_input": min(similarities) if similarities else None,
            "max_similarity_to_input": max(similarities) if similarities else None,
            "delta_mol_wt_min": delta_mw_min,
            "delta_mol_wt_max": delta_mw_max,
            "delta_logp_min": delta_logp_min,
            "delta_logp_max": delta_logp_max,
            "delta_qed_min": delta_qed_min,
            "delta_qed_max": delta_qed_max,
            "delta_tpsa_min": delta_tpsa_min,
            "delta_tpsa_max": delta_tpsa_max,
            "zero_candidates": accepted == 0,
        }
        per_input.append(row)

    total_generated = sum(int(row["generated_candidates"] or 0) for row in per_input)
    total_valid = sum(int(row["valid_candidates"] or 0) for row in per_input)
    total_accepted = sum(int(row["accepted_candidates"] or 0) for row in per_input)
    all_similarities = finite_values(candidates, "similarity_to_input")
    all_scaffold = [parse_bool(record.get("scaffold_preserved")) for record in candidates]
    all_scaffold_known = [flag for flag in all_scaffold if flag is not None]
    overall = {
        "total_input_molecules": len(per_input),
        "total_generated_candidates": total_generated,
        "total_valid_candidates": total_valid,
        "total_accepted_candidates": total_accepted,
        "zero_candidate_input_ids": [row["input_id"] for row in per_input if row["zero_candidates"]],
        "overall_mean_similarity_to_input": mean(all_similarities) if all_similarities else None,
        "overall_scaffold_preserved_rate": (
            sum(1 for flag in all_scaffold_known if flag) / len(all_scaffold_known) if all_scaffold_known else None
        ),
    }
    return per_input, overall


def csv_value(value: Any) -> Any:
    if isinstance(value, (list, dict)):
        return json.dumps(value, sort_keys=True)
    return value


def write_outputs(per_input: list[dict[str, Any]], overall: dict[str, Any], output_json: Path, output_csv: Path) -> None:
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as handle:
        json.dump({"overall": overall, "per_input": per_input}, handle, indent=2, sort_keys=True)
        handle.write("\n")
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ANALYSIS_COLUMNS)
        writer.writeheader()
        for row in per_input:
            writer.writerow({key: csv_value(row.get(key)) for key in ANALYSIS_COLUMNS})


def main() -> int:
    args = build_parser().parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(levelname)s: %(message)s")
    try:
        candidates = load_candidates(args.candidates)
        generation_summary = load_generation_summary(args.generation_summary)
        per_input, overall = summarize_candidates(candidates, generation_summary)
        write_outputs(per_input, overall, resolve_path(args.output_json), resolve_path(args.output_csv))
    except Exception as exc:
        LOGGER.error("Candidate analysis failed: %s", exc)
        return 1

    LOGGER.info(
        "Analyzed %s input molecules, %s accepted candidates, zero-candidate inputs=%s",
        overall["total_input_molecules"],
        overall["total_accepted_candidates"],
        overall["zero_candidate_input_ids"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())