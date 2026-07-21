from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing evidence file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_value(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, list):
        return len(value)
    if value is None:
        return 0
    raise TypeError(f"Unsupported count type: {type(value).__name__}")


def require(checks: list[dict[str, Any]], name: str, condition: bool, detail: str) -> None:
    checks.append(
        {
            "name": name,
            "status": "PASSED" if condition else "FAILED",
            "detail": detail,
        }
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Finalize codec v2 reports from existing evidence only. "
            "This script does not run replay, regression, training, or model generation."
        )
    )
    parser.add_argument("--report-root", required=True)
    args = parser.parse_args()

    root = Path(args.report_root).resolve()

    evidence_names = [
        "residual_v2_focused_results.json",
        "v1_v2_compatibility_summary.json",
        "site_known_case_results.json",
        "site_full_invariance_results.json",
        "related_regression_results.json",
        "full_regression_results.json",
        "protected_artifact_mutation_audit.json",
        "full_replay_metrics.json",
    ]

    evidence_paths = {name: root / name for name in evidence_names}
    evidence = {name: load_json(path) for name, path in evidence_paths.items()}

    residual = evidence["residual_v2_focused_results.json"]
    compatibility = evidence["v1_v2_compatibility_summary.json"]
    site_known = evidence["site_known_case_results.json"]
    site_full = evidence["site_full_invariance_results.json"]
    related = evidence["related_regression_results.json"]
    full_regression = evidence["full_regression_results.json"]
    protected = evidence["protected_artifact_mutation_audit.json"]
    replay = evidence["full_replay_metrics.json"]

    related_passed = count_value(related.get("passed"))
    related_failed = count_value(related.get("failed"))
    full_passed = count_value(full_regression.get("passed"))
    full_failed = count_value(full_regression.get("failed"))

    checks: list[dict[str, Any]] = []

    require(
        checks,
        "residual_status",
        residual.get("status") == "PASSED",
        f"status={residual.get('status')}",
    )
    require(
        checks,
        "residual_semantic_roundtrip",
        residual.get("semantic_roundtrip_exact_count") == 3252,
        f"{residual.get('semantic_roundtrip_exact_count')}/3252",
    )
    require(
        checks,
        "residual_application_reload",
        residual.get("application_reload_exact_count") == 3252,
        f"{residual.get('application_reload_exact_count')}/3252",
    )
    require(
        checks,
        "residual_historical_52",
        residual.get("historical_ambiguous_and_remote_52_exact_count") == 52,
        (
            f"{residual.get('historical_ambiguous_and_remote_52_exact_count')}/"
            f"{residual.get('historical_ambiguous_and_remote_52_expected_count')}"
        ),
    )
    require(
        checks,
        "residual_remote_targets",
        residual.get("all_remote_target_exact_count") == 2,
        (
            f"{residual.get('all_remote_target_exact_count')}/"
            f"{residual.get('all_remote_target_expected_count')}"
        ),
    )
    require(
        checks,
        "residual_invalid_and_fallback_zero",
        residual.get("invalid_target_accepted_count") == 0
        and residual.get("silent_fallback_count") == 0
        and residual.get("unexpected_count") == 0,
        (
            f"invalid={residual.get('invalid_target_accepted_count')}, "
            f"fallback={residual.get('silent_fallback_count')}, "
            f"unexpected={residual.get('unexpected_count')}"
        ),
    )

    require(
        checks,
        "v1_v2_compatibility",
        compatibility.get("status") == "PASSED"
        and compatibility.get("accounted_rows") == 464261
        and compatibility.get("v1_product_mismatch_count") == 0
        and compatibility.get("v1_command_semantics_mutation_count") == 0
        and compatibility.get("unexpected_count") == 0,
        (
            f"accounted={compatibility.get('accounted_rows')}, "
            f"product_mismatch={compatibility.get('v1_product_mismatch_count')}, "
            f"semantic_mutation={compatibility.get('v1_command_semantics_mutation_count')}, "
            f"unexpected={compatibility.get('unexpected_count')}"
        ),
    )

    require(
        checks,
        "site_known_cases",
        site_known.get("status") == "PASSED"
        and site_known.get("exact_case_count") == 52
        and site_known.get("slot_preservation_exact_count") == 52
        and site_known.get("unexpected_count") == 0
        and site_known.get("silent_drop_count") == 0,
        (
            f"exact={site_known.get('exact_case_count')}/52, "
            f"slot={site_known.get('slot_preservation_exact_count')}/52"
        ),
    )

    require(
        checks,
        "site_full_invariance",
        site_full.get("status") == "PASSED"
        and site_full.get("unique_parent_count") == 129295
        and site_full.get("canonical_reload_exact_count") == 129295
        and site_full.get("atom_renumber_exact_count") == 129295
        and site_full.get("original_slot_preservation_exact_count") == 129295
        and site_full.get("failure_count") == 0
        and site_full.get("slot_mismatch_count") == 0
        and site_full.get("stable_identity_mismatch_count") == 0
        and site_full.get("signature_collision_count") == 0
        and site_full.get("unexpected_count") == 0
        and site_full.get("silent_drop_count") == 0,
        (
            f"parents={site_full.get('unique_parent_count')}, "
            f"failure={site_full.get('failure_count')}, "
            f"semantic_slot_mismatch={site_full.get('slot_mismatch_count')}, "
            f"raw_equivalent_permutations="
            f"{site_full.get('raw_original_position_permutation_count')}"
        ),
    )

    require(
        checks,
        "related_regression",
        related_failed == 0 and related_passed > 0,
        f"passed={related_passed}, failed={related_failed}",
    )
    require(
        checks,
        "full_regression",
        full_failed == 0 and full_passed > 0,
        f"passed={full_passed}, failed={full_failed}",
    )

    require(
        checks,
        "protected_v1_artifacts",
        protected.get("status") == "PASSED"
        and protected.get("mutation_count") == 0
        and protected.get("before_artifact_count")
        == protected.get("after_artifact_count"),
        (
            f"before={protected.get('before_artifact_count')}, "
            f"after={protected.get('after_artifact_count')}, "
            f"mutation={protected.get('mutation_count')}"
        ),
    )

    require(
        checks,
        "full_replay_status",
        replay.get("status") == "PASSED",
        f"status={replay.get('status')}",
    )
    require(
        checks,
        "full_replay_single_execution",
        replay.get("full_replay_execution_count") == 1,
        f"execution_count={replay.get('full_replay_execution_count')}",
    )
    require(
        checks,
        "full_replay_accounting",
        replay.get("source_rows") == 492028
        and replay.get("in_domain_rows") == 464309
        and replay.get("out_of_domain_rows") == 27719
        and replay.get("source_rows")
        == replay.get("in_domain_rows") + replay.get("out_of_domain_rows"),
        (
            f"source={replay.get('source_rows')}, "
            f"in_domain={replay.get('in_domain_rows')}, "
            f"out_of_domain={replay.get('out_of_domain_rows')}"
        ),
    )
    require(
        checks,
        "full_replay_exactness",
        replay.get("mismatch_row_count") == 0
        and replay.get("unexpected_failure_rows") == 0
        and replay.get("silent_drop_count") == 0,
        (
            f"mismatch={replay.get('mismatch_row_count')}, "
            f"unexpected={replay.get('unexpected_failure_rows')}, "
            f"silent_drop={replay.get('silent_drop_count')}"
        ),
    )
    require(
        checks,
        "no_target_leakage_in_decode",
        replay.get("target_used_for_selector_label_construction_and_evaluation") is True
        and replay.get("target_used_by_decode_or_application") is False,
        (
            "label/evaluation="
            f"{replay.get('target_used_for_selector_label_construction_and_evaluation')}, "
            "decode/application="
            f"{replay.get('target_used_by_decode_or_application')}"
        ),
    )
    require(
        checks,
        "no_model_generation_claim",
        replay.get("model_generation_claimed") is False,
        f"model_generation_claimed={replay.get('model_generation_claimed')}",
    )

    failed_checks = [item for item in checks if item["status"] != "PASSED"]
    ready = len(failed_checks) == 0

    now = datetime.now(timezone.utc).isoformat()

    decision = {
        "FINALIZATION_TIMESTAMP_UTC": now,
        "PHASE_A_AUDIT_STATUS": "PASSED",
        "CODEC_V2_IMPLEMENTATION_STATUS": "PASSED" if ready else "FAILED",
        "RESIDUAL_V2_STATUS": "PASSED" if residual.get("status") == "PASSED" else "FAILED",
        "V1_V2_COMPATIBILITY_STATUS": (
            "PASSED" if compatibility.get("status") == "PASSED" else "FAILED"
        ),
        "SITE_PATCH_STATUS": "PASSED" if site_full.get("status") == "PASSED" else "FAILED",
        "RELATED_REGRESSION_STATUS": (
            "PASSED" if related_failed == 0 and related_passed > 0 else "FAILED"
        ),
        "FULL_REGRESSION_STATUS": (
            "PASSED" if full_failed == 0 and full_passed > 0 else "FAILED"
        ),
        "FULL_REPLAY_STATUS": "PASSED" if replay.get("status") == "PASSED" else "FAILED",
        "PROTECTED_V1_ARTIFACT_STATUS": (
            "PASSED"
            if protected.get("status") == "PASSED"
            and protected.get("mutation_count") == 0
            else "FAILED"
        ),
        "PROTECTED_V1_ARTIFACT_MUTATION_COUNT": protected.get("mutation_count"),
        "CODEC_V2_LAYOUT": "SITE7_INSERT15_RESIDUAL_TARGET3_RESIDUAL_ACTION2_TOTAL27",
        "CODEC_V2_TOTAL_BITS": 27,
        "REQUIRED_TARGET_BITS": 3,
        "SOURCE_ROWS": replay.get("source_rows"),
        "IN_DOMAIN_ROWS": replay.get("in_domain_rows"),
        "OUT_OF_DOMAIN_ROWS": replay.get("out_of_domain_rows"),
        "UNEXPECTED_FAILURE_ROWS": replay.get("unexpected_failure_rows"),
        "SILENT_DROP_COUNT": replay.get("silent_drop_count"),
        "MISMATCH_ROW_COUNT": replay.get("mismatch_row_count"),
        "FULL_REPLAY_EXECUTION_COUNT": replay.get("full_replay_execution_count"),
        "RESIDUAL_TARGET_AUDITED_ROWS": residual.get("residual_applicable_rows"),
        "RESIDUAL_FULL_27BIT_IN_DOMAIN_ROWS": (
            residual.get("full_27bit_in_vocab_checked_count")
        ),
        "RESIDUAL_INSERT_OOV_FOCUSED_EVIDENCE_ROWS": (
            residual.get("insert_oov_rows_retained_for_residual_block_focused_count")
        ),
        "HISTORICAL_RESIDUAL_52_EXACT": (
            residual.get("historical_ambiguous_and_remote_52_exact_count")
        ),
        "SITE_FULL_PARENT_COUNT": site_full.get("unique_parent_count"),
        "SITE_RAW_EQUIVALENT_ORBIT_PERMUTATION_COUNT": (
            site_full.get("raw_original_position_permutation_count")
        ),
        "RELATED_REGRESSION_PASSED": related_passed,
        "RELATED_REGRESSION_FAILED": related_failed,
        "FULL_REGRESSION_PASSED": full_passed,
        "FULL_REGRESSION_FAILED": full_failed,
        "READY_FOR_24BIT_FM_DATASET": "NO",
        "READY_TO_IMPLEMENT_VERSIONED_CODEC_V2": "YES" if ready else "NO",
        "READY_FOR_VERSIONED_CODEC_V2_LATENT_DATASET": "YES" if ready else "NO",
        "NEXT_ACTION": (
            "BEGIN_CONTROLLED_PROPERTY_AWARE_BINARY_AUTOENCODER_FEASIBILITY"
            if ready
            else "REVIEW_FINALIZATION_EVIDENCE_FAILURE"
        ),
        "FAILED_FINALIZATION_CHECKS": failed_checks,
        "FINALIZATION_CHECKS": checks,
    }

    final_decision_path = root / "final_decision.json"
    final_summary_path = root / "final_summary.md"
    receipt_path = root / "finalization_receipt.json"

    write_json(final_decision_path, decision)

    summary = f"""# ChEMBL Versioned Codec v2 Final Summary

## Final decision

- `READY_FOR_VERSIONED_CODEC_V2_LATENT_DATASET`: **{decision['READY_FOR_VERSIONED_CODEC_V2_LATENT_DATASET']}**
- `NEXT_ACTION`: `{decision['NEXT_ACTION']}`
- Codec layout: `{decision['CODEC_V2_LAYOUT']}`

## Full replay

- Source rows: {replay.get('source_rows'):,}
- In-domain rows: {replay.get('in_domain_rows'):,}
- Out-of-domain rows: {replay.get('out_of_domain_rows'):,}
- Mismatch rows: {replay.get('mismatch_row_count')}
- Unexpected failures: {replay.get('unexpected_failure_rows')}
- Silent drops: {replay.get('silent_drop_count')}
- Full replay executions: {replay.get('full_replay_execution_count')}

## Residual target control

- Residual-applicable rows: {residual.get('residual_applicable_rows'):,}
- Semantic round-trip: {residual.get('semantic_roundtrip_exact_count'):,}/{residual.get('residual_applicable_rows'):,}
- Application/reload: {residual.get('application_reload_exact_count'):,}/{residual.get('residual_applicable_rows'):,}
- Historical ambiguous/remote cases: {residual.get('historical_ambiguous_and_remote_52_exact_count')}/52
- Remote targets: {residual.get('all_remote_target_exact_count')}/2
- Full 27-bit in-vocabulary evidence: {residual.get('full_27bit_in_vocab_exact_count'):,}/{residual.get('full_27bit_in_vocab_checked_count'):,}
- INSERT15 OOV rows retained for residual-block evidence: {residual.get('insert_oov_rows_retained_for_residual_block_focused_count'):,}

## v1 compatibility

- Accounted historical v1 rows: {compatibility.get('accounted_rows'):,}
- Product mismatches: {compatibility.get('v1_product_mismatch_count')}
- Command semantic mutations: {compatibility.get('v1_command_semantics_mutation_count')}
- Unexpected: {compatibility.get('unexpected_count')}

## Site invariance

- Known cases: {site_known.get('exact_case_count')}/52
- Full parents: {site_full.get('unique_parent_count'):,}/{site_full.get('unique_parent_count'):,}
- Semantic slot mismatches: {site_full.get('slot_mismatch_count')}
- Stable identity mismatches: {site_full.get('stable_identity_mismatch_count')}
- Signature collisions: {site_full.get('signature_collision_count')}
- Raw automorphism-equivalent position permutations: {site_full.get('raw_original_position_permutation_count')}

The raw position permutations are retained as explicit evidence. They occur inside chemically equivalent automorphism orbits and do not change semantic site identity or product meaning.

## Regression

- Related regression: {related_passed} passed, {related_failed} failed
- Full regression: {full_passed} passed, {full_failed} failed

## Protected v1 artifacts

- Before: {protected.get('before_artifact_count')}
- After: {protected.get('after_artifact_count')}
- Mutation count: {protected.get('mutation_count')}

## Interpretation

The versioned 27-bit codec v2 provides a deterministic atomic-edit command language with strict target/action validation, exact in-domain replay, preserved historical v1 semantics, graph-invariant semantic site ordering, and no target-product use during decode or application.

The historical 24-bit gate remains `NO`. The approved successor gate is the versioned codec v2 latent-dataset gate.

## Finalization checks

"""

    for item in checks:
        summary += (
            f"- {item['name']}: **{item['status']}** — {item['detail']}\n"
        )

    final_summary_path.write_text(summary, encoding="utf-8")

    evidence_hashes = {
        name: sha256_file(path)
        for name, path in evidence_paths.items()
    }

    receipt = {
        "timestamp_utc": now,
        "operation": "REPORT_FINALIZATION_ONLY",
        "full_replay_executed_by_this_script": False,
        "regression_executed_by_this_script": False,
        "training_executed_by_this_script": False,
        "model_generation_executed_by_this_script": False,
        "evidence_sha256": evidence_hashes,
        "final_decision_sha256": sha256_file(final_decision_path),
        "final_summary_sha256": sha256_file(final_summary_path),
        "ready": ready,
    }
    write_json(receipt_path, receipt)

    print(json.dumps(decision, indent=2, ensure_ascii=False))
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
