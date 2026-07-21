# ChEMBL Versioned Codec v2 Final Summary

## Final decision

- `READY_FOR_VERSIONED_CODEC_V2_LATENT_DATASET`: **YES**
- `NEXT_ACTION`: `BEGIN_CONTROLLED_PROPERTY_AWARE_BINARY_AUTOENCODER_FEASIBILITY`
- Codec layout: `SITE7_INSERT15_RESIDUAL_TARGET3_RESIDUAL_ACTION2_TOTAL27`

## Full replay

- Source rows: 492,028
- In-domain rows: 464,309
- Out-of-domain rows: 27,719
- Mismatch rows: 0
- Unexpected failures: 0
- Silent drops: 0
- Full replay executions: 1

## Residual target control

- Residual-applicable rows: 3,252
- Semantic round-trip: 3,252/3,252
- Application/reload: 3,252/3,252
- Historical ambiguous/remote cases: 52/52
- Remote targets: 2/2
- Full 27-bit in-vocabulary evidence: 2,703/2,703
- INSERT15 OOV rows retained for residual-block evidence: 549

## v1 compatibility

- Accounted historical v1 rows: 464,261
- Product mismatches: 0
- Command semantic mutations: 0
- Unexpected: 0

## Site invariance

- Known cases: 52/52
- Full parents: 129,295/129,295
- Semantic slot mismatches: 0
- Stable identity mismatches: 0
- Signature collisions: 0
- Raw automorphism-equivalent position permutations: 4

The raw position permutations are retained as explicit evidence. They occur inside chemically equivalent automorphism orbits and do not change semantic site identity or product meaning.

## Regression

- Related regression: 155 passed, 0 failed
- Full regression: 727 passed, 0 failed

## Protected v1 artifacts

- Before: 123
- After: 123
- Mutation count: 0

## Interpretation

The versioned 27-bit codec v2 provides a deterministic atomic-edit command language with strict target/action validation, exact in-domain replay, preserved historical v1 semantics, graph-invariant semantic site ordering, and no target-product use during decode or application.

The historical 24-bit gate remains `NO`. The approved successor gate is the versioned codec v2 latent-dataset gate.

## Finalization checks

- residual_status: **PASSED** — status=PASSED
- residual_semantic_roundtrip: **PASSED** — 3252/3252
- residual_application_reload: **PASSED** — 3252/3252
- residual_historical_52: **PASSED** — 52/52
- residual_remote_targets: **PASSED** — 2/2
- residual_invalid_and_fallback_zero: **PASSED** — invalid=0, fallback=0, unexpected=0
- v1_v2_compatibility: **PASSED** — accounted=464261, product_mismatch=0, semantic_mutation=0, unexpected=0
- site_known_cases: **PASSED** — exact=52/52, slot=52/52
- site_full_invariance: **PASSED** — parents=129295, failure=0, semantic_slot_mismatch=0, raw_equivalent_permutations=4
- related_regression: **PASSED** — passed=155, failed=0
- full_regression: **PASSED** — passed=727, failed=0
- protected_v1_artifacts: **PASSED** — before=123, after=123, mutation=0
- full_replay_status: **PASSED** — status=PASSED
- full_replay_single_execution: **PASSED** — execution_count=1
- full_replay_accounting: **PASSED** — source=492028, in_domain=464309, out_of_domain=27719
- full_replay_exactness: **PASSED** — mismatch=0, unexpected=0, silent_drop=0
- no_target_leakage_in_decode: **PASSED** — label/evaluation=True, decode/application=False
- no_model_generation_claim: **PASSED** — model_generation_claimed=False
