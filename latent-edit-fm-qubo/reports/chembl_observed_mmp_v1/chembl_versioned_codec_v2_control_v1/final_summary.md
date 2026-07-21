# ChEMBL Versioned Codec v2 Residual-Target Selector and Site-Invariance Control v1

1. **Existing v1 state:** historical `READY_FOR_24BIT_FM_DATASET=NO`; v1 was not modified.
2. **Artifact preservation:** PASSED; protected mutation count 0.
3. **Residual target audit scale:** 3,252 E/Z rows from 492,028 source rows.
4. **Target multiplicity:** maximum raw 6; maximum distinct product-producing class 6.
5. **Remote targets:** 2; maximum attachment-relative distance 3.
6. **Required target bits:** 3.
7. **Selected v2 layout:** not fixed. The data requires 3 selector bits, reaching the explicit approval boundary.
8. **Target ordering contract:** audited stable site-relative full-product target keys; implementation manifest not created.
9. **Residual v2 focused:** not run.
10. **Existing 52 failures:** not reclassified or removed; v2 resolution was not run.
11. **Remote target resolution:** grammar audited; codec resolution not run.
12. **v1 to v2 compatibility:** not run.
13. **Site known cases:** not run because residual v2 prerequisite did not pass.
14. **Site 129,295 full invariance:** not run.
15. **Regression:** related/full not run.
16. **Full replay:** not run; the one permitted replay was not consumed.
17. **Coverage change:** not measured; historical v1 accounting remains 464,261 in-domain / 27,767 out-of-domain.
18. **Invalid-state rejection:** not run because no v2 layout was fixed.
19. **Deterministic checksum:** protected v1 artifacts preserved; v2 replay checksum not generated.
20. **Deviation:** The data requires 3 selector bits, reaching the explicit approval boundary.
21. **Final gate:** `READY_FOR_VERSIONED_CODEC_V2_LATENT_DATASET=NO`.
22. **Next allowed step:** `REVIEW_TARGET_MULTIPLICITY_CAPACITY`.
