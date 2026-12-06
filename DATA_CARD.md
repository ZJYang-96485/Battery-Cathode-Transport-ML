# Dataset and model contract

Target: nonspin-PBE sampled-profile max-minus-min energy range, eV. Population: 1,681 LiTraj profiles, 867 literal MP parent IDs, 826 coordinate groups, 594 connected host-composition groups, one source/protocol class, zero Na labels. Family annotations are unavailable. No target saddle geometry, evidence classifications or IDs are predictive inputs.

The CSV, embeddings, groups, split manifests and feature registry are copied unchanged from the qualified 22N population; their original hashes are recorded. Endpoint graph features use symmetric means and absolute differences. Neural output is nonnegative via softplus. This is a constrained readout, not a transport PDE/PINN.

BVSE assistance requires an independently generated exact-paired preconditioner for the query. Proposed hop and endpoint geometry are required; arbitrary formulas are not valid queries. A new material needs descriptor/embedding generation and applicability checks beyond this cached-input release.

Shared host/coordinate components cannot cross outer test boundaries. Inner configuration and epoch selection fit training partitions only. The source is not independently replicated, so group holdout does not demonstrate source-held-out transport accuracy.

Data-to-model runs can be reproduced using the provided inputs; reconstructing the original DFT paths or published bulk representations requires the corresponding upstream sources/encoder environment. No raw physical calculation, synthetic barrier label, unmatched UMA merge or conductivity conversion is performed.
