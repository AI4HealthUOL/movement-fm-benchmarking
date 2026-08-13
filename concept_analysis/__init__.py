"""
Concept-based alignment analysis for foundation models on wearable sensor data.

Uses NLMCD-ALIGN (Vielhaben, Strodthoff et al.) to discover nonlinear concept
manifolds in model representations and compare them across models.

Modules:
    extract_features    - Extract backbone features from pretrained FM models
    concept_discovery   - NLMCD concept discovery (UMAP + HDBSCAN)
    concept_alignment   - Concept-Based Alignment (CBA) between model pairs
    run_concept_analysis - CLI orchestration script
"""
