# Agni Map Vision AI — Phase 1 Limitations Report

1. **Cross-Dataset Partial Annotation Bias (`person` Recall = `0.5184`):**
   - `hf_hard_hat_detection` (62.8% of the merged training corpus) annotates `hardhat` and `no_hardhat` only, omitting `person` bounding boxes even when workers are clearly visible.
   - Consequently, training a single detector on the merged corpus treats unlabeled workers in `hf_hard_hat_detection` as background for the `person` class, suppressing `person` recall on `coco_val2017_person` (`0.5518`) and generating apparent false positives (`340` `person` FPs) on test images from `hf_hard_hat_detection`.
   - **Mitigation:** Either pseudo-label `person` boxes on `hf_hard_hat_detection` with human verification, or run a two-head/masked-loss training scheme where non-annotated classes in a source are ignored in loss computation.

2. **Domain & Background Generalization:**
   - `coco_val2017_person` consists of general street/indoor/sports imagery rather than industrial factory CCTV.
   - `hf_construction_safety` test recall is `0.3983` (mAP@50 `0.4836`), indicating sensitivity to complex multi-object worksite scenes and small distant targets.
   - Overhead factory CCTV angles, low-light/glare, and motion blur are underrepresented.

3. **Limited Forklift Diversity & Class Coverage:**
   - Only `458` total `forklift` instances (`63` test images, `75` GT boxes) exist across the corpus, which is insufficient for production warehouse/factory deployment across diverse vehicle types and camera viewpoints.
   - Required future classes (`safety_vest`, `safety_gloves`, `safety_boots`, `machinery`, `electrical_panel`, `chemical_container`, `fire_extinguisher`, `obstacle`) are **not** included in Phase 1 due to missing/insufficient training data.

4. **Advisory Scope:**
   - Phase 1 is **not production-ready** for automated safety enforcement based solely on aggregate metrics (`mAP@50 = 0.8173`). It requires site-specific CCTV calibration, pseudo-label cleanup for `person`, and human-in-the-loop review.
