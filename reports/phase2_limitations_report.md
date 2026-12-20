# Agni Map Vision AI — Phase 2 Limitations & Recommendations

1. **Out-of-Source False Positives from Full Class Masking:**
   - Masking out all unannotated classes per image prevented treating unannotated `person` or `hardhat` objects as background, but simultaneously eliminated negative examples for rare classes (`forklift` in only 294 train images; `no_safety_vest` in 671 boxes; `machinery` in 110 boxes; `industrial_vehicle` in 181 boxes).
   - As a result, global unmasked precision is low for `forklift` (`0.2381`), `no_safety_vest` (`0.1234`), `industrial_vehicle` (`0.3123`), and `machinery` (`0.3875`), even though `hf_forklift_detection` source-specific mAP@50 is `0.8116` (`TP=56`, `FP=8`).
   - **Recommendation:** Use weighted partial negative sampling (e.g., `0.1` negative weight on unannotated classes or hard-negative mining) or keep separate specialized detectors (PPE model + General Object/Vehicle model as in `backend/models/`) for production deployment.

2. **Missing Target Classes (Not Trained):**
   - `electrical_panel`, `chemical_container`, `fire_extinguisher`, and `obstacle` remain unsupported due to lack of compact, commercially licensed datasets.

3. **Limited Industrial Machinery & Vehicle Diversity:**
   - `machinery` (110 boxes) and `industrial_vehicle` (181 boxes) come solely from `hf_construction_safety` (outdoor excavators/dump trucks) rather than indoor factory CNC/presses/AGVs.

4. **Non-Production Status:**
   - Neither Phase 1 nor Phase 2 is production-ready without site-specific factory CCTV fine-tuning and human-in-the-loop review.
