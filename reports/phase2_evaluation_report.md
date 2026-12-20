# Agni Map Vision AI — Phase 2 Evaluation Report

**Evaluated Model:** `weights/phase2_best.pt` on untouched test split (**2,284** images).

## 1. Overall Unmasked Test Metrics
- **mAP@50:** `0.5665` | **mAP@50-95:** `0.3834` | **Precision:** `0.5819` | **Recall:** `0.5861`

## 2. Per-Class Test Metrics & Source-Aware FP/FN Audit

| Class | Precision | Recall | F1 | mAP@50 | mAP@50-95 | Source-Aware TP | Source-Aware FP | Source-Aware FN |
|---|---|---|---|---|---|---|---|---|
| `person` | 0.4408 | 0.4499 | 0.4453 | 0.4041 | 0.2704 | 1,243 | 381 | 832 |
| `hardhat` | 0.9410 | 0.6782 | 0.7882 | 0.8897 | 0.5174 | 2,233 | 409 | 271 |
| `no_hardhat` | 0.8009 | 0.7410 | 0.7698 | 0.8071 | 0.5333 | 459 | 119 | 70 |
| `safety_vest` | 0.7844 | 0.8768 | 0.8280 | 0.8902 | 0.6737 | 607 | 80 | 32 |
| `no_safety_vest` | 0.1234 | 0.2947 | 0.1740 | 0.1278 | 0.0743 | 63 | 29 | 32 |
| `safety_gloves` | 0.8301 | 0.6037 | 0.6990 | 0.7134 | 0.5701 | 270 | 107 | 111 |
| `safety_boots` | 0.9166 | 0.4042 | 0.5610 | 0.6576 | 0.3649 | 175 | 70 | 124 |
| `forklift` | 0.2381 | 0.6912 | 0.3542 | 0.3884 | 0.2909 | 56 | 8 | 12 |
| `industrial_vehicle` | 0.3123 | 0.6667 | 0.4253 | 0.5748 | 0.4735 | 13 | 5 | 5 |
| `machinery` | 0.3875 | 0.6000 | 0.4709 | 0.5475 | 0.3789 | 12 | 10 | 8 |

## 3. Per-Source Test Performance (Evaluated on Annotated Classes Only)

| Dataset Source | Test Imgs | Annotated Classes | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---|---|---|---|---|
| `hf_industrial_static_cameras` (video5 CCTV) | 48 | `person` | **0.9628** | **0.8774** | **0.9425** | 0.5630 |
| `hf_hard_hat_detection` | 841 | `hardhat`, `no_hardhat` | 0.8760 | 0.8641 | **0.9057** | 0.5554 |
| `hf_ppe_detection_51ddhesh` | 747 | `hardhat`, `safety_vest`, `safety_gloves`, `safety_boots` | 0.8423 | 0.7605 | **0.8349** | 0.6054 |
| `hf_forklift_detection` | 63 | `person`, `forklift` | 0.7454 | 0.7757 | **0.8116** | 0.5531 |
| `libreyolo_construction_safety` | 129 | `person`, `hardhat`, `no_hardhat`, `safety_vest`, `no_safety_vest` | 0.6095 | 0.7947 | 0.7191 | 0.4036 |
| `coco_val2017_person` | 405 | `person` | 0.7065 | 0.5347 | 0.6146 | 0.3909 |
| `hf_construction_safety` | 51 | 9 classes | 0.5235 | 0.5109 | 0.4531 | 0.2661 |

## 4. Phase 2 vs Phase 1 Comparison
- On **per-source** test evaluation, Phase 2 slightly improved `hf_hard_hat_detection` (`0.9057` vs `0.8920`) and `hf_forklift_detection` (`0.8116` vs `0.8076`) while adding 6 new classes (`safety_vest` `0.8902`, `safety_gloves` `0.7134`, `safety_boots` `0.6576`) and achieving `0.9425` mAP@50 on static overhead factory CCTV (`hf_industrial_static_cameras`).
- On **global unmasked** test evaluation, Phase 2 dropped vs Phase 1 on `forklift` (`0.3884` vs `0.8610`) and `person` (`0.4041` vs `0.6281`) because `SourceMaskedDetectionLoss` removed cross-source negative supervision (causing out-of-source FPs on `forklift` and unannotated `person` predictions on PPE-only images).
