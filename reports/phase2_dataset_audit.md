# Agni Map Vision AI — Phase 2 Dataset Audit & Sources

## 1. Verified Dataset Sources (All Commercial-Friendly)

| Source ID | Source / URL | License | Clean Images (Train/Val/Test) | Annotated Classes Used |
|---|---|---|---|---|
| `coco_val2017_person` | COCO 2017 Val (`cocodataset.org`) | CC BY 4.0 | 2,693 (1,885 / 403 / 405) | `person` |
| `hf_forklift_detection` | `keremberke/forklift-object-detection` | CC BY 4.0 | 420 (294 / 63 / 63) | `person`, `forklift` |
| `hf_hard_hat_detection` | `keremberke/hard-hat-detection` | CC BY 4.0 | 5,598 (3,918 / 839 / 841) | `hardhat`, `no_hardhat` |
| `hf_construction_safety` | `keremberke/construction-safety-object-detection` | CC BY 4.0 | 330 (230 / 49 / 51) | `person`, `hardhat`, `no_hardhat`, `safety_vest`, `no_safety_vest`, `safety_gloves`, `safety_boots`, `industrial_vehicle`, `machinery` |
| `libreyolo_construction_safety` | `LibreYOLO/construction-safety-gsnvb` | CC BY 4.0 | 860 (602 / 129 / 129) | `person`, `hardhat`, `no_hardhat`, `safety_vest`, `no_safety_vest` |
| `hf_ppe_detection_51ddhesh` | `51ddhesh/PPE_Detection` | CC BY 4.0 | 4,971 (3,479 / 745 / 747) | `hardhat`, `safety_vest`, `safety_gloves`, `safety_boots` |
| `hf_industrial_static_cameras` | `jjldo21/IndustrialDetectionStaticCameras` | MIT | 317 (194 / 75 / 48) | `person` (1/10 subsampled, **video-level split**: video1–3 train, video4 val, video5 test) |

## 2. Deduplication, Class Counts & Excluded Classes
- **Duplicates Removed (cross-corpus `pHash`):** **1,654**
- **Total Clean Images:** **15,189** (`10,602` train / `2,303` val / `2,284` test) with **0** corrupt images and **0** cross-split leakage.
- **Kept Bounding Boxes (10 classes):**
  - `person`: 13,885 | `hardhat`: 17,028 | `no_hardhat`: 3,557 | `safety_vest`: 4,412 | `no_safety_vest`: 671
  - `safety_gloves`: 2,490 | `safety_boots`: 1,910 | `forklift`: 458 | `industrial_vehicle`: 181 | `machinery`: 110
- **Excluded Target Classes (Suitable Commercial Data Unavailable):**
  - `electrical_panel`: `sriom1/electrical-panels-dataset` is 9 GB with `license=None`.
  - `chemical_container`: Open Images V7 val has only 41 mixed `Barrel` images.
  - `fire_extinguisher`: Not in Open Images V7 boxable 600 classes; `SmartQHSE` HF repo has no images.
  - `obstacle`: No suitable public industrial floor-obstacle dataset found.
