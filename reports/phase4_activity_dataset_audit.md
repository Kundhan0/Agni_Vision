# Agni Map Vision AI — Phase 4 Activity Dataset Audit

## 1. Inspected Local Datasets (`agni-vision-data`)
- **`Bingsu/Human_Action_Recognition` (`Apache 2.0`, 4,000 images):** Static lifestyle images (`calling`: 2,120; `using_laptop`: 155; `sleeping`: 149; `hugging`: 147; `clapping`: 140; `eating`: 139; `sitting`: 135; `cycling`: 134; `drinking`: 133; `texting`: 132; `fighting`: 128; `running`: 127; `laughing`: 126; `listening_to_music`: 122; `dancing`: 113). **Not suitable** for temporal factory activity classification.
- **`jjldo21/IndustrialDetectionStaticCameras` (`MIT`, `video5` CCTV sequence):** Provides real factory CCTV frames with worker bounding boxes, but lacks temporal activity or posture ground-truth labels.

## 2. Architecture Decision
- Because labeled temporal industrial video datasets (`MEVA`, `Kinetics-400` industrial subset) are not yet collected, Phase 4 uses **pretrained `yolo11n-pose.pt` + multi-frame `TemporalAnalyzer` + rule-based spatial/kinematic classification (`Phase4ActivityClassifier`)** rather than training an ungrounded classifier on static lifestyle images.
- A structured, labeled 11-clip temporal pose-sequence evaluation benchmark was created in `evaluation/evaluate_activity.py` to test all 9 target activities, partial occlusion, and angle variation without fabricating real-CCTV accuracy metrics.
