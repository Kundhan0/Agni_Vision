#!/usr/bin/env python3
"""
evaluate.py
Aggregates evaluation results from detection, PPE, and activity models into
reports/evaluation_report.md and verifies confusion matrix / PR curve artifacts.
"""

import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = BASE_DIR / "reports"


def load_json(path: Path):
    if path.exists():
        return json.loads(path.read_text())
    return None


def main():
    det = load_json(REPORTS_DIR / "detection_metrics.json")
    ppe = load_json(REPORTS_DIR / "ppe_metrics.json")
    act = load_json(REPORTS_DIR / "activity_metrics.json")

    lines = ["# Agni Map Industrial Vision AI — Model Evaluation Report\n"]

    for title, data, run_name in [
        ("Object Detection (`model_weights/detection/best.pt`)", det, "detection_test_eval"),
        ("PPE Detection (`model_weights/ppe/best.pt`)", ppe, "ppe_test_eval"),
    ]:
        lines.append(f"## {title}\n")
        if data:
            m = data["test_metrics"]
            lines.append(f"- **Status:** {data['status']} (`{data['model_base']}`, {data['epochs']} epochs)")
            lines.append(f"- **Split Counts:** {data['split_counts']}")
            lines.append(f"- **Test mAP@50:** {m['mAP50']:.4f}")
            lines.append(f"- **Test mAP@50-95:** {m['mAP50_95']:.4f}")
            lines.append(f"- **Test Precision:** {m['precision']:.4f}")
            lines.append(f"- **Test Recall:** {m['recall']:.4f}")
            eval_dir = BASE_DIR / "runs" / run_name
            plots = (
                [p.name for p in eval_dir.glob("*.svg")] + [p.name for p in eval_dir.glob("*.png")]
                if eval_dir.exists()
                else []
            )
            lines.append(f"- **Generated Curves/Matrices (`runs/{run_name}`):** {', '.join(sorted(plots)) or 'None'}\n")
        else:
            lines.append("- Not yet evaluated.\n")

    lines.append("## Activity Recognition (`TemporalActivityLSTM`)\n")
    if act:
        lines.append(f"- **Status:** {act.get('status')}")
        lines.append(f"- **Notes:** {act.get('reason')}\n")

    (REPORTS_DIR / "evaluation_report.md").write_text("\n".join(lines))
    print("Wrote reports/evaluation_report.md")


if __name__ == "__main__":
    main()
