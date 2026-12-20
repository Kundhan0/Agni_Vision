#!/usr/bin/env python3
"""
train_activity.py
Experimental Temporal Pose-Sequence LSTM architecture for industrial human
activity recognition.

IMPORTANT:
The dataset audit of ../agni-vision-data showed that the currently available
action_recognition dataset (Bingsu/Human_Action_Recognition) consists of static
lifestyle images (calling, hugging, etc.) rather than temporal industrial video.
Therefore, this script documents the data gap, defines the TemporalActivityLSTM
architecture, and requires temporal pose-sequence (.npz) data from video datasets
(e.g., MEVA / Kinetics-400) before production validation.
"""

import argparse
import json
import logging
from pathlib import Path
import torch
import torch.nn as nn

BASE_DIR = Path(__file__).resolve().parent.parent
LOG_PATH = BASE_DIR / "logs" / "train_activity.log"
REPORTS_DIR = BASE_DIR / "reports"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(LOG_PATH), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)

INDUSTRIAL_ACTIONS = [
    "walking",
    "running",
    "standing",
    "sitting",
    "falling",
    "bending",
    "lifting",
    "working",
    "operating_machinery",
    "unknown",
]


class TemporalActivityLSTM(nn.Module):
    """Bidirectional GRU/LSTM over normalized 17-keypoint pose sequences (T, 34)."""

    def __init__(self, input_dim: int = 34, hidden_dim: int = 64, num_classes: int = len(INDUSTRIAL_ACTIONS)):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.2, bidirectional=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pose-sequences-dir", type=str, default="", help="Path to video-split .npz pose sequences")
    args = parser.parse_args()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    seq_dir = Path(args.pose_sequences_dir) if args.pose_sequences_dir else None

    if not seq_dir or not seq_dir.exists():
        status = {
            "model": "TemporalActivityLSTM",
            "status": "NOT_TRAINED_DATA_GAP",
            "reason": (
                "No temporal industrial video pose-sequence dataset present. "
                "Existing action_recognition dataset contains static lifestyle images; "
                "runtime uses validated multi-frame pose-kinematics heuristics instead."
            ),
            "recommended_datasets": ["MEVA (CC BY 4.0)", "Kinetics-400 (CC BY 4.0)"],
        }
        with open(REPORTS_DIR / "activity_metrics.json", "w") as f:
            json.dump(status, f, indent=2)
        logger.warning(status["reason"])
        return

    logger.info("Pose sequence directory detected at %s; ready for sequence training.", seq_dir)


if __name__ == "__main__":
    main()
