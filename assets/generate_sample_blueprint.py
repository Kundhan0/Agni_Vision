#!/usr/bin/env python3
"""Generates a clearly labeled SYNTHETIC SAMPLE factory floor blueprint (1200x800 px = 60m x 40m)."""

from pathlib import Path
import cv2
import numpy as np


def generate(out_path: str = "assets/sample_factory_blueprint.png") -> Path:
    w, h = 1200, 800
    img = np.full((h, w, 3), 245, dtype=np.uint8)

    # Architectural grid (every 40 px = 2 meters)
    for x in range(0, w, 40):
        cv2.line(img, (x, 0), (x, h), (225, 228, 232), 1)
    for y in range(0, h, 40):
        cv2.line(img, (0, y), (w, y), (225, 228, 232), 1)

    # Outer factory walls
    cv2.rectangle(img, (40, 40), (1160, 760), (40, 45, 55), 4)

    # Rooms / functional areas
    areas = [
        ((60, 60), (420, 340), (235, 240, 250), "MACHINERY BAY (CNC / PRESS)"),
        ((440, 60), (760, 340), (230, 245, 235), "STORAGE & CHEMICAL CONTAINERS"),
        ((780, 60), (1140, 340), (235, 230, 248), "FURNACE RESTRICTED ZONE"),
        ((60, 360), (760, 540), (250, 245, 225), "FORKLIFT AISLE & LOGISTICS"),
        ((780, 360), (1140, 540), (252, 235, 235), "ELECTRICAL ROOM"),
        ((60, 560), (920, 740), (235, 248, 240), "WORKER WALKWAY"),
        ((940, 560), (1140, 740), (225, 245, 255), "EMERGENCY EXIT & ASSEMBLY"),
    ]
    for (x1, y1), (x2, y2), fill, title in areas:
        cv2.rectangle(img, (x1, y1), (x2, y2), fill, -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), (100, 110, 125), 2)
        cv2.putText(img, title, (x1 + 12, y1 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (40, 45, 55), 2)

    cv2.putText(
        img,
        "AGNI MAP - SYNTHETIC SAMPLE FACTORY BLUEPRINT (BUILDING A / FLOOR 1 | 60m x 40m)",
        (45, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (30, 40, 60),
        2,
    )

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), img)
    return p


if __name__ == "__main__":
    out = generate()
    print("Generated:", out)
