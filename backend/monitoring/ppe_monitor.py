def _box_intersection_over_ppe(person_box: dict, ppe_box: dict) -> float:
    ix1 = max(person_box["x1"], ppe_box["x1"])
    iy1 = max(person_box["y1"], ppe_box["y1"])
    ix2 = min(person_box["x2"], ppe_box["x2"])
    iy2 = min(person_box["y2"], ppe_box["y2"])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    ppe_area = max(1.0, (ppe_box["x2"] - ppe_box["x1"]) * (ppe_box["y2"] - ppe_box["y1"]))
    return inter / ppe_area


class PPEMonitor:
    """
    Cautiously associates PPE detections (hardhat, no_hardhat, safety_vest, etc.)
    with tracked workers using overlap containment.
    """

    def __init__(self, overlap_thresh: float = 0.25, check_vest: bool = True, check_gloves: bool = False, check_boots: bool = False):
        self.overlap_thresh = overlap_thresh
        self.check_vest = check_vest
        self.check_gloves = check_gloves
        self.check_boots = check_boots

    def evaluate(self, people: list[dict], ppe_detections: list[dict]) -> list[dict]:
        observations = []
        for p in people:
            pb = p["bbox"]
            # Expand person box slightly at top for helmet containment
            head_expanded = {
                "x1": pb["x1"] - 10,
                "y1": max(0.0, pb["y1"] - 25),
                "x2": pb["x2"] + 10,
                "y2": pb["y2"],
            }
            hardhat_state = "UNKNOWN"
            vest_state = "NOT_MONITORED" if not self.check_vest else "UNKNOWN"
            best_conf = 0.0

            for d in ppe_detections:
                if _box_intersection_over_ppe(head_expanded, d["bbox"]) >= self.overlap_thresh:
                    cname = d["class_name"]
                    if cname == "hardhat":
                        hardhat_state = "COMPLIANT"
                        best_conf = max(best_conf, d["confidence"])
                    elif cname == "no_hardhat" and hardhat_state != "COMPLIANT":
                        hardhat_state = "MISSING"
                        best_conf = max(best_conf, d["confidence"])
                    elif cname == "safety_vest" and self.check_vest:
                        vest_state = "COMPLIANT"
                        best_conf = max(best_conf, d["confidence"])
                    elif cname == "no_safety_vest" and self.check_vest and vest_state != "COMPLIANT":
                        vest_state = "MISSING"
                        best_conf = max(best_conf, d["confidence"])

            p["ppe_status"] = {"hardhat": hardhat_state, "safety_vest": vest_state}
            if hardhat_state == "MISSING":
                observations.append({
                    "tracking_id": p["label"],
                    "ppe_item": "hardhat",
                    "confidence": best_conf,
                    "description": f"PPE observation ({p['label']}): Hardhat not detected (no_hardhat).",
                    "severity": "WARNING",
                })
            if vest_state == "MISSING":
                observations.append({
                    "tracking_id": p["label"],
                    "ppe_item": "safety_vest",
                    "confidence": best_conf,
                    "description": f"PPE observation ({p['label']}): Safety vest not detected.",
                    "severity": "WARNING",
                })
        return observations
