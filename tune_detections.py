"""Part IV (better detector): confidence threshold and minimum box height of YOLO26x detections.

Usage: uv run tune_detections.py      -> results/detections.md
Starts from det/yolo26x_raw (all detections with confidence >= 0.05, made by
`uv run detect.py --conf 0.05 --name yolo26x_raw`) and keeps those above a confidence
threshold and a minimum height. Each setting is scored with TrackEval, with the Kalman tracker
of Part II and the tuned Kalman tracker. det/yolo26x = confidence >= 0.7, no minimum height.
"""
import os

import evaluate
import main
from main import Box
from tune import set_params

evaluate.TIMING_REPEATS = 1   # speed is not the point here
np = evaluate.np

RAW = os.path.join(main.SEQ_DIR, "det", "yolo26x_raw", "det.txt")
CONFIDENCES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
MIN_HEIGHTS = [0, 60, 90, 120, 150]   # pixels, tested with the confidence of det/yolo26x
CONFIDENCE_USED = 0.7
TRACKERS = {"Kalman (Part II)": (0.3, 5, 1.0, 5.0),   # iou threshold, max missed, std_acc, std_meas
            "Kalman tuned": (0.2, 30, 0.5, 10.0)}


def load_raw() -> list[tuple[int, Box, float]]:
    """(frame, box, confidence) of every raw detection, in the file order."""
    rows = []
    for line in open(RAW):
        values = line.split(",")
        rows.append((int(values[0]), tuple(float(v) for v in values[2:6]), float(values[6])))
    return rows


def keep(rows: list[tuple[int, Box, float]], min_conf: float, min_height: float) -> dict[int, list[Box]]:
    detections = {}
    for frame, box, conf in rows:
        if conf >= min_conf and box[3] >= min_height:
            detections.setdefault(frame, []).append(box)
    return detections


def score(output: dict, name: str) -> str:
    res = output[name]["COMBINED_SEQ"]["pedestrian"]
    return (f"{100 * np.mean(res['HOTA']['HOTA']):.2f} | {100 * np.mean(res['HOTA']['DetA']):.2f} "
            f"| {100 * np.mean(res['HOTA']['AssA']):.2f} | {res['CLEAR']['IDSW']}")


def main_tune() -> None:
    rows = load_raw()
    settings = [(conf, 0) for conf in CONFIDENCES] + [(CONFIDENCE_USED, h) for h in MIN_HEIGHTS if h > 0]
    names = {}
    for conf, height in settings:
        detections = keep(rows, conf, height)
        for tracker, params in TRACKERS.items():
            set_params(*params)
            name = f"{tracker}_y26_c{conf}_h{height}"
            evaluate.run_and_save(f"y26_c{conf}_h{height}", tracker, True, detections=detections)
            names[(conf, height, tracker)] = name
    output = evaluate.evaluate(list(names.values()))

    header = " | ".join(f"{t} HOTA | DetA | AssA | IDSW" for t in TRACKERS)
    lines = [f"| Min confidence | Min height | Detections | {header} |", "|---" * (3 + 4 * len(TRACKERS)) + "|"]
    for conf, height in settings:
        n = sum(len(boxes) for boxes in keep(rows, conf, height).values())
        cells = " | ".join(score(output, names[(conf, height, t)]) for t in TRACKERS)
        lines.append(f"| {conf} | {height} | {n} | {cells} |")

    text = "\n".join(lines)
    print(text)
    with open(os.path.join(evaluate.RESULTS_DIR, "detections.md"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main_tune()
