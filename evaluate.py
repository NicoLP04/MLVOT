"""Parts III-IV: compare the trackers with TrackEval (HOTA, IDF1, IDSW, FPS).

IoU (Part I), Kalman (Part II) and the final appearance tracker (Part IV, the defaults of
`main.py --tracker appearance`), on the same detections.

Usage: uv run evaluate.py
On a hybrid CPU, keep the tracking on the performance cores for a stable FPS (scores do
not change): taskset -c 0-3 uv run evaluate.py   (cores 0-3 = performance cores of the i7-1255U)
Needs TrackEval cloned next to this file:
    git clone https://github.com/JonathonLuiten/TrackEval.git
"""
import os
import sys
import time

import cv2
import numpy as np

# TrackEval was written for old NumPy: restore the aliases removed in NumPy 1.24
# (only the missing ones: NumPy 2 has np.bool again and uses it internally)
for name, python_type in (("float", float), ("int", int), ("bool", bool), ("object", object)):
    if name not in vars(np):
        setattr(np, name, python_type)

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "TrackEval"))
import trackeval  # noqa: E402

from Appearance import ReidDescriptor, crop, get_features  # noqa: E402
from main import SEQ_DIR, interpolate, load_detections, run_tracker, tracker_rows  # noqa: E402

SEQ = "ADL-Rundle-6"
DETECTORS = ["Yolov5s", "Yolov5l", "public-dataset", "yolo26x"]
TRACKERS = ["IoU", "Kalman", "Appearance"]  # Part I, Part II, Part IV (ReID descriptor)
TIMING_REPEATS = 3                          # FPS = best of 3 runs, to reduce noise
DESCRIPTOR_SAMPLE = 25                      # the ReID cost is measured on 1 frame in 25
RESULTS_DIR = os.path.join(ROOT, "results")


def run_and_save(detector: str, tracker: str, use_kalman: bool, features=None,
                 fill_gaps: bool = False, detections: dict | None = None) -> float:
    """Run a tracker, save its MOT file for TrackEval, return its speed in FPS.

    Only the tracking is timed (no image reading, no drawing). `detections` replaces
    det/<detector>/det.txt (e.g. filtered detections); `detector` then only names the result.
    """
    if detections is None:
        detections = load_detections(os.path.join(SEQ_DIR, "det", detector, "det.txt"))
    n_frames = max(detections)

    best_time = float("inf")
    for _ in range(TIMING_REPEATS):
        start = time.perf_counter()
        for _ in run_tracker(detections, n_frames, use_kalman, features):
            pass
        best_time = min(best_time, time.perf_counter() - start)

    rows = tracker_rows(detections, n_frames, use_kalman, features)
    if fill_gaps:
        rows = interpolate(rows)

    folder = os.path.join(RESULTS_DIR, "trackers", f"{tracker}_{detector}", "data")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, f"{SEQ}.txt"), "w") as f:
        for frame, track_id, (left, top, width, height) in rows:
            f.write(f"{frame},{track_id},{left},{top},{width},{height},1,-1,-1,-1\n")
    return n_frames / best_time


def descriptor_seconds(describe: ReidDescriptor, detections: dict) -> float:
    """Time to compute the ReID descriptors of all the detections, image reading included.

    Measured on 1 frame in DESCRIPTOR_SAMPLE, then extrapolated to the whole sequence
    (computing everything takes about 10 minutes per detector on CPU).
    """
    frames = sorted(detections)[::DESCRIPTOR_SAMPLE]
    start = time.perf_counter()
    for frame in frames:
        image = cv2.imread(os.path.join(SEQ_DIR, "img1", f"{frame:06d}.jpg"))
        describe([crop(image, box) for box in detections[frame]])
    return (time.perf_counter() - start) / len(frames) * len(detections)


def evaluate(names: list[str]) -> dict:
    """Run TrackEval on the saved results, return its raw output."""
    seqmap = os.path.join(RESULTS_DIR, "seqmap.txt")
    with open(seqmap, "w") as f:
        f.write(f"name\n{SEQ}\n")

    dataset_config = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    dataset_config.update({
        "GT_FOLDER": ROOT,                      # <ROOT>/ADL-Rundle-6/gt/gt.txt
        "TRACKERS_FOLDER": os.path.join(RESULTS_DIR, "trackers"),
        "SEQMAP_FILE": seqmap,
        "BENCHMARK": "MOT15",                   # gt has no class column (-1)
        "SKIP_SPLIT_FOL": True,
        "TRACKERS_TO_EVAL": names,
        "PRINT_CONFIG": False,
    })
    eval_config = trackeval.Evaluator.get_default_eval_config()
    eval_config.update({
        "USE_PARALLEL": False, "PRINT_CONFIG": False, "PRINT_RESULTS": False,
        "OUTPUT_SUMMARY": False, "OUTPUT_DETAILED": False, "PLOT_CURVES": False,
        "TIME_PROGRESS": False,
    })
    metrics = [trackeval.metrics.HOTA({"PRINT_CONFIG": False}),
               trackeval.metrics.CLEAR({"PRINT_CONFIG": False}),
               trackeval.metrics.Identity({"PRINT_CONFIG": False})]

    dataset = trackeval.datasets.MotChallenge2DBox(dataset_config)
    output, _ = trackeval.Evaluator(eval_config).evaluate([dataset], metrics)
    return output["MotChallenge2DBox"]


def main() -> None:
    describe = ReidDescriptor()
    fps = {}         # tracking only
    total_fps = {}   # tracking + appearance descriptors (the detections are given, not timed)
    for detector in DETECTORS:
        detections = load_detections(os.path.join(SEQ_DIR, "det", detector, "det.txt"))
        n_frames = max(detections)
        features = get_features(detector, "reid", detections)   # cached in results/features
        fps[f"IoU_{detector}"] = run_and_save(detector, "IoU", False)
        fps[f"Kalman_{detector}"] = run_and_save(detector, "Kalman", True)
        fps[f"Appearance_{detector}"] = run_and_save(detector, "Appearance", True, features)

        total_fps[f"IoU_{detector}"] = fps[f"IoU_{detector}"]
        total_fps[f"Kalman_{detector}"] = fps[f"Kalman_{detector}"]
        seconds = n_frames / fps[f"Appearance_{detector}"] + descriptor_seconds(describe, detections)
        total_fps[f"Appearance_{detector}"] = n_frames / seconds

    output = evaluate(list(fps))

    lines = ["| Detections | Tracker | HOTA | DetA | AssA | IDF1 | IDSW | FPS (tracking) | FPS (with descriptors) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for detector in DETECTORS:
        for tracker in TRACKERS:
            name = f"{tracker}_{detector}"
            res = output[name]["COMBINED_SEQ"]["pedestrian"]
            hota = 100 * np.mean(res["HOTA"]["HOTA"])   # mean over the alpha thresholds
            deta = 100 * np.mean(res["HOTA"]["DetA"])   # detection quality
            assa = 100 * np.mean(res["HOTA"]["AssA"])   # association (identity) quality
            idf1 = 100 * res["Identity"]["IDF1"]
            idsw = res["CLEAR"]["IDSW"]
            total = f"{total_fps[name]:.0f}" if total_fps[name] >= 10 else f"{total_fps[name]:.2f}"
            lines.append(f"| {detector} | {tracker} | {hota:.2f} | {deta:.2f} | {assa:.2f} | {idf1:.2f} "
                         f"| {idsw} | {fps[name]:.0f} | {total} |")

    table = "\n".join(lines)
    print(table)
    with open(os.path.join(RESULTS_DIR, "results.md"), "w") as f:
        f.write(table + "\n")


if __name__ == "__main__":
    main()
