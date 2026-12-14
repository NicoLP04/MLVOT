"""Part IV: tune and evaluate the appearance-aware tracker (uses evaluate.py + TrackEval).

Usage: uv run tune_appearance.py hist|cnn|reid|yolo26x|grid
  hist|cnn|reid  stage 1: grid search on Yolov5l with this descriptor, ranked by HOTA;
                 stage 2: compare with Part II trackers on all detections (settings chosen on
                 Yolov5l only)                                -> results/appearance_<descriptor>.md
  yolo26x        every tracker on the YOLO26x detections, with and without --interpolate
                                                              -> results/appearance_yolo26x.md
  grid           grid search on YOLO26x with ReID (216 settings), and the mean effect of each
                 setting; its best settings are the defaults of main.py -> results/appearance_grid.md
"""
import itertools
import os
import sys

import evaluate
import main
from Appearance import get_features

MODE = sys.argv[1] if len(sys.argv) > 1 else "hist"
TUNE_ON = "Yolov5l"
CHECK_ON = ["Yolov5s", "public-dataset"]

evaluate.TIMING_REPEATS = 1
np = evaluate.np

# Kalman parameters found by tune.py (Part III); the appearance tracker starts from them
KALMAN_TUNED = dict(iou=0.2, max_missed=30, std_acc=0.5, std_meas=10.0)
KALMAN_DEFAULT = dict(iou=0.3, max_missed=5, std_acc=1.0, std_meas=5.0)

BETAS = [0.0, 0.25, 0.5, 0.75]            # weight of appearance (alpha = 1 - beta); 0 = no appearance
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]    # minimum similarity S to accept a match
MAX_MISSED = [10, 30]
GRID = list(itertools.product(BETAS, THRESHOLDS, MAX_MISSED))

# best settings of stage 1 on Yolov5l (`uv run tune_appearance.py <descriptor>`)
BEST_ON_YOLOV5L = {"hist": dict(beta=0.5, threshold=0.4, max_missed=30),
                   "cnn": dict(beta=0.5, threshold=0.4, max_missed=30),
                   "reid": dict(beta=0.5, threshold=0.3, max_missed=30)}

# grid on YOLO26x + ReID: beta, threshold on S, memory, std_acc, std_meas
GRID_YOLO26X = list(itertools.product([0.25, 0.5, 0.75], [0.15, 0.2, 0.3, 0.4], [30, 45, 60],
                                      [0.25, 0.5], [5.0, 10.0, 20.0]))
# its best settings, the defaults of main.py --tracker appearance (iou and max_missed are not
# used by the appearance tracker)
FINAL = (dict(iou=0.2, max_missed=30, std_acc=0.25, std_meas=10.0),
         dict(beta=0.25, threshold=0.15, max_missed=60))


def apply(kalman: dict, beta: float = 0.5, threshold: float = 0.3, max_missed: int = 30) -> None:
    main.IOU_THRESHOLD = kalman["iou"]
    main.MAX_MISSED_FRAMES = kalman["max_missed"]
    main.STD_ACC = kalman["std_acc"]
    main.X_STD_MEAS = main.Y_STD_MEAS = kalman["std_meas"]
    main.APP_STD_ACC, main.APP_STD_MEAS = kalman["std_acc"], kalman["std_meas"]   # same noise for the appearance tracker
    main.APP_ALPHA, main.APP_BETA = 1 - beta, beta
    main.APP_THRESHOLD, main.APP_MAX_MISSED = threshold, max_missed


def score(output: dict, name: str) -> tuple:
    res = output[name]["COMBINED_SEQ"]["pedestrian"]
    return (100 * np.mean(res["HOTA"]["HOTA"]), 100 * np.mean(res["HOTA"]["DetA"]),
            100 * np.mean(res["HOTA"]["AssA"]), 100 * res["Identity"]["IDF1"],
            res["CLEAR"]["IDSW"])


def run_all(detector: str, configs: dict) -> dict:
    """configs: {label: (use_kalman, descriptor or None, kalman settings, appearance settings, interpolate)}
    -> {label: (HOTA, DetA, AssA, IDF1, IDSW, FPS)}"""
    detections = main.load_detections(os.path.join(main.SEQ_DIR, "det", detector, "det.txt"))
    fps = {}
    for label, (use_kalman, descriptor, kalman, params, fill_gaps) in configs.items():
        features = get_features(detector, descriptor, detections) if descriptor else None
        apply(kalman, **params)
        fps[label] = evaluate.run_and_save(detector, label, use_kalman, features, fill_gaps)
    output = evaluate.evaluate([f"{label}_{detector}" for label in configs])
    return {label: score(output, f"{label}_{detector}") + (fps[label],) for label in configs}


def row(label: str, s: tuple) -> str:
    return f"| {label} | {s[0]:.2f} | {s[1]:.2f} | {s[2]:.2f} | {s[3]:.2f} | {s[4]} | {s[5]:.0f} |"


HEADER = ["| Tracker | HOTA | DetA | AssA | IDF1 | IDSW | FPS |", "|---|---|---|---|---|---|---|"]


def write(name: str, lines: list[str]) -> None:
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(evaluate.RESULTS_DIR, name), "w") as f:
        f.write(text + "\n")


def main_tune(descriptor: str) -> None:
    lines = []

    # Stage 1
    configs = {f"app_b{b}_t{t}_m{m}": (True, descriptor, KALMAN_TUNED, dict(beta=b, threshold=t, max_missed=m), False)
               for b, t, m in GRID}
    results = run_all(TUNE_ON, configs)
    ranked = sorted(results, key=lambda k: -results[k][0])
    lines += [f"### Appearance ({descriptor}) - top 8 on {TUNE_ON}", *HEADER]
    lines += [row(k, results[k]) for k in ranked[:8]]
    best = ranked[0]
    lines += [f"\nBest: {best}"]

    # Stage 2: same detections for every tracker
    b, t, m = (best.split("_")[i][1:] for i in (1, 2, 3))
    best_params = dict(beta=float(b), threshold=float(t), max_missed=int(m))
    final = {
        "IoU (Part I)": (False, None, KALMAN_DEFAULT, {}, False),
        "Kalman (Part II)": (True, None, KALMAN_DEFAULT, {}, False),
        "Kalman tuned": (True, None, KALMAN_TUNED, {}, False),
        f"Appearance ({descriptor})": (True, descriptor, KALMAN_TUNED, best_params, False),
    }
    for detector in [TUNE_ON] + CHECK_ON:
        res = run_all(detector, final)
        lines += [f"\n### {detector}" + ("" if detector == TUNE_ON else " (not used for tuning)"), *HEADER]
        lines += [row(k, v) for k, v in res.items()]

    write(f"appearance_{descriptor}.md", lines)


def compare_yolo26x() -> None:
    """Every tracker on the YOLO26x detections, with and without interpolation of the gaps."""
    trackers = {
        "Kalman (Part II)": (True, None, KALMAN_DEFAULT, {}),
        "Kalman tuned": (True, None, KALMAN_TUNED, {}),
        "Appearance (hist)": (True, "hist", KALMAN_TUNED, BEST_ON_YOLOV5L["hist"]),
        "Appearance (cnn)": (True, "cnn", KALMAN_TUNED, BEST_ON_YOLOV5L["cnn"]),
        "Appearance (reid)": (True, "reid", KALMAN_TUNED, BEST_ON_YOLOV5L["reid"]),
        "Final (reid tuned on yolo26x)": (True, "reid", *FINAL),
    }
    configs = {}
    for label, (use_kalman, descriptor, kalman, params) in trackers.items():
        configs[label] = (use_kalman, descriptor, kalman, params, False)
        configs[f"{label} + interpolation"] = (use_kalman, descriptor, kalman, params, True)
    results = run_all("yolo26x", configs)
    lines = ["### YOLO26x (hist, cnn, reid: settings tuned on Yolov5l)", *HEADER]
    lines += [row(k, v) for k, v in results.items()]
    write("appearance_yolo26x.md", lines)


def grid_yolo26x() -> None:
    """Grid search on YOLO26x with the ReID descriptor, and the mean HOTA of each setting."""
    configs = {}
    for beta, threshold, memory, std_acc, std_meas in GRID_YOLO26X:
        kalman = dict(iou=0.2, max_missed=30, std_acc=std_acc, std_meas=std_meas)
        params = dict(beta=beta, threshold=threshold, max_missed=memory)
        configs[f"y26_b{beta}_t{threshold}_m{memory}_a{std_acc}_s{std_meas}"] = (True, "reid", kalman, params, False)
    results = run_all("yolo26x", configs)

    ranked = sorted(results, key=lambda k: -results[k][0])
    lines = [f"### ReID on yolo26x - top 10 of {len(configs)}", *HEADER]
    lines += [row(k, results[k]) for k in ranked[:10]]
    lines += ["", "### Mean HOTA over the grid for each value of a setting",
              "| Setting | Values | Mean HOTA |", "|---|---|---|"]
    for i, name in enumerate(("beta", "threshold", "memory", "std_acc", "std_meas")):
        values = sorted({cfg[i] for cfg in GRID_YOLO26X})
        means = []
        for value in values:
            hotas = [results[label][0] for label, cfg in zip(configs, GRID_YOLO26X) if cfg[i] == value]
            means.append(f"{np.mean(hotas):.2f}")
        lines.append(f"| {name} | {' / '.join(str(v) for v in values)} | {' / '.join(means)} |")
    write("appearance_grid.md", lines)


if __name__ == "__main__":
    if MODE == "yolo26x":
        compare_yolo26x()
    elif MODE == "grid":
        grid_yolo26x()
    else:
        main_tune(MODE)
