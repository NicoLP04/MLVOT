"""Analyses against the ground truth (gt) and the figures of the README. No TrackEval needed.

Usage: uv run analysis.py part3|appearance|final|detections|interpolation
  part3          Yolov5l, IoU (Part I) and Kalman (Part II)                   -> figures/A_*, B_*
  appearance     Yolov5l, Kalman and the histogram / CNN appearance trackers -> figures/C_*, D_*
  final          YOLO26x, IoU, Kalman, tuned Kalman and the final tracker     -> figures/E_*
  detections     gt boxes found by each detector, hidden people, false detections -> figures/F_*
  interpolation  final tracker on YOLO26x: do the interpolated boxes fall on a gt person?

Identity switches (part3, appearance, final): every gt person is matched to the tracker boxes
of each frame like TrackEval does (IoU >= 0.5, Hungarian algorithm, the match of the previous
frame is kept first), so the number of switches equals TrackEval's IDSW. Each switch has a kind:
  - gap: during at least one frame no tracker box covered the person (hidden, not detected, or
    the box was too far off), counted by length of the gap
  - swap: no gap, and the new id was on another person before (two people overlap)
  - other: no gap, and the id was not on another person (new track, or its own older id)
A switch is also "fast" when the person moves faster than 90 % of the gt boxes (displacement of
the box centre per frame, divided by the box height, over the 5 previous frames).

Figures: one row per tracker, cropped around the gt person (white box). For a switch after a
gap the columns are the last frame before the gap, the middle of the gap and the reappearance;
otherwise the frame before the switch, the switch and 15 frames later.
"""
import os
import sys

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

import main
from Appearance import get_features
from main import SEQ_DIR, Box, iou, load_detections

MIN_IOU = 0.5         # TrackEval's threshold to say that a box covers a gt box
FAST_QUANTILE = 0.9   # "fast" = faster than 90 % of the gt boxes
PANEL_HEIGHT = 420    # height of one image in the figures, in pixels
FIGURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
DETECTORS = ["Yolov5s", "Yolov5l", "public-dataset", "yolo26x"]

Frames = dict[int, dict[int, Box]]   # {frame: {id: box}}

# main.py settings that differ from its defaults (found by tune.py and tune_appearance.py)
KALMAN_TUNED = {"IOU_THRESHOLD": 0.2, "MAX_MISSED_FRAMES": 30, "STD_ACC": 0.5,
                "X_STD_MEAS": 10.0, "Y_STD_MEAS": 10.0}
APPEARANCE_YOLOV5L = {"APP_ALPHA": 0.5, "APP_BETA": 0.5, "APP_THRESHOLD": 0.4, "APP_MAX_MISSED": 30,
                      "APP_STD_ACC": 0.5, "APP_STD_MEAS": 10.0}   # best for hist and cnn on Yolov5l

IOU, KALMAN, TUNED, HIST, CNN, FINAL = ("IoU (Part I)", "Kalman (Part II)", "Kalman tuned",
                                        "Appearance hist", "Appearance CNN", "Final (Part IV)")

# name: (detections, trackers, figures)
#   tracker: (label, use_kalman, descriptor or None, main.py settings)
#   figure:  (file prefix, name, reference tracker, other trackers, the others keep the id?, kind)
#     the reference switches (kind: "gap", "swap" or None for any) and the others all keep the
#     id (then the longest gap is drawn) or all switch too (then the median gap is drawn)
COMPARISONS = {
    "part3": ("Yolov5l",
              [(IOU, False, None, {}), (KALMAN, True, None, {})],
              [("A", "kalman_keeps", IOU, [KALMAN], True, None),
               ("B", "both_switch", KALMAN, [IOU], False, "gap"),
               ("B", "both_swap", KALMAN, [IOU], False, "swap")]),
    "appearance": ("Yolov5l",
                   [(KALMAN, True, None, {}), (TUNED, True, None, KALMAN_TUNED),
                    (HIST, True, "hist", APPEARANCE_YOLOV5L), (CNN, True, "cnn", APPEARANCE_YOLOV5L)],
                   [("C", "appearance_keeps", TUNED, [HIST, CNN], True, None),
                    ("D", "all_switch", TUNED, [KALMAN, HIST, CNN], False, "gap")]),
    "final": ("yolo26x",
              [(IOU, False, None, {}), (KALMAN, True, None, {}), (TUNED, True, None, KALMAN_TUNED),
               (FINAL, True, "reid", {})],
              [("E", "final_keeps", KALMAN, [FINAL], True, None),
               ("E", "final_loses", FINAL, [KALMAN], True, None)]),
}


# ------------------------------------------------------------------ helpers

def load_gt() -> Frames:
    gt = {}
    for line in open(os.path.join(SEQ_DIR, "gt", "gt.txt")):
        values = line.split(",")
        gt.setdefault(int(values[0]), {})[int(values[1])] = tuple(float(v) for v in values[2:6])
    return gt


def run(detector: str, detections: dict[int, list[Box]], use_kalman: bool,
        descriptor: str | None, settings: dict) -> Frames:
    """Run a tracker with some main.py settings changed (restored afterwards)."""
    features = get_features(detector, descriptor, detections) if descriptor else None
    saved = {name: getattr(main, name) for name in settings}
    for name, value in settings.items():
        setattr(main, name, value)
    rows = main.tracker_rows(detections, max(detections), use_kalman, features)
    for name, value in saved.items():
        setattr(main, name, value)

    tracked = {}
    for frame, track_id, box in rows:
        tracked.setdefault(frame, {})[track_id] = box
    return tracked


def match_boxes(people: dict[int, Box], boxes: list[Box]) -> dict[int, int]:
    """{gt id: index of its box}, Hungarian algorithm on IoU >= MIN_IOU."""
    gt_ids = list(people)
    score = np.zeros((len(gt_ids), len(boxes)))
    for i, g in enumerate(gt_ids):
        for j, box in enumerate(boxes):
            overlap = iou(people[g], box)
            if overlap >= MIN_IOU:
                score[i, j] = overlap
    rows, cols = linear_sum_assignment(score, maximize=True)
    return {gt_ids[i]: j for i, j in zip(rows, cols) if score[i, j] > 0}


def on_gt(people: dict[int, Box], box: Box) -> bool:
    """Does the box cover a gt person?"""
    for person in people.values():
        if iou(person, box) >= MIN_IOU:
            return True
    return False


# --------------------------------------------------------- identity switches

def follow(gt: Frames, tracked: Frames) -> dict[int, dict[int, int]]:
    """{gt id: {frame: track id}}: the track that covers each gt person in each frame."""
    ids = {}
    previous = {}   # gt id -> track id, matches of the last frame that had tracker boxes
    for frame in sorted(gt):
        gt_ids = list(gt[frame])
        track_ids = list(tracked.get(frame, {}))
        if not track_ids:
            continue   # like TrackEval: a frame without boxes does not erase `previous`
        score = np.zeros((len(gt_ids), len(track_ids)))
        for i, g in enumerate(gt_ids):
            for j, t in enumerate(track_ids):
                overlap = iou(gt[frame][g], tracked[frame][t])
                if overlap >= MIN_IOU:
                    score[i, j] = overlap + (1000 if previous.get(g) == t else 0)
        rows, cols = linear_sum_assignment(score, maximize=True)
        previous = {}
        for i, j in zip(rows, cols):
            if score[i, j] > 0:
                ids.setdefault(gt_ids[i], {})[frame] = track_ids[j]
                previous[gt_ids[i]] = track_ids[j]
    return ids


def switches(ids: dict[int, dict[int, int]]) -> list[tuple[int, int, int, str]]:
    """List of (gt id, frame before the switch, frame of the switch, kind)."""
    last = {}    # gt id -> (frame, track id) of its last match
    owner = {}   # track id -> gt id it covered last
    events = []
    frames = sorted({frame for per_person in ids.values() for frame in per_person})
    for frame in frames:
        current = {g: per_person[frame] for g, per_person in ids.items() if frame in per_person}
        for g, t in current.items():
            if g in last and last[g][1] != t:
                before = last[g][0]
                if frame - before > 1:
                    kind = "gap"
                elif owner.get(t, g) != g:
                    kind = "swap"
                else:
                    kind = "other"
                events.append((g, before, frame, kind))
        for g, t in current.items():
            last[g] = (frame, t)
            owner[t] = g
    return events


def relative_speeds(gt: Frames) -> dict[tuple[int, int], float]:
    """{(frame, gt id): displacement of the box centre per frame / box height, over 5 frames}"""
    speeds = {}
    for frame, people in gt.items():
        for g, (left, top, width, height) in people.items():
            old = gt.get(frame - 5, {}).get(g)
            if old is not None:
                dx = (left + width / 2) - (old[0] + old[2] / 2)
                dy = (top + height / 2) - (old[1] + old[3] / 2)
                speeds[(frame, g)] = (dx * dx + dy * dy) ** 0.5 / 5 / height
    return speeds


def table_row(label: str, events: list[tuple[int, int, int, str]], fast: set) -> str:
    gaps = [after - before - 1 for _, before, after, kind in events if kind == "gap"]
    counts = [sum(lo <= gap <= hi for gap in gaps) for lo, hi in ((1, 5), (6, 30), (31, 60), (61, 10**6))]
    swaps = sum(kind == "swap" for *_, kind in events)
    others = sum(kind == "other" for *_, kind in events)
    n_fast = sum((after, g) in fast for g, _, after, _ in events)
    cells = [label, len(events), *counts, swaps, others, n_fast]
    return "| " + " | ".join(str(c) for c in cells) + " |"


# ------------------------------------------------------------------- figures

def draw_box(image: np.ndarray, box: Box, color: tuple, thickness: int, label: str = "") -> None:
    left, top, width, height = (int(v) for v in box)
    cv2.rectangle(image, (left, top), (left + width, top + height), color, thickness)
    if label:
        cv2.putText(image, label, (left, top - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)


def read_image(frame: int) -> np.ndarray:
    return cv2.imread(os.path.join(SEQ_DIR, "img1", f"{frame:06d}.jpg"))


def with_title(image: np.ndarray, title: str) -> np.ndarray:
    bar = np.zeros((32, image.shape[1], 3), np.uint8)
    cv2.putText(bar, title, (6, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return np.vstack([bar, image])


def figure(path: str, gt: Frames, person: int, frames: tuple[int, int, int],
           tracked: dict[str, Frames], ids: dict[str, dict[int, dict[int, int]]]) -> None:
    """Rows = trackers, columns = frames, cropped around the gt person."""
    boxes = [gt[f][person] for f in frames if person in gt.get(f, {})]
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[0] + b[2] for b in boxes)
    y1 = max(b[1] + b[3] for b in boxes)
    # landscape crop centred on the person, moved inside the image
    image_height, image_width = read_image(frames[0]).shape[:2]
    height = 2 * (y1 - y0)
    width = max(3 * (x1 - x0), 1.4 * height)
    left = int(max(0, min((x0 + x1 - width) / 2, image_width - width)))
    top = int(max(0, min((y0 + y1 - height) / 2, image_height - height)))

    rows = []
    for label in tracked:
        panels = []
        for frame in frames:
            image = read_image(frame)
            for track_id, box in tracked[label].get(frame, {}).items():
                color = tuple(int(c) for c in np.random.RandomState(track_id).randint(60, 255, 3))  # as main.draw
                draw_box(image, box, color, 3, str(track_id))
            if person in gt.get(frame, {}):
                draw_box(image, gt[frame][person], (255, 255, 255), 2)
            crop = image[top:top + int(height), left:left + int(width)]   # numpy cuts at the border
            crop = cv2.resize(crop, (round(crop.shape[1] * PANEL_HEIGHT / crop.shape[0]), PANEL_HEIGHT))
            track_id = ids[label].get(person, {}).get(frame, "-")
            panels.append(with_title(crop, f"{label} - frame {frame} - id {track_id}"))
        rows.append(np.hstack(panels))
    cv2.imwrite(path, np.vstack(rows))
    print(f"saved {path}")


def same_id(per_person: dict[int, int], before: int, after: int) -> bool:
    return before in per_person and per_person.get(after) == per_person[before]


def changed_id(per_person: dict[int, int], before: int, after: int) -> bool:
    return before in per_person and after in per_person and per_person[after] != per_person[before]


# ---------------------------------------------------------------- analyses

def compare(name: str) -> None:
    """Identity switches of several trackers by cause, and the figures of this comparison."""
    detector, trackers, figures = COMPARISONS[name]
    detections = load_detections(os.path.join(SEQ_DIR, "det", detector, "det.txt"))
    gt = load_gt()
    speeds = relative_speeds(gt)
    threshold = float(np.quantile(list(speeds.values()), FAST_QUANTILE))
    fast = {key for key, speed in speeds.items() if speed > threshold}
    print(f"Detections {detector}. Fast: more than {threshold:.3f} box height per frame.\n")
    print("| Tracker | IDSW | Gap 1-5 frames | 6-30 | 31-60 | > 60 | Swap | Other | Fast |")
    print("|---|---|---|---|---|---|---|---|---|")

    tracked, ids, events = {}, {}, {}
    for label, use_kalman, descriptor, settings in trackers:
        tracked[label] = run(detector, detections, use_kalman, descriptor, settings)
        ids[label] = follow(gt, tracked[label])
        events[label] = switches(ids[label])
        print(table_row(label, events[label], fast))
    print()

    for prefix, figure_name, reference, others, others_keep, kind in figures:
        candidates = []
        for g, before, after, event_kind in events[reference]:
            if kind is not None and event_kind != kind:
                continue
            if others_keep:
                ok = all(same_id(ids[o].get(g, {}), before, after) for o in others)
            else:
                ok = all(changed_id(ids[o].get(g, {}), before, after) for o in others)
            if ok:
                candidates.append((after - before - 1, g, before, after, event_kind))
        if not candidates:
            print(f"no example for {prefix}_{figure_name}")
            continue
        candidates.sort()
        gap, g, before, after, event_kind = candidates[-1] if others_keep else candidates[len(candidates) // 2]
        if after - before > 1:
            frames = (before, (before + after) // 2, after)
        else:
            frames = (before, after, min(after + 15, max(gt)))
        what = f"gap{gap}" if event_kind == "gap" else event_kind
        path = os.path.join(FIGURES_DIR, f"{prefix}_{detector}_{figure_name}_{what}_f{after}.png")
        figure(path, gt, g, frames, tracked, ids)


def coverage(gt: Frames) -> dict[tuple[int, int], float]:
    """{(frame, gt id): largest share of the box covered by another gt person}"""
    covered = {}
    for frame, people in gt.items():
        for g, (left, top, width, height) in people.items():
            best = 0.0
            for h, other in people.items():
                if h != g:
                    dx = min(left + width, other[0] + other[2]) - max(left, other[0])
                    dy = min(top + height, other[1] + other[3]) - max(top, other[1])
                    best = max(best, max(0, dx) * max(0, dy) / (width * height))
            covered[(frame, g)] = best
    return covered


def detections_analysis() -> None:
    """Which gt boxes the detectors find, which they never find, and the false detections."""
    gt = load_gt()
    n_gt = sum(len(people) for people in gt.values())
    found_by_one = set()
    print("| Detections | Boxes | gt boxes found (IoU >= 0.5) | False detections | False < 120 px | Right < 120 px |")
    print("|---|---|---|---|---|---|")
    for detector in DETECTORS:
        detections = load_detections(os.path.join(SEQ_DIR, "det", detector, "det.txt"))
        found = set()
        right, false = [], {}   # matched detections, and false ones per frame
        for frame in sorted(set(gt) | set(detections)):
            boxes = detections.get(frame, [])
            pairs = match_boxes(gt.get(frame, {}), boxes)
            found |= {(frame, g) for g in pairs}
            right += [boxes[j] for j in pairs.values()]
            false[frame] = [box for j, box in enumerate(boxes) if j not in pairs.values()]
        found_by_one |= found
        all_false = [box for boxes in false.values() for box in boxes]
        small_false = sum(box[3] < 120 for box in all_false) / len(all_false)
        small_right = sum(box[3] < 120 for box in right) / len(right)
        print(f"| {detector} | {sum(len(b) for b in detections.values())} | {len(found) / n_gt:.1%} "
              f"| {len(all_false)} | {small_false:.0%} | {small_right:.0%} |")

        if detector == "yolo26x":   # figure: the frame with the most false detections
            frame = max(false, key=lambda f: len(false[f]))
            image = read_image(frame)
            for person in gt.get(frame, {}).values():
                draw_box(image, person, (255, 255, 255), 2)
            pairs = match_boxes(gt.get(frame, {}), detections.get(frame, []))
            for j in pairs.values():
                draw_box(image, detections[frame][j], (0, 200, 0), 3)
            for box in false[frame]:
                draw_box(image, box, (0, 0, 255), 3)
            image = cv2.resize(image, None, fx=0.5, fy=0.5)
            title = f"YOLO26x - frame {frame} - white: gt, green: right detection, red: false detection"
            path = os.path.join(FIGURES_DIR, f"F_yolo26x_false_detections_f{frame}.png")
            cv2.imwrite(path, with_title(image, title))
            print(f"saved {path}")

    covered = coverage(gt)
    never = [key for key in covered if key not in found_by_one]
    print(f"\n{len(never)} gt boxes ({len(never) / n_gt:.1%}) are found by none of the {len(DETECTORS)} detectors.")
    print("| gt boxes | covered > 50 % by another gt person | > 80 % |")
    print("|---|---|---|")
    for label, keys in (("never found", never), ("found by at least one", list(found_by_one))):
        values = [covered[key] for key in keys]
        print(f"| {label} | {sum(v > 0.5 for v in values) / len(values):.0%} "
              f"| {sum(v > 0.8 for v in values) / len(values):.0%} |")


def interpolation_analysis() -> None:
    """Final tracker on YOLO26x: are the boxes that --interpolate adds on a gt person?"""
    detector = "yolo26x"
    detections = load_detections(os.path.join(SEQ_DIR, "det", detector, "det.txt"))
    gt = load_gt()
    tracked = run(detector, detections, True, "reid", {})

    frames_of = {}   # track id -> frames where it was seen
    for frame in sorted(tracked):
        for track_id in tracked[frame]:
            frames_of.setdefault(track_id, []).append(frame)

    bins = [(1, 5), (6, 15), (16, 30), (31, 60), (61, 10**6)]
    n_gaps = {b: 0 for b in bins}
    both_ends = {b: 0 for b in bins}
    added = {b: 0 for b in bins}
    added_on_gt = {b: 0 for b in bins}
    for track_id, frames in frames_of.items():
        for start, end in zip(frames, frames[1:]):
            gap = end - start - 1
            if gap == 0:
                continue
            b = next(b for b in bins if b[0] <= gap <= b[1])
            first, last = tracked[start][track_id], tracked[end][track_id]
            n_gaps[b] += 1
            both_ends[b] += on_gt(gt.get(start, {}), first) and on_gt(gt.get(end, {}), last)
            for k in range(1, gap + 1):   # same linear interpolation as main.interpolate
                box = tuple(a + k / (gap + 1) * (c - a) for a, c in zip(first, last))
                added[b] += 1
                added_on_gt[b] += on_gt(gt.get(start + k, {}), box)

    print("| Gap (frames) | Gaps | Both ends on a gt person | Added boxes | Added boxes on a gt person |")
    print("|---|---|---|---|---|")
    for b in bins:
        if n_gaps[b]:
            print(f"| {b[0]}-{b[1]} | {n_gaps[b]} | {both_ends[b] / n_gaps[b]:.0%} | {added[b]} "
                  f"| {added_on_gt[b] / added[b]:.0%} |")


def main_analysis() -> None:
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what in COMPARISONS:
        compare(what)
    elif what == "detections":
        detections_analysis()
    elif what == "interpolation":
        interpolation_analysis()
    else:
        print(__doc__)


if __name__ == "__main__":
    main_analysis()
