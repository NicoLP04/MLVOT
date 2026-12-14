"""Parts III-IV: identity switches compared with the ground truth, and figures around them.

Usage: uv run figures.py [detector]          (default: yolo26x)

Every ground-truth (gt) person is matched to the tracker boxes of each frame like TrackEval
does (IoU >= 0.5, Hungarian algorithm, the match of the previous frame is kept first), so the
number of switches equals TrackEval's IDSW. A switch is a new tracker id on the same person:
  - after a gap: during at least one frame, no tracker box covered the person (hidden, not
    detected, or the box was too far off)
  - swap: no gap, and the new id was on another person before (two people overlap)
  - other: no gap, and the id was not on another person (new track, or its own older id)
Figures in figures/ (Kalman (Part II) on top, final tracker (Part IV) below, the white box is
the gt person):
  - E_*_final_keeps_*: Kalman gives a new id after a gap, the final tracker keeps the id
    (columns: before the gap, middle of the gap, reappearance)
  - E_*_final_loses_*: the final tracker changes the id while Kalman keeps it
    (columns: before the switch, the switch, 15 frames later)
"""
import os
import sys

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from Appearance import get_features
from main import SEQ_DIR, Box, iou, load_detections, tracker_rows

MIN_IOU = 0.5        # TrackEval's threshold to say that a tracker box covers a gt box
PANEL_HEIGHT = 420   # height of one image in the figures, in pixels
FIGURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")

Frames = dict[int, dict[int, Box]]   # {frame: {id: box}}


def load_gt() -> Frames:
    gt = {}
    for line in open(os.path.join(SEQ_DIR, "gt", "gt.txt")):
        values = line.split(",")
        box = tuple(float(v) for v in values[2:6])
        gt.setdefault(int(values[0]), {})[int(values[1])] = box
    return gt


def by_frame(rows: list[tuple[int, int, Box]]) -> Frames:
    tracked = {}
    for frame, track_id, box in rows:
        tracked.setdefault(frame, {})[track_id] = box
    return tracked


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


def summary(label: str, events: list[tuple[int, int, int, str]]) -> str:
    gaps = [after - before - 1 for _, before, after, kind in events if kind == "gap"]
    bins = [("1-5", 1, 5), ("6-30", 6, 30), ("31-60", 31, 60), (">60", 61, len(gaps) and max(gaps))]
    by_gap = ", ".join(f"{name}: {sum(lo <= g <= hi for g in gaps)}" for name, lo, hi in bins)
    swaps = sum(kind == "swap" for *_, kind in events)
    others = sum(kind == "other" for *_, kind in events)
    return (f"{label}: {len(events)} switches | after a gap: {len(gaps)} (frames hidden {by_gap})"
            f" | swap: {swaps} | other: {others}")


def panel(frame: int, boxes: dict[int, Box], person: Box | None,
          region: tuple[int, int, int, int], title: str) -> np.ndarray:
    """One frame cropped to `region`, with the tracker boxes and the gt person in white."""
    image = cv2.imread(os.path.join(SEQ_DIR, "img1", f"{frame:06d}.jpg"))
    for track_id, (left, top, width, height) in boxes.items():
        color = tuple(int(c) for c in np.random.RandomState(track_id).randint(60, 255, 3))  # as main.draw
        cv2.rectangle(image, (int(left), int(top)), (int(left + width), int(top + height)), color, 3)
        cv2.putText(image, str(track_id), (int(left), int(top) - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
    if person is not None:
        left, top, width, height = person
        cv2.rectangle(image, (int(left), int(top)), (int(left + width), int(top + height)), (255, 255, 255), 2)

    x0, y0, x1, y1 = region
    crop = image[y0:y1, x0:x1]
    crop = cv2.resize(crop, (round(crop.shape[1] * PANEL_HEIGHT / crop.shape[0]), PANEL_HEIGHT))
    bar = np.zeros((32, crop.shape[1], 3), np.uint8)
    cv2.putText(bar, title, (6, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return np.vstack([bar, crop])


def figure(path: str, gt: Frames, person: int, frames: tuple[int, int, int],
           tracked: dict[str, Frames], ids: dict[str, dict[int, dict[int, int]]]) -> None:
    """Rows = trackers, columns = frames, cropped around the gt person."""
    boxes = [gt[f][person] for f in frames if person in gt.get(f, {})]
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[0] + b[2] for b in boxes)
    y1 = max(b[1] + b[3] for b in boxes)
    # landscape crop centred on the person, moved inside the image
    image_height, image_width = cv2.imread(os.path.join(SEQ_DIR, "img1", f"{frames[0]:06d}.jpg")).shape[:2]
    height = 2 * (y1 - y0)
    width = max(3 * (x1 - x0), 1.4 * height)
    left = max(0, min((x0 + x1 - width) / 2, image_width - width))
    top = max(0, min((y0 + y1 - height) / 2, image_height - height))
    region = (int(left), int(top), int(left + width), int(top + height))   # numpy cuts at the border

    rows = []
    for label in tracked:
        panels = []
        for frame in frames:
            track_id = ids[label].get(person, {}).get(frame, "-")
            title = f"{label} - frame {frame} - id {track_id}"
            panels.append(panel(frame, tracked[label].get(frame, {}), gt[frame].get(person), region, title))
        rows.append(np.hstack(panels))
    cv2.imwrite(path, np.vstack(rows))
    print(f"saved {path}")


def main() -> None:
    detector = sys.argv[1] if len(sys.argv) > 1 else "yolo26x"
    detections = load_detections(os.path.join(SEQ_DIR, "det", detector, "det.txt"))
    n_frames = max(detections)
    features = get_features(detector, "reid", detections)
    gt = load_gt()

    runs = {"IoU (Part I)": (False, None), "Kalman (Part II)": (True, None),
            "Final (Part IV)": (True, features)}
    tracked, ids, events = {}, {}, {}
    for label, (use_kalman, run_features) in runs.items():
        tracked[label] = by_frame(tracker_rows(detections, n_frames, use_kalman, run_features))
        ids[label] = follow(gt, tracked[label])
        events[label] = switches(ids[label])
        print(summary(label, events[label]))

    kalman, final = "Kalman (Part II)", "Final (Part IV)"
    pair = {label: tracked[label] for label in (kalman, final)}

    # Improvement: Kalman gives a new id after the gap, the final tracker keeps the same one
    recovered = []
    for g, before, after, kind in events[kalman]:
        final_ids = ids[final].get(g, {})
        if kind == "gap" and before in final_ids and final_ids.get(after) == final_ids[before]:
            recovered.append((after - before, g, before, after))
    if recovered:
        _, g, before, after = max(recovered)   # the longest gap
        figure(os.path.join(FIGURES_DIR, f"E_{detector}_final_keeps_gap{after - before - 1}_f{after}.png"),
               gt, g, (before, (before + after) // 2, after), pair, ids)

    # Limit: the final tracker changes the id while Kalman keeps it
    for g, before, after, kind in events[final]:
        kalman_ids = ids[kalman].get(g, {})
        if before in kalman_ids and kalman_ids.get(after) == kalman_ids[before]:
            figure(os.path.join(FIGURES_DIR, f"E_{detector}_final_loses_{kind}_f{after}.png"),
                   gt, g, (before, after, min(after + 15, n_frames)), pair, ids)
            break   # one example is enough


if __name__ == "__main__":
    main()
