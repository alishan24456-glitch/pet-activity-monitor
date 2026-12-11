#!/usr/bin/env python3
"""
Pet activity monitor -- dog/cat detection, tracking and
activity states (RESTING / WALKING / RUNNING / PLAYING) from
one camera.

What it does:
    * Pets -- YOLOv8n dog (COCO 16) and cat (COCO 15)
      detection through OpenCV DNN (no torch/ultralytics at
      run time) every 3rd frame (10 fps), centroid tracking
      with persistent IDs.
    * Activity -- inferred from tracked motion, NOT from a
      trained behaviour classifier. Each pet's centroid speed
      is normalised by its own box width (body-lengths per
      second, so a small far pet and a big near pet are judged
      on the same scale; box growth/shrinkage as a pet moves
      toward/away from the camera also counts). Below the
      rest threshold a pet is RESTING, above the run
      threshold RUNNING, in between WALKING. Two pets that
      are close together (centres within ~1.4 body-lengths)
      and both moving are labelled PLAYING. A new state must
      persist briefly before it replaces the old one, so one
      jittery box cannot flip the board.
    * Live board -- pets in frame, peak, track count, each
      pet's current activity and speed, activity totals in
      pet-seconds, distance travelled in body-lengths, and a
      stacked activity bar under the video.
    * Long-rest alert -- a pet continuously RESTING for
      --long-rest seconds (default 20) raises one alert per
      rest episode (panel banner + event log). Useful for a
      pet camera: "has not moved in a while, check in".
    * Event log + summary written next to the output video
      as <output>_events.log / <output>_summary.txt.

Modes (one pipeline for all of them):
    Real mode   --source <video file | webcam index | pick>
    Simulation  --simulate (a yard with three coloured pet
                figures -- two dogs and a cat -- is rendered
                frame by frame and fed through the SAME
                tracker and activity logic; the sim detector
                finds the pets from rendered pixels with
                colour masks, never from ground truth. The
                scripted routine includes running, walking,
                two pets playing together and one pet resting
                long enough to fire the long-rest alert, so
                every state can be checked end to end.)

Honest limits:
    * Activity is a motion heuristic. A pet chewing a toy
      while lying down reads RESTING; two leashed dogs
      walking side by side can read PLAYING; a panning camera
      inflates every speed. It is a monitor board, not a
      veterinary behaviour judgement.
    * Track counts are track segments, not distinct pets:
      a pet missed for over ~1 s, or leaving and re-entering
      the frame, gets a new ID. Totals are pet-seconds summed
      over tracks.

Usage (Windows CMD):
    pip install -r requirements.txt
    python pet_activity_monitor.py --source pick
    python pet_activity_monitor.py
    python pet_activity_monitor.py --source 0
    python pet_activity_monitor.py --source pets.mp4 --loop --out demo.mp4
    python pet_activity_monitor.py --source pets.mp4 --long-rest 60
    python pet_activity_monitor.py --simulate --out sim.mp4

Notes:
    - Running with no arguments (or --source pick) opens a
      file-picker dialog to choose a video. Press Q to quit.
    - yolov8n.onnx is included; if it is missing the script
      tries a one-time Ultralytics export.

Author: Abdul Hanan
"""

import argparse
import math
import os
import sys
import time
import urllib.request
from collections import deque

import cv2
import numpy as np

WORK_W = 1280
WORK_H = 720
FPS = 30.0
# Canvas: video 960x540 top-left, activity strip below it,
# side panel on the right.
VIDEO_W, VIDEO_H = 960, 540
STRIP_H = 180
PANEL_W = WORK_W - VIDEO_W          # 320
CANVAS_H = VIDEO_H + STRIP_H        # 720

# YOLOv8n (OpenCV DNN, no torch at run time).
YOLO_URL = ("https://github.com/ultralytics/assets/releases/"
            "download/v8.3.0/yolov8n.pt")
CAT_CLASS = 15
DOG_CLASS = 16
PET_CLASSES = {CAT_CLASS: "cat", DOG_CLASS: "dog"}
CONF = 0.35
NMS_THRESH = 0.45
DETECT_EVERY = 3                    # YOLO every 3rd frame (10 fps)
ROUND_DT = DETECT_EVERY / FPS       # 0.1 s between detection rounds
DEDUP_DIST_PX = 50                  # centres closer = one pet
MIN_PET_PX = 25                     # smallest real pet box side

# Activity thresholds, in body-lengths per second (speed
# divided by the pet's own box width).
REST_MAX_BL_S = 0.18                # below = RESTING
RUN_MIN_BL_S = 0.75                 # at/above = RUNNING
PLAY_DIST_BL = 1.4                  # centres within this = close
STATE_DWELL_S = 0.4                 # new state must persist
HOLD_S = 1.0                        # hold track through misses
DEFAULT_LONG_REST_S = 20.0

ACTIVITIES = ("RESTING", "WALKING", "RUNNING", "PLAYING")
ACTIVITY_COLOURS = {                # BGR
    "RESTING": (200, 170, 90),
    "WALKING": (80, 210, 90),
    "RUNNING": (50, 130, 245),
    "PLAYING": (220, 70, 200),
}
PET_COLOURS = [(255, 180, 0), (60, 60, 230), (60, 200, 60),
               (230, 60, 200), (0, 200, 230), (200, 120, 255),
               (80, 140, 255), (120, 230, 160)]

# Simulation pet colours (BGR): three saturated, well-separated
# hues so the colour-mask sim detector finds each figure from
# pixels alone. The yard itself is deliberately desaturated.
SIM_PETS = [(30, 130, 240),         # orange dog
            (220, 120, 30),         # blue dog
            (200, 60, 170)]         # purple cat
SIM_LABELS = ["dog", "dog", "cat"]
SIM_DARK = (30, 30, 30)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def pick_file():
    """Open a file-picker dialog so the user can choose a video."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        try:
            path = filedialog.askopenfilename(
                title="Choose a video file",
                filetypes=[("Video files",
                            "*.mp4 *.avi *.mov *.mkv *.webm *.m4v"),
                           ("All files", "*.*")],
            )
        finally:
            root.destroy()
    except Exception:
        return None
    return path or None


def open_source(source):
    """Return a cv2.VideoCapture for a path, webcam index or picker."""
    if source == "pick":
        path = pick_file()
        if not path:
            print("No file chosen. Pass --source <video file> or a "
                  "webcam index (e.g. --source 0).")
            sys.exit(1)
        source = path
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Could not open video source: {source!r}")
        sys.exit(1)
    return cap


# ---------------------------------------------------------------------------
# Detection sources -- real mode (YOLOv8 via OpenCV DNN) and
# simulation (colour masks). Both return
#   pets: [x, y, w, h, conf, "dog"|"cat"]
# in working-frame coordinates.
# ---------------------------------------------------------------------------
def ensure_weights(path):
    """Return a usable yolov8n.onnx path, exporting it if needed."""
    if os.path.exists(path):
        return path
    print(f"Weights not found at {path}; trying Ultralytics export ...")
    try:
        from ultralytics import YOLO
        pt = os.path.join(os.path.dirname(path) or ".", "yolov8n.pt")
        if not os.path.exists(pt):
            print("Downloading yolov8n.pt ...")
            urllib.request.urlretrieve(YOLO_URL, pt)
        print("Exporting yolov8n.pt -> yolov8n.onnx (one-time) ...")
        YOLO(pt).export(format="onnx", imgsz=640)
        exported = os.path.join(os.path.dirname(path) or ".",
                                "yolov8n.onnx")
        if os.path.exists(exported) and exported != path:
            os.replace(exported, path)
        return path
    except Exception as exc:  # noqa: BLE001 - report and stop cleanly
        print(f"Could not obtain weights: {exc}")
        print("Download yolov8n.onnx and place it next to this script, or")
        print("install ultralytics (`pip install ultralytics`) and re-run.")
        sys.exit(1)


class YoloPetDetector:
    """YOLOv8n dog/cat detection through OpenCV DNN."""

    def __init__(self, weights_path, conf=CONF):
        self.net = cv2.dnn.readNetFromONNX(ensure_weights(weights_path))
        self.conf = conf

    def detect(self, frame):
        blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (640, 640),
                                     swapRB=True, crop=False)
        self.net.setInput(blob)
        # YOLOv8 ONNX output is [1, 84, N]: 4 box coords + 80
        # class scores, NO objectness channel.
        out = self.net.forward()[0].T  # [8400, 84]
        scores = out[:, 4:].max(axis=1)
        classes = out[:, 4:].argmax(axis=1)
        h, w = frame.shape[:2]
        pets = []
        for (cx, cy, bw, bh), s, c in zip(out[:, :4], scores, classes):
            c = int(c)
            if c not in PET_CLASSES or s < self.conf:
                continue
            box = [float((cx - bw / 2) * w / 640),
                   float((cy - bh / 2) * h / 640),
                   float(bw * w / 640), float(bh * h / 640),
                   float(s), PET_CLASSES[c]]
            if box[2] < MIN_PET_PX or box[3] < MIN_PET_PX:
                continue
            if box[3] > 0.95 * h:
                continue
            pets.append(box)
        if pets:
            idx = cv2.dnn.NMSBoxes([b[:4] for b in pets],
                                   [b[4] for b in pets],
                                   self.conf, NMS_THRESH)
            pets = [pets[int(i)] for i in idx.flatten()] \
                if len(idx) else []
        # Centre-distance dedup: YOLO sometimes returns two
        # boxes for one pet (or a dog box and a cat box on the
        # same animal). Keep the higher-confidence box.
        pets.sort(key=lambda b: -b[4])
        deduped = []
        for b in pets:
            cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
            if any(math.hypot(cx - (d[0] + d[2] / 2),
                              cy - (d[1] + d[3] / 2)) < DEDUP_DIST_PX
                   for d in deduped):
                continue
            deduped.append(b)
        return deduped


def sim_detect(frame):
    """Colour-mask pet source for the rendered yard.

    Each pet's body colour gives a contour; its bounding rect
    is the detection box. Reads rendered pixels only -- no
    ground truth.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    pets = []
    for bgr, label in zip(SIM_PETS, SIM_LABELS):
        px = np.uint8([[bgr]])
        hue = int(cv2.cvtColor(px, cv2.COLOR_BGR2HSV)[0, 0, 0])
        mask = cv2.inRange(hsv, np.array([max(0, hue - 9), 80, 40]),
                           np.array([min(179, hue + 9), 255, 255]))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST,
                                       cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            if cv2.contourArea(c) < 600:
                continue
            x, y, w, h = cv2.boundingRect(c)
            pets.append([float(x), float(y), float(w), float(h),
                         1.0, label])
    return pets


# ---------------------------------------------------------------------------
# Tracker + activity state machine
# ---------------------------------------------------------------------------
class PetTracker:
    def __init__(self, long_rest_s=DEFAULT_LONG_REST_S):
        self.long_rest_s = long_rest_s
        self.tracks = {}            # id -> dict (live)
        self.all_tracks = []        # every track ever created
        self.now = 0.0
        self.next_id = 1
        self.events = []            # (t, text)
        self.detection_rounds = 0
        self.pet_detections = 0
        self.peak_pets = 0
        self.alerts = 0
        self.activity_seconds = {a: 0.0 for a in ACTIVITIES}
        self.last_alert = None      # (t, text)

    def _log(self, t, text):
        self.events.append((t, text))

    def on_loop(self, t):
        """Video wrapped: identities cannot carry across the
        restart, so live tracks reset. Cumulative counters and
        activity totals keep going."""
        self.tracks.clear()
        self._log(t, "LOOP -- video wrapped, tracks reset")

    @staticmethod
    def _raw_state(speed_bl_s):
        if speed_bl_s < REST_MAX_BL_S:
            return "RESTING"
        if speed_bl_s >= RUN_MIN_BL_S:
            return "RUNNING"
        return "WALKING"

    def update(self, pets, t):
        """One detection round."""
        self.detection_rounds += 1
        self.pet_detections += len(pets)
        self.now = t

        # Match detections to tracks, global nearest-first (a
        # stale track must not steal a nearer pet's box).
        pairs = []
        for tr in self.tracks.values():
            for i, b in enumerate(pets):
                cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
                d = math.hypot(cx - tr["cx"], cy - tr["cy"])
                gate = max(90.0, 1.2 * max(tr["box"][2], tr["box"][3],
                                           b[2], b[3]))
                if d < gate:
                    pairs.append((d, tr["id"], i))
        pairs.sort(key=lambda p: p[0])
        used_tracks, used = set(), set()
        for _d, tid, i in pairs:
            if tid in used_tracks or i in used:
                continue
            used_tracks.add(tid)
            used.add(i)
            tr = self.tracks[tid]
            b = pets[i]
            old = tr["box"]
            new_box = [0.5 * old[j] + 0.5 * b[j] for j in range(4)]
            dt = max(t - tr["last_seen"], ROUND_DT)
            step_px = math.hypot(
                (new_box[0] + new_box[2] / 2) - (old[0] + old[2] / 2),
                (new_box[1] + new_box[3] / 2) - (old[1] + old[3] / 2))
            # Box-size change counts too: a pet running toward
            # the camera barely moves its centroid but grows.
            diag_old = math.hypot(old[2], old[3])
            diag_new = math.hypot(new_box[2], new_box[3])
            speed_px_s = (step_px
                          + 0.5 * abs(diag_new - diag_old)) / dt
            body_px = max(new_box[2], 40.0)
            speed_bl_s = speed_px_s / body_px
            tr["speed_bl_s"] = (0.5 * tr["speed_bl_s"]
                                + 0.5 * speed_bl_s)
            tr["distance_bl"] += step_px / body_px
            tr["box"] = new_box
            tr["cx"] = new_box[0] + new_box[2] / 2
            tr["cy"] = new_box[1] + new_box[3] / 2
            tr["label"] = b[5]
            tr["conf"] = b[4]
            tr["last_seen"] = t
            tr["trail"].append((tr["cx"], tr["cy"], t))
        for i, b in enumerate(pets):
            if i in used:
                continue
            cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
            tr = {"id": self.next_id, "box": b[:4], "cx": cx,
                  "cy": cy, "label": b[5], "conf": b[4],
                  "born": t, "last_seen": t,
                  "speed_bl_s": 0.0, "distance_bl": 0.0,
                  "activity": "RESTING", "candidate": "RESTING",
                  "candidate_since": t, "rest_since": t,
                  "rest_alerted": False,
                  "trail": deque([(cx, cy, t)], maxlen=24),
                  "activity_seconds": {a: 0.0 for a in ACTIVITIES}}
            self.tracks[self.next_id] = tr
            self.all_tracks.append(tr)
            self._log(t, f"P{self.next_id} {b[5]} track started")
            self.next_id += 1
        for tid in [k for k, tr in self.tracks.items()
                    if t - tr["last_seen"] > HOLD_S]:
            self.tracks.pop(tid)
        # Peak counts only freshly-seen tracks: held tracks
        # (bridging missed detections) would inflate it.
        self.peak_pets = max(self.peak_pets, self.fresh_count())

        self._update_activity(t)

    def _update_activity(self, t):
        fresh = [tr for tr in self.tracks.values()
                 if t - tr["last_seen"] <= 0.31]
        # PLAYING pairs first: close together and both moving.
        playing = set()
        for i, a in enumerate(fresh):
            for b in fresh[i + 1:]:
                dist = math.hypot(a["cx"] - b["cx"],
                                  a["cy"] - b["cy"])
                close = dist < PLAY_DIST_BL * 0.5 * (
                    max(a["box"][2], 40.0) + max(b["box"][2], 40.0))
                if (close
                        and a["speed_bl_s"] >= REST_MAX_BL_S
                        and b["speed_bl_s"] >= REST_MAX_BL_S):
                    playing.add(a["id"])
                    playing.add(b["id"])
        for tr in fresh:
            raw = ("PLAYING" if tr["id"] in playing
                   else self._raw_state(tr["speed_bl_s"]))
            if raw != tr["candidate"]:
                tr["candidate"] = raw
                tr["candidate_since"] = t
            if (raw != tr["activity"]
                    and t - tr["candidate_since"] >= STATE_DWELL_S):
                old = tr["activity"]
                tr["activity"] = raw
                self._log(t, f"P{tr['id']} {tr['label']} "
                             f"{old} -> {raw}")
                if raw == "RESTING":
                    tr["rest_since"] = t
                    tr["rest_alerted"] = False
            # Totals accumulate the confirmed (debounced) state.
            tr["activity_seconds"][tr["activity"]] += ROUND_DT
            self.activity_seconds[tr["activity"]] += ROUND_DT
            # Long-rest alert, once per rest episode.
            if (tr["activity"] == "RESTING"
                    and not tr["rest_alerted"]
                    and t - tr["rest_since"] >= self.long_rest_s):
                tr["rest_alerted"] = True
                self.alerts += 1
                text = (f"LONG REST ALERT: P{tr['id']} "
                        f"{tr['label']} resting "
                        f"{t - tr['rest_since']:.0f} s")
                self._log(t, text)
                self.last_alert = (t, text)

    def fresh_count(self):
        return sum(1 for tr in self.tracks.values()
                   if self.now - tr["last_seen"] <= 0.31)

    def summary(self, duration_s, frames, loop_passes):
        ranked = sorted(
            self.all_tracks,
            key=lambda tr: -(tr["last_seen"] - tr["born"]))
        return {
            "frames": frames,
            "duration_s": round(duration_s, 1),
            "detection_rounds": self.detection_rounds,
            "pet_detections": self.pet_detections,
            "tracks": self.next_id - 1,
            "peak_pets": self.peak_pets,
            "alerts": self.alerts,
            "activity_seconds": {
                a: round(self.activity_seconds[a], 1)
                for a in ACTIVITIES},
            "loop_passes": loop_passes,
            "events": self.events,
            "top_tracks": [
                {"id": tr["id"], "label": tr["label"],
                 "seen_s": round(tr["last_seen"] - tr["born"], 1),
                 "distance_bl": round(tr["distance_bl"], 1),
                 "activity_seconds": {
                     a: round(tr["activity_seconds"][a], 1)
                     for a in ACTIVITIES}}
                for tr in ranked[:6]],
        }


# ---------------------------------------------------------------------------
# Simulation -- rendered yard, same pixel pipeline. A 30 s
# routine: the orange dog runs, then plays with the blue dog
# (circling close together), then walks and rests; the blue
# dog walks, plays, rests, walks; the purple cat rests for
# over 20 s (firing the long-rest alert) and then walks off.
# Positions below are RENDERING only; the detector reads pixels.
# ---------------------------------------------------------------------------
def _lerp(p, q, f):
    return (p[0] + (q[0] - p[0]) * f, p[1] + (q[1] - p[1]) * f)


def _seg(t, t0, t1, p, q):
    """Position along p->q during [t0, t1], clamped."""
    f = min(max((t - t0) / max(t1 - t0, 1e-6), 0.0), 1.0)
    return _lerp(p, q, f)


class PetSim:
    CYCLE_S = 30.0

    def __init__(self, w=WORK_W, h=WORK_H, fps=FPS):
        self.w, self.h, self.fps = w, h, fps
        self.t = 0.0

    def _positions(self, t):
        """Centres (x, y) of orange dog, blue dog, purple cat."""
        t = t % self.CYCLE_S
        # Orange dog: run left->right (0-5), walk back (5-9) to
        # the play spot, circle with blue (9-14), walk to the
        # fence (14-20), rest (20-30).
        if t < 5:
            orange = _seg(t, 0, 5, (180, 470), (1050, 470))
        elif t < 9:
            orange = _seg(t, 5, 9, (1050, 470), (725, 470))
        elif t < 14:
            ang = 1.25 * (t - 9)
            orange = (640 + 85 * math.cos(ang),
                      470 + 55 * math.sin(ang))
        elif t < 20:
            orange = _seg(t, 14, 20, (725, 470), (1010, 545))
        else:
            orange = (1010, 545)
        # Blue dog: rest (0-5, clear of the orange dog's run),
        # walk in (5-9), circle with orange (9-14, opposite
        # side), rest (14-22), walk (22-30).
        if t < 5:
            blue = (430, 600)
        elif t < 9:
            blue = _seg(t, 5, 9, (430, 600), (555, 470))
        elif t < 14:
            ang = 1.25 * (t - 9) + math.pi
            blue = (640 + 85 * math.cos(ang),
                    470 + 55 * math.sin(ang))
        elif t < 22:
            blue = _seg(t, 14, 15.5, (555, 470), (430, 565))
            if t >= 15.5:
                blue = (430, 565)
        else:
            blue = _seg(t, 22, 30, (430, 565), (760, 600))
        # Purple cat: rests on the left (0-23, long-rest alert
        # fires at the default 20 s), then walks (23-30).
        if t < 23:
            cat = (250, 400)
        else:
            cat = _seg(t, 23, 30, (250, 400), (470, 390))
        return [orange, blue, cat]

    def _draw_pet(self, img, cx, cy, colour, label, moving):
        """Simple side-view pet figure, all one saturated colour
        so the colour mask sees one blob. Legs swing while the
        figure translates (rendering detail only)."""
        cx, cy = int(cx), int(cy)
        s = 0.72 if label == "cat" else 1.0
        bw, bh = int(120 * s), int(58 * s)      # body
        swing = int(14 * s * math.sin(self.t * 9.0)) if moving else 0
        # Tail (thick line, same colour).
        cv2.line(img, (cx - bw // 2, cy - bh // 3),
                 (cx - bw // 2 - int(34 * s), cy - bh), colour,
                 max(5, int(9 * s)))
        # Legs.
        for lx, ph in ((cx - bw // 3, swing), (cx - bw // 5, -swing),
                       (cx + bw // 5, -swing), (cx + bw // 3, swing)):
            cv2.line(img, (lx, cy + bh // 3),
                     (lx + ph, cy + bh // 3 + int(42 * s)), colour,
                     max(5, int(10 * s)))
        # Body.
        cv2.ellipse(img, (cx, cy), (bw // 2, bh // 2), 0, 0, 360,
                    colour, -1)
        # Head + ear(s).
        hx, hy = cx + bw // 2 + int(16 * s), cy - bh // 2
        hr = int(30 * s)
        if label == "cat":
            for ex in (-hr // 2, hr // 2):
                pts = np.array([[hx + ex - 9, hy - hr + 8],
                                [hx + ex + 9, hy - hr + 8],
                                [hx + ex, hy - hr - 16]], np.int32)
                cv2.fillPoly(img, [pts], colour)
        else:
            cv2.ellipse(img, (hx - hr // 2, hy - hr // 3),
                        (int(11 * s), int(24 * s)), 25, 0, 360,
                        colour, -1)
        cv2.circle(img, (hx, hy), hr, colour, -1)
        cv2.ellipse(img, (hx + hr, hy + hr // 3),
                    (int(18 * s), int(11 * s)), 0, 0, 360, colour, -1)
        cv2.circle(img, (hx + hr // 3, hy - hr // 4), 4, SIM_DARK, -1)

    def frame(self):
        img = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        # Yard colours are LOW saturation: the sim detector's
        # pet masks require S >= 80, so only the pets pass.
        img[:] = (105, 125, 95)                     # grass
        cv2.rectangle(img, (0, 0), (self.w, 210), (170, 165, 150), -1)
        cv2.rectangle(img, (0, 190), (self.w, 215), (120, 110, 95), -1)
        for x in range(40, self.w, 110):            # fence posts
            cv2.rectangle(img, (x, 150), (x + 12, 215),
                          (110, 100, 85), -1)
        cv2.rectangle(img, (90, 60), (330, 190), (150, 140, 135), -1)
        cv2.rectangle(img, (150, 105), (215, 190), (95, 90, 85), -1)
        cv2.circle(img, (1140, 80), 42, (185, 190, 175), -1)  # pale sun
        cv2.ellipse(img, (640, 560), (520, 120), 0, 0, 360,
                    (95, 115, 85), -1)              # worn patch
        pos = self._positions(self.t)
        pos_next = self._positions(self.t + 0.2)
        order = sorted(range(3), key=lambda i: pos[i][1])
        for i in order:
            moving = math.hypot(pos_next[i][0] - pos[i][0],
                                pos_next[i][1] - pos[i][1]) > 3
            self._draw_pet(img, pos[i][0], pos[i][1], SIM_PETS[i],
                           SIM_LABELS[i], moving)
        self.t += 1.0 / self.fps
        return img


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def overlay_result(frame, tracker, t):
    """Pet boxes + activity labels + trails."""
    out = frame.copy()
    for tr in tracker.tracks.values():
        colour = ACTIVITY_COLOURS[tr["activity"]]
        pet_colour = PET_COLOURS[(tr["id"] - 1) % len(PET_COLOURS)]
        x, y, bw, bh = [int(v) for v in tr["box"]]
        pts = [(int(px), int(py)) for px, py, pt in tr["trail"]
               if t - pt <= 2.0]
        for a, b in zip(pts, pts[1:]):
            cv2.line(out, a, b, pet_colour, 2)
        cv2.rectangle(out, (x, y), (x + bw, y + bh), colour, 3)
        tag = f"P{tr['id']} {tr['label']} {tr['activity']}"
        lx = max(5, min(x, out.shape[1] - 340))
        ly = max(26, y - 10)
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX,
                                      0.62, 2)
        cv2.rectangle(out, (lx - 4, ly - th - 6), (lx + tw + 4, ly + 6),
                      (15, 15, 15), -1)
        cv2.putText(out, tag, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX,
                    0.62, colour, 2)
    if (tracker.last_alert is not None
            and t - tracker.last_alert[0] <= 4.0):
        text = tracker.last_alert[1]
        cv2.rectangle(out, (0, 0), (out.shape[1], 44), (30, 30, 160), -1)
        cv2.putText(out, text, (16, 31), cv2.FONT_HERSHEY_SIMPLEX,
                    0.72, (255, 255, 255), 2)
    return out


def draw_strip(tracker, w=VIDEO_W, h=STRIP_H):
    """Activity totals as a stacked bar + legend + last event."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = (24, 24, 24)
    cv2.putText(img, "ACTIVITY TOTALS (pet-seconds, all tracks)",
                (24, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                (220, 220, 220), 2)
    total = sum(tracker.activity_seconds.values())
    bx, by, bw, bh = 24, 52, w - 48, 34
    cv2.rectangle(img, (bx, by), (bx + bw, by + bh), (60, 60, 60), 1)
    x = bx
    for act in ACTIVITIES:
        frac = (tracker.activity_seconds[act] / total
                if total > 0 else 0.0)
        seg = int(frac * bw)
        if seg > 0:
            cv2.rectangle(img, (x, by), (x + seg, by + bh),
                          ACTIVITY_COLOURS[act], -1)
        x += seg
    lx = 24
    for act in ACTIVITIES:
        cv2.rectangle(img, (lx, 104), (lx + 18, 122),
                      ACTIVITY_COLOURS[act], -1)
        text = f"{act} {tracker.activity_seconds[act]:.0f}s"
        cv2.putText(img, text, (lx + 24, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
        (tw, _th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX,
                                       0.55, 1)
        lx += 24 + tw + 34
    if tracker.events:
        et, text = tracker.events[-1]
        cv2.putText(img, f"last event  {et:.1f}s  {text}"[:78],
                    (24, 156), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                    (175, 175, 175), 1)
    return img


def draw_panel(tracker, t, mode_label, w=PANEL_W, h=CANVAS_H):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = (18, 18, 18)
    lines = [
        ("PET ACTIVITY", 0.72, (0, 220, 220), 2),
        (mode_label, 0.55, (200, 200, 200), 1),
        (f"t = {t:5.1f} s", 0.55, (200, 200, 200), 1),
        ("", 0.5, (0, 0, 0), 1),
        (f"PETS NOW: {tracker.fresh_count()}", 0.62,
         (235, 235, 235), 2),
        (f"peak: {tracker.peak_pets}   tracks: "
         f"{tracker.next_id - 1}", 0.52, (200, 200, 200), 1),
        ("", 0.5, (0, 0, 0), 1),
    ]
    ranked = sorted(tracker.tracks.values(),
                    key=lambda tr: -(tr["last_seen"] - tr["born"]))[:5]
    for tr in ranked:
        colour = ACTIVITY_COLOURS[tr["activity"]]
        lines.append((f"P{tr['id']} {tr['label']}: "
                      f"{tr['activity']}", 0.56, colour, 2))
        lines.append((f"   {tr['speed_bl_s']:.2f} body-len/s  "
                      f"{tr['distance_bl']:.0f} BL", 0.5,
                      (190, 190, 190), 1))
    lines.append(("", 0.5, (0, 0, 0), 1))
    lines.append(("TOTALS (pet-seconds)", 0.55, (235, 235, 235), 2))
    for act in ACTIVITIES:
        lines.append((f"{act}: "
                      f"{tracker.activity_seconds[act]:.1f} s",
                      0.55, ACTIVITY_COLOURS[act], 2))
    lines.append(("", 0.5, (0, 0, 0), 1))
    lines.append((f"LONG-REST ALERTS: {tracker.alerts}", 0.58,
                  (80, 80, 240) if tracker.alerts else (235, 235, 235),
                  2))
    lines.append((f"(rest >= {tracker.long_rest_s:.0f} s)", 0.48,
                  (160, 160, 160), 1))
    y = 32
    for text, scale, colour, thick in lines:
        if text:
            cv2.putText(img, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, colour, thick)
        y += 26
    note = ["activity = tracked speed", "+ proximity heuristic,",
            "not a trained classifier."]
    y = h - 66
    for text in note:
        cv2.putText(img, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.46, (150, 150, 150), 1)
        y += 24
    return img


def draw_canvas(frame, tracker, t, mode_label):
    shown = overlay_result(frame, tracker, t)
    video = cv2.resize(shown, (VIDEO_W, VIDEO_H))
    canvas = np.zeros((CANVAS_H, WORK_W, 3), dtype=np.uint8)
    canvas[0:VIDEO_H, 0:VIDEO_W] = video
    canvas[VIDEO_H:CANVAS_H, 0:VIDEO_W] = draw_strip(tracker)
    canvas[0:CANVAS_H, VIDEO_W:WORK_W] = draw_panel(
        tracker, t, mode_label)
    return canvas


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Pet activity monitor -- dog/cat tracking "
                    "with RESTING/WALKING/RUNNING/PLAYING states.")
    ap.add_argument("--source", default="pick",
                    help="video file, webcam index, or 'pick' "
                         "(default: pick = file-picker dialog)")
    ap.add_argument("--simulate", action="store_true",
                    help="run on the rendered yard instead of a "
                         "video file")
    ap.add_argument("--duration", "--max-seconds", dest="duration",
                    type=float, default=30.0,
                    help="stop after this many seconds of video "
                         "(default 30)")
    ap.add_argument("--loop", action="store_true",
                    help="loop the input video until --duration; "
                         "tracks reset at each wrap")
    ap.add_argument("--no-display", action="store_true",
                    help="do not open a display window")
    ap.add_argument("--out", default="output.mp4",
                    help="output video path (default output.mp4)")
    ap.add_argument("--model", default=None,
                    help="yolov8n.onnx path (default: next to script)")
    ap.add_argument("--conf", type=float, default=CONF,
                    help="dog/cat confidence threshold")
    ap.add_argument("--long-rest", type=float,
                    default=DEFAULT_LONG_REST_S,
                    help="seconds of continuous RESTING before a "
                         "long-rest alert (default 20)")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    weights = args.model or os.path.join(here, "yolov8n.onnx")
    stem = os.path.splitext(args.out)[0]
    events_path = stem + "_events.log"
    summary_path = stem + "_summary.txt"

    sim = PetSim() if args.simulate else None
    cap = None
    total_frames = None
    if sim is None:
        cap = open_source(args.source)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    max_frames = int(args.duration * FPS)

    writer = cv2.VideoWriter(args.out,
                             cv2.VideoWriter_fourcc(*"mp4v"),
                             FPS, (WORK_W, CANVAS_H))
    if not writer.isOpened():
        print(f"Could not open video writer for {args.out!r}")
        sys.exit(1)

    detector = None if args.simulate else YoloPetDetector(
        weights, conf=args.conf)
    tracker = PetTracker(long_rest_s=args.long_rest)
    if not args.no_display:
        cv2.namedWindow("Pet activity monitor", cv2.WINDOW_NORMAL)

    frame_no = 0
    t = 0.0
    started = time.time()
    mode_label = "SIMULATION" if args.simulate else "REAL MODE"
    loop_passes = 0

    while frame_no < max_frames:
        if sim is not None:
            raw = sim.frame()
        else:
            ok, raw = cap.read()
            if not ok:
                if args.loop and total_frames:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    loop_passes += 1
                    tracker.on_loop(t)
                    continue
                break
        frame = cv2.resize(raw, (WORK_W, WORK_H))

        if frame_no % DETECT_EVERY == 0:
            pets = (sim_detect(frame) if sim is not None
                    else detector.detect(frame))
            tracker.update(pets, t)

        canvas = draw_canvas(frame, tracker, t, mode_label)
        writer.write(canvas)
        if not args.no_display:
            cv2.imshow("Pet activity monitor", canvas)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
        frame_no += 1
        t = frame_no / FPS

    writer.release()
    if cap is not None:
        cap.release()
    if not args.no_display:
        cv2.destroyAllWindows()

    summ = tracker.summary(t, frame_no, loop_passes)
    with open(events_path, "w", encoding="utf-8") as fh:
        for et, text in tracker.events:
            fh.write(f"{et:7.1f}s  {text}\n")
    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write("Pet activity monitor\n")
        fh.write(f"mode: {mode_label}\n")
        fh.write(f"duration: {summ['duration_s']} s "
                 f"({summ['frames']} frames)\n")
        fh.write(f"detection rounds: {summ['detection_rounds']}\n")
        fh.write(f"pet detections: {summ['pet_detections']}\n")
        fh.write(f"pet tracks: {summ['tracks']} "
                 f"(track segments, not distinct pets)\n")
        fh.write(f"peak pets in frame: {summ['peak_pets']}\n")
        fh.write("activity totals (pet-seconds, summed over "
                 "tracks; activity is a speed/proximity "
                 "heuristic, not a trained classifier):\n")
        for act in ACTIVITIES:
            fh.write(f"  {act}: "
                     f"{summ['activity_seconds'][act]} s\n")
        fh.write(f"long-rest alerts: {summ['alerts']} "
                 f"(threshold {args.long_rest:.0f} s continuous "
                 f"RESTING)\n")
        fh.write("per-pet (longest-lived tracks):\n")
        for tr in summ["top_tracks"]:
            acts = "  ".join(
                f"{a} {tr['activity_seconds'][a]}s"
                for a in ACTIVITIES)
            fh.write(f"  P{tr['id']} {tr['label']}: seen "
                     f"{tr['seen_s']} s, travelled "
                     f"{tr['distance_bl']} body-lengths; {acts}\n")
        fh.write(f"loop passes: {summ['loop_passes']} "
                 f"(tracks reset at each wrap)\n")
        fh.write("events:\n")
        for et, text in tracker.events:
            fh.write(f"  {et:7.1f}s  {text}\n")

    wall = time.time() - started
    print(f"Done: {frame_no} frames in {t:.1f} s of video "
          f"({wall:.0f} s wall time)")
    print(f"  rounds: {summ['detection_rounds']} | pets: "
          f"{summ['pet_detections']} | tracks: {summ['tracks']} "
          f"| peak pets: {summ['peak_pets']}")
    print("  activity pet-seconds: " + "  ".join(
        f"{a} {summ['activity_seconds'][a]}" for a in ACTIVITIES))
    print(f"  long-rest alerts: {summ['alerts']} "
          f"| loops: {summ['loop_passes']}")
    for tr in summ["top_tracks"]:
        print(f"  P{tr['id']} {tr['label']}: seen {tr['seen_s']} s, "
              f"{tr['distance_bl']} body-lengths")
    print(f"  video: {args.out}")
    print(f"  events: {events_path}")
    print(f"  summary: {summary_path}")


if __name__ == "__main__":
    main()
