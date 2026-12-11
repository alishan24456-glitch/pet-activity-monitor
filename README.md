# Pet Activity Monitor — dog/cat tracking with RESTING / WALKING / RUNNING / PLAYING states

One camera in, a live pet-activity board out:

- **Pets** — YOLOv8n dog (COCO 16) and cat (COCO 15) detection
  (OpenCV DNN — no torch/ultralytics needed at run time) every
  3rd frame, centroid tracking with persistent IDs and trails.
- **Activity states** — each pet's tracked speed, normalised by
  its own box width (body-lengths per second, so near and far
  pets are judged on the same scale; box growth as a pet moves
  toward the camera also counts), gives **RESTING** (< 0.18
  body-lengths/s), **WALKING**, or **RUNNING** (≥ 0.75). Two
  pets close together (centres within ~1.4 body-lengths) and
  both moving read **PLAYING**. A new state must persist 0.4 s
  before it replaces the old one, so one jittery box cannot
  flip the board.
- **Live board** — pets in frame, peak, track count, each pet's
  activity, speed and distance travelled (body-lengths),
  activity totals in pet-seconds, and a stacked activity bar
  under the video.
- **Long-rest alert** — a pet continuously RESTING for
  `--long-rest` seconds (default 20) raises one alert per rest
  episode: a red banner on the video, a counter on the panel,
  and a timestamped line in the event log. Built for a pet
  camera: "has not moved in a while — check in".

## Honest framing

- Activity is **inferred from tracked box speed and proximity,
  not from a trained behaviour classifier**. A pet chewing a
  toy while lying down reads RESTING; two leashed dogs walking
  side by side can read PLAYING; a panning camera inflates
  every speed. It is a monitor board, not a veterinary
  behaviour judgement.
- Track counts are track segments, not distinct pets: a pet
  missed for over ~1 s, or leaving and re-entering the frame,
  gets a new ID. Totals are pet-seconds summed over tracks.
- Speeds are in body-lengths per second, not m/s — there is no
  camera calibration, so no real-world distance is claimed.

## Demo (real footage)

`pet-activity-monitor-demo.mp4` — real free-license stock
footage, **"Couple walking with their dogs through a park"**
(Mixkit video 10366, Mixkit free license; downloaded fresh for
this project, never used by any earlier project). Two leashed
dogs — a brown spaniel-type and a white lab-type — standing
and walking toward/with the camera in a tree-lined park,
16.7 s looped once to 30 s (loop logged in the event log;
tracks reset at the wrap). H.264 copy in
`../project-demos/linkedin-h264/` (codec-verified h264,
yuv420p, faststart).

Measured on the demo (see
`pet-activity-monitor-demo_summary.txt` for exact counters):
900 frames, 300 detection rounds, 402 pet detections, 6 track
segments (the 2 dogs across the loop, plus a 1.2 s fragment at
the start of each pass while the dogs are still small in
frame), peak 2 pets in frame. Activity totals: RESTING 18.2
pet-seconds (the couple pauses and talks), WALKING 32.9,
RUNNING 0.5 and PLAYING 0.8 (both from the short start-of-pass
fragment, not real running/playing — the dogs are leashed and
never run or play in this clip). **Long-rest alerts: 0** — no
pet rests continuously for 20 s in the clip, so the alert did
not fire on real footage; it is verified in simulation only
(below). Frames inspected at 5 s, 15 s and 25 s: both dogs
boxed and labelled WALKING with speeds 0.23–0.59
body-lengths/s, side panel and stacked totals bar live, no
text overflow.

## Simulation (internal logic check only — NOT the demo)

`--simulate` renders a yard with three coloured pet figures
(two dogs, one cat) on a 30 s routine: one dog runs, the two
dogs circle close together (playing), then walk and rest,
while the cat rests for over 20 s and then walks off. The sim
detector finds the pets from rendered pixels with colour
masks — the tracker and activity logic are the exact same
code as real mode, and the detector never reads the
simulation's ground truth. Verified 11 Dec 2026: 900 frames,
900 pet detections (exactly 3 per round), 3 tracks, peak 3,
RESTING 46.6 / WALKING 25.7 / RUNNING 4.7 / PLAYING 13.0
pet-seconds, and the long-rest alert fired at 20.0 s for the
resting cat. RUNNING, PLAYING and the long-rest alert are
therefore verified in simulation; on the real demo clip the
dogs only stand and walk (see above).

## Run it (Windows CMD)

```bat
pip install -r requirements.txt
python pet_activity_monitor.py                   :: file picker
python pet_activity_monitor.py --source pick
python pet_activity_monitor.py --source 0        :: webcam
python pet_activity_monitor.py --source pets.mp4 --loop --out demo.mp4
python pet_activity_monitor.py --source pets.mp4 --long-rest 60
python pet_activity_monitor.py --simulate --out sim.mp4
```

Press **Q** to quit. Options: `--duration` (default 30 s;
`--max-seconds` also works), `--loop`, `--no-display`, `--out`
(default `output.mp4`), `--conf`, `--model`, `--long-rest`
(default 20). The event log and summary are written next to
the output as `<output>_events.log` / `<output>_summary.txt`.

`yolov8n.onnx` is included; if it is missing the script tries
a one-time Ultralytics export.

## Stack

Python, OpenCV (DNN), NumPy, YOLOv8n (ONNX).

Author: Abdul Hanan
