"""Checks the new counting rule -- the serve/receive corner is not counted -- and the batched
frame reader, against the notebook's real cell source."""
import json, sys, tempfile, types
import numpy as np
try:
    import pandas as pd
except ModuleNotFoundError:
    pd = types.SimpleNamespace()   # not needed: only pure-python helpers are exercised here

NB = r"c:\Users\HP\OneDrive\Documents\badminton-video-analysis\notebooks\pipeline.ipynb"
CELLS = [c for c in json.load(open(NB, encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
failures = []

def cell_src(sig):
    m = ["".join(c["source"]) for c in CELLS if sig in "".join(c["source"])]
    assert len(m) == 1, f"{sig!r} matched {len(m)}"
    return m[0]

def check(label, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {label}{'' if cond else '  -> ' + str(detail)}")
    if not cond: failures.append(label)

ns = {"np": np, "pd": pd, "FPS": 60.0}
# commit_zone_track lives in the corner-tracking cell, which also runs the whole stage -- pull the
# function out on its own.
whole = cell_src("def commit_zone_track")
fn = whole[whole.index("def commit_zone_track"):whole.index("# Which frames to sample")]
exec(fn, ns)
commit = ns["commit_zone_track"]

S = lambda zones: [(i * 6, z) for i, z in enumerate(zones)]
DWELL = 2

print("the serve/receive corner must not be counted:")
seq = ["mid-right"] * 6 + ["back-left"] * 6 + ["front-right"] * 6
_, v = commit(S(seq), DWELL, initial_zone="mid-right")
check("standing in mid-right to serve scores no visit for mid-right",
      [x["zone"] for x in v] == ["back-left", "front-right"], [x["zone"] for x in v])
_, v_unseeded = commit(S(seq), DWELL)
check("...whereas without the seed it would have (the old behaviour)",
      [x["zone"] for x in v_unseeded] == ["mid-right", "back-left", "front-right"],
      [x["zone"] for x in v_unseeded])
check("exactly one visit is removed, not the whole first movement",
      len(v_unseeded) - len(v) == 1, (len(v_unseeded), len(v)))

_, v = commit(S(["mid-right"] * 6 + ["back-left"] * 6 + ["mid-right"] * 6), DWELL,
              initial_zone="mid-right")
check("RETURNING to the serve corner later does count",
      [x["zone"] for x in v] == ["back-left", "mid-right"], [x["zone"] for x in v])

_, v = commit(S(["mid-right"] * 20), DWELL, initial_zone="mid-right")
check("a rally where the player never leaves the serve corner scores zero visits", v == [], v)

_, v = commit(S([None] * 4 + ["back-left"] * 6), DWELL, initial_zone="front-left")
check("the seed still applies when the first samples have no detection",
      [x["zone"] for x in v] == ["back-left"], [x["zone"] for x in v])

# --- the batched single-pass frame reader
print("\nthe batched frame reader:")
class FakeCap:
    def __init__(self, *a): self.pos, self.seeks = 0, 0
    def grab(self):
        self.pos += 1
        return self.pos <= 1000
    def retrieve(self): return True, f"frame{self.pos - 1}"
    def set(self, *a): self.seeks += 1
    def release(self): pass

made = []
def factory(*a):
    c = FakeCap(); made.append(c); return c

ns2 = {"np": np, "pd": pd, "FPS": 60.0, "VIDEO_PATH": "x.mp4", "YOLO_BATCH_SIZE": 8,
       "cv2": types.SimpleNamespace(VideoCapture=factory, CAP_PROP_POS_FRAMES=1),
       "yolo_model": None, "PERSON_CLASS_ID": 0, "classify_zone": lambda x, y: "mid-left",
       "CALIBRATION_OK": False, "NEAR_PLAYER_AMBIGUITY_MARGIN_PX": 40.0}
batch_src = cell_src("def iter_frame_batches")
exec(batch_src[batch_src.index("def iter_frame_batches"):batch_src.index("def detect_people_batch")], ns2)
want = [5, 6, 7, 50, 51, 200, 201, 202, 900]
got = []
for nums, frames in ns2["iter_frame_batches"](want, batch_size=4):
    check(f"batch of {len(nums)} is within the requested size", len(nums) <= 4, len(nums))
    got.extend(nums)
    check("frames line up with their numbers",
          all(f == f"frame{n}" for n, f in zip(nums, frames)), (nums, frames))
check("every requested frame is returned, in order", got == sorted(want), got)
check("the video is opened once and never seeked (sequential decode)",
      len(made) == 1 and made[0].seeks == 0, (len(made), made[0].seeks if made else None))
check("decoding stops at the last wanted frame, not the end of the file",
      made[0].pos <= 902, made[0].pos)

got2 = list(ns2["iter_frame_batches"]([], batch_size=4))
check("no wanted frames means no decoding at all", got2 == [] and len(made) == 1, len(made))

print("\n" + ("ALL CHECKS PASSED" if not failures else f"{len(failures)} FAILURE(S): {failures}"))
sys.exit(1 if failures else 0)
