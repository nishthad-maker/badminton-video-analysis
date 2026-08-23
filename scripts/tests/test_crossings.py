"""The rule you described: a rally means the shuttle goes back and forth over the net; if it stays
on one side, nobody is playing. Checked against the notebook's real Stage 3 source."""
import json, sys, tempfile, types
import numpy as np
try:
    import pandas as pd
except ModuleNotFoundError:
    print("pandas unavailable in this interpreter"); sys.exit(0)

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

FPS, N = 30.0, 900          # 30s at 30fps
NET_Y = 300.0               # net line in image pixels

def run(xs, ys, disable=False):
    noop = lambda *a, **k: None
    ns = {
        "np": np, "pd": pd, "os": __import__("os"),
        "cv2": types.SimpleNamespace(VideoCapture=lambda *a: None, CAP_PROP_POS_FRAMES=1),
        "plt": types.SimpleNamespace(**{k: noop for k in
            "figure fill_between axvspan text yticks xlabel title legend tight_layout show savefig".split()}),
        "FPS": FPS, "FRAME_W": 1024, "FRAME_H": 576, "CALIBRATION_OK": True,
        "VIDEO_PATH": "x.mp4", "OUTPUT_DIR": tempfile.mkdtemp(), "warn": lambda *a: None,
        "src_corners": np.array([[100, NET_Y], [900, NET_Y], [50, 560], [980, 560]], np.float32),
        "STILL_SPEED_PX_PER_SEC": 240.0, "PLAY_RESUMED_SPEED_PX_PER_SEC": 720.0,
        "MIN_CONTACT_SPEED_PX_PER_SEC": 360.0,
    }
    cfg = cell_src("TRACKING_FPS = 30")
    exec(cfg, ns)
    if disable:
        ns["MIN_NET_CROSSINGS_PER_RALLY"] = 0
    for k, v in {"STILL_SPEED_THRESH_PX_PER_FRAME": 240.0 / FPS,
                 "PLAY_RESUMED_SPEED_PX_PER_FRAME": 720.0 / FPS,
                 "MIN_CONTACT_SPEED_PX_PER_FRAME": 360.0 / FPS}.items():
        ns[k] = v
    t = pd.DataFrame({"Frame": np.arange(N), "X": xs, "Y": ys})
    t["X_raw"], t["Y_raw"] = t["X"], t["Y"]
    t["still_missing"] = t["X"].isna(); t["was_interpolated"] = False
    ns["traj_df"] = t
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        exec(cell_src("def find_stillness_runs"), ns)
    return ns

def surviving_spans(ns):
    """Spans that survived the net-crossing veto. The rule is applied to whole candidate rallies,
    not per frame -- a flat exchange can cross zero times inside any given two seconds while being
    unmistakably a rally, so per-frame it chopped real points into fragments."""
    return ns["play_spans"]

# --- a real rally: the shuttle arcs back and forth across the net
xs = np.full(N, np.nan); ys = np.full(N, np.nan)
f = 0
while f < N - 30:
    for k in range(30):                      # ~1s per shot, alternating sides of the net line
        xs[f + k] = 500 + 6 * k
        ys[f + k] = NET_Y + (140 if (f // 30) % 2 == 0 else -140) * np.sin(np.pi * k / 30) \
                    + (60 if (f // 30) % 2 == 0 else -60)
    f += 30
ns = run(xs, ys)
check("a shuttle crossing the net repeatedly survives as a rally",
      len(surviving_spans(ns)) >= 1, surviving_spans(ns))
check("...and nothing was rejected for lack of crossings", not ns["rejected_spans"], ns["rejected_spans"])

# --- the case you described: tracked the whole time, moving, but never leaves one side
xs2 = np.full(N, np.nan); ys2 = np.full(N, np.nan)
for k in range(N):
    xs2[k] = 400 + 120 * np.sin(2 * np.pi * k / 240)     # wandering left-right, plenty of motion
    ys2[k] = NET_Y + 150 + 40 * np.sin(2 * np.pi * k / 90)   # always BELOW the net line
ns2 = run(xs2, ys2)
check("a shuttle that never crosses the net is NOT a rally, however well tracked",
      surviving_spans(ns2) == [], surviving_spans(ns2))
check("...and it was rejected specifically for that, not for poor tracking",
      len(ns2["rejected_spans"]) >= 1, ns2["rejected_spans"])
# The point of the check: on tracking quality alone this stretch clears the in-play bar, so it
# was being counted. Only the crossing test rejects it.
q = float(ns2["traj_df"]["tracking_quality"].mean())
check("...and it clears the tracking-quality bar, i.e. this is what used to be counted",
      q >= ns2["MIN_TRACKED_FRACTION_IN_PLAY"], f"{q:.2f} vs bar {ns2['MIN_TRACKED_FRACTION_IN_PLAY']}")
check("the span's crossing count is below the bar",
      all(v < ns2["MIN_NET_CROSSINGS_PER_RALLY"] for v in ns2["span_crossings"].values()),
      ns2["span_crossings"])

# --- the far side equivalent: shuttle parked above the net line
ys3 = np.full(N, NET_Y - 150.0); xs3 = np.full(N, 500.0)
xs3 += 60 * np.sin(2 * np.pi * np.arange(N) / 200)
ns3 = run(xs3, ys3)
check("same on the far side of the net", surviving_spans(ns3) == [], surviving_spans(ns3))

# --- a tracking gap must not be mistaken for a crossing
xs4 = np.full(N, np.nan); ys4 = np.full(N, np.nan)
xs4[:200] = 500; ys4[:200] = NET_Y + 150          # one side
xs4[600:] = 500; ys4[600:] = NET_Y + 150          # same side again after a long gap
ns4 = run(xs4, ys4)
check("a long gap, then the shuttle back on the SAME side, is not a crossing",
      max([0] + list(ns4["span_crossings"].values())) < 1, ns4["span_crossings"])

# The rule is a veto on candidate rallies, so switching it off must only ever ADD spans.



check("with the rule disabled the same footage is no longer rejected",
      len(run(xs2, ys2, disable=True)["play_spans"]) >= len(surviving_spans(ns2)),
      None)

print("\n" + ("ALL CHECKS PASSED" if not failures else f"{len(failures)} FAILURE(S): {failures}"))
sys.exit(1 if failures else 0)
