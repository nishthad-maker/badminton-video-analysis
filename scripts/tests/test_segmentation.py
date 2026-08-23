"""End-to-end Stage 3: a synthetic match through the notebook's real cells.

This is the suite that keeps catching the expensive class of bug -- a rally silently disappearing,
or dead time being counted -- because those show up as a wrong COUNT rather than an exception.
Everything below runs the actual cell source; only the video, YOLO and the clock are stubbed.
"""
import contextlib, io, json, sys, tempfile, types
import numpy as np, pandas as pd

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

FPS, NET_Y = 30.0, 300.0
RALLY_S, DEAD_S, N_POINTS, LEAD = 8.0, 6.0, 6, 60
POINT_F = int((RALLY_S + DEAD_S) * FPS)
N = LEAD + N_POINTS * POINT_F


def build():
    """Six points. During a rally the shuttle arcs back and forth ACROSS the net line; between
    points it is untracked, or sitting on the floor on one side."""
    xs, ys = np.full(N, np.nan), np.full(N, np.nan)
    rallies = []
    for i in range(N_POINTS):
        a = LEAD + i * POINT_F
        b = a + int(RALLY_S * FPS)
        rallies.append((a, b))
        shot = int(0.8 * FPS)                       # ~0.8s per shot
        f = a
        side = 1
        while f < b:
            for k in range(shot):
                if f >= b:
                    break
                # one arc, entirely on `side` of the net, peaking away from it
                ys[f] = NET_Y + side * (40 + 130 * np.sin(np.pi * k / shot))
                xs[f] = 400 + 200 * np.sin(2 * np.pi * f / (4 * shot))
                f += 1
            side *= -1                              # the shuttle is returned: it crosses the net
        # dead time: the shuttle lies on the floor on the near side, then is untracked
        for k in range(int(1.5 * FPS)):
            if b + k < N:
                xs[b + k], ys[b + k] = 500 + 12 * i, NET_Y + 170
    return xs, ys, rallies


def run(xs, ys, **overrides):
    noop = lambda *a, **k: None
    warnings = []
    ns = {
        "np": np, "pd": pd, "os": __import__("os"),
        "cv2": types.SimpleNamespace(VideoCapture=lambda *a: None, CAP_PROP_POS_FRAMES=1),
        "plt": types.SimpleNamespace(**{k: noop for k in
            "figure fill_between axvspan text yticks xlabel title legend tight_layout show savefig".split()}),
        "FPS": FPS, "FRAME_W": 1024, "FRAME_H": 576, "CALIBRATION_OK": True,
        "VIDEO_PATH": "x.mp4", "OUTPUT_DIR": tempfile.mkdtemp(),
        "warn": lambda stage, msg: warnings.append(stage),
        "src_corners": np.array([[100, NET_Y], [900, NET_Y], [50, 560], [980, 560]], np.float32),
        "STILL_SPEED_PX_PER_SEC": 240.0, "PLAY_RESUMED_SPEED_PX_PER_SEC": 720.0,
        "MIN_CONTACT_SPEED_PX_PER_SEC": 360.0,
    }
    with contextlib.redirect_stdout(io.StringIO()):
        exec(cell_src("TRACKING_FPS = 30"), ns)
    ns.update({"STILL_SPEED_THRESH_PX_PER_FRAME": 240.0 / FPS,
               "PLAY_RESUMED_SPEED_PX_PER_FRAME": 720.0 / FPS,
               "MIN_CONTACT_SPEED_PX_PER_FRAME": 360.0 / FPS})
    # The court geometry cell 17 would normally build, so the serve helpers in cell 28 can import.
    import cv2 as _cv2
    fw = int(round(ns["COURT_WIDTH_M"] * ns["SCALE_PX_PER_M"]))
    fh = int(round(ns["COURT_LENGTH_M"] * ns["SCALE_PX_PER_M"]))
    dst = np.array([[0, 0], [fw, 0], [0, fh], [fw, fh]], np.float32)
    ns.update({
        "FLAT_WIDTH_PX": fw, "FLAT_HEIGHT_PX": fh,
        "homography": _cv2.getPerspectiveTransform(ns["src_corners"], dst),
        "net_image_y": NET_Y,
        "classify_zone": lambda x, y: "mid-left",
        "in_service_box_region": lambda x, y: True,
        "yolo_model": None, "PERSON_CLASS_ID": 0,
    })
    ns["cv2"] = _cv2
    ns.update(overrides)
    t = pd.DataFrame({"Frame": np.arange(N), "X": xs, "Y": ys})
    t["X_raw"], t["Y_raw"] = t["X"], t["Y"]
    t["still_missing"] = t["X"].isna(); t["was_interpolated"] = False
    ns["traj_df"] = t
    with contextlib.redirect_stdout(io.StringIO()):
        exec(cell_src("def find_stillness_runs"), ns)
        exec(cell_src("def iter_frame_batches"), ns)
        ns["identify_server"] = lambda f, cap: ("near", True)
        ns["find_serve_postures"] = lambda a, b, cap: []
        ns["is_low_serve_contact"] = lambda f, cap: True
        exec(cell_src("REFINE_FRAMES = max"), ns)
        exec(cell_src("rally_state_by_frame = {f:"), ns)
    ns["_warnings"] = warnings
    return ns


xs, ys, TRUE = build()
ns = run(xs, ys)
rdf = ns["rallies_df"]
live = sum(1 for v in ns["rally_state_by_frame"].values() if v == "LIVE") / N

print(f"synthetic match: {N_POINTS} points of {RALLY_S:g}s play + {DEAD_S:g}s dead, {N / FPS:.0f}s total")
print(rdf[["rally_id", "start_sec", "end_sec", "duration_sec", "start_reason", "end_reason"]].round(1).to_string(index=False))
print(f"LIVE {live:.0%} (true {RALLY_S / (RALLY_S + DEAD_S):.0%})")

check(f"all {N_POINTS} points found", len(rdf) == N_POINTS, len(rdf))
check("LIVE fraction is close to the truth", abs(live - RALLY_S / (RALLY_S + DEAD_S)) < 0.15, f"{live:.0%}")
check("no rally is a merger of several points",
      bool((rdf["duration_sec"] < RALLY_S * 1.6).all()) if len(rdf) else False,
      rdf["duration_sec"].round(1).tolist() if len(rdf) else None)

pred = np.zeros(N, bool)
for r in rdf.itertuples():
    pred[int(r.start_frame):int(r.end_frame) + 1] = True
truth = np.zeros(N, bool)
for a, b in TRUE:
    truth[a:b] = True
check("play is kept (>=80% of true rally frames)", (pred & truth).sum() / truth.sum() >= 0.80,
      f"{(pred & truth).sum() / truth.sum():.0%}")
check("dead time is excluded (>=85% of true dead frames)",
      (~pred & ~truth).sum() / (~truth).sum() >= 0.85, f"{(~pred & ~truth).sum() / (~truth).sum():.0%}")
check("every span is accounted for -- no rally silently dropped",
      len(rdf) == len(ns["play_spans"]), (len(rdf), len(ns["play_spans"])))

# The regression that deleted a 22-second rally: a formation late in a span must not erase the
# play before it.
span = ns["play_spans"][0]
late = span[1] - int(1.0 * FPS)
ns2 = run(xs, ys)
ns2["find_serve_postures"] = lambda a, b, cap: [(late, late + int(0.5 * FPS))] if a <= late <= b else []
with contextlib.redirect_stdout(io.StringIO()):
    exec(cell_src("REFINE_FRAMES = max"), ns2)
first = ns2["rallies_df"]
check("a formation late in a span does not delete the play before it",
      len(first) >= len(rdf) and int(first.iloc[0]["start_frame"]) <= span[0] + int(1.0 * FPS),
      (len(first), int(first.iloc[0]["start_frame"]) if len(first) else None, span))

# Disabling the crossing test must only ever ADD play, never remove it -- it is a veto, not a gate.
ns3 = run(xs, ys, MIN_NET_CROSSINGS_IN_WINDOW=0)
live3 = sum(1 for v in ns3["rally_state_by_frame"].values() if v == "LIVE") / N
check("switching the crossing test off is a strict relaxation", live3 >= live - 1e-9, (live, live3))

print("\n" + ("ALL CHECKS PASSED" if not failures else f"{len(failures)} FAILURE(S): {failures}"))
sys.exit(1 if failures else 0)
