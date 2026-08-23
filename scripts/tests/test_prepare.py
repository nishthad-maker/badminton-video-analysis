"""The prepare-video stage decides whether to trim, re-encode, both, or leave the file alone --
and derives the speed thresholds from whatever frame rate it settles on. Both are pure arithmetic
and both are easy to get silently wrong, so they are checked here against the real cell source."""
import json, sys, types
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

SRC = cell_src("MAX_ANALYSIS_SECONDS = MAX_ANALYSIS_MINUTES")
# The cell imports subprocess for real; drop that line so the stub below is what runs.
SRC = SRC.replace("import subprocess", "pass  # subprocess stubbed by the harness")

class Cap:
    def __init__(self, fps, n, w=1792, h=800): self.fps, self.n, self.w, self.h = fps, n, w, h
    def isOpened(self): return True
    def get(self, prop): return {1: self.fps, 2: self.w, 3: self.h, 4: self.n}[prop]
    def release(self): pass

def run(source_fps, source_seconds, tracking_fps, max_minutes, existing=(), tracknet_width=640,
        src_w=1792, src_h=800):
    """Returns (list of ffmpeg argv, resulting namespace)."""
    calls = []
    out_fps = tracking_fps if (tracking_fps and tracking_fps < source_fps) else source_fps
    out_secs = min(source_seconds, max_minutes * 60) if max_minutes else source_seconds

    def fake_run(cmds, **kw):
        calls.append(cmds)
        return types.SimpleNamespace(returncode=0, stderr="")

    def cap_for(path):
        if "tracknet" in path:
            w = tracknet_width if tracknet_width and tracknet_width < src_w else src_w
            return Cap(out_fps, int(out_secs * out_fps), w, round(src_h * w / src_w / 2) * 2)
        return Cap(out_fps, int(out_secs * out_fps), src_w, src_h)

    ns = {
        "os": types.SimpleNamespace(path=types.SimpleNamespace(
            join=lambda *a: "/out/" + a[-1], exists=lambda p: p in existing)),
        "cv2": types.SimpleNamespace(VideoCapture=cap_for, CAP_PROP_FPS=1, CAP_PROP_FRAME_WIDTH=2,
                                     CAP_PROP_FRAME_HEIGHT=3, CAP_PROP_FRAME_COUNT=4),
        "subprocess": types.SimpleNamespace(run=fake_run),
        "VIDEO_PATH": "/in/src.mp4", "VIDEO_NAME": "src", "OUTPUT_DIR": "/out",
        "FPS": source_fps, "SOURCE_FPS": source_fps,
        "TOTAL_FRAMES": int(source_seconds * source_fps), "FRAME_W": src_w, "FRAME_H": src_h,
        "TRACKNET_INPUT_WIDTH": tracknet_width,
        "TRACKING_FPS": tracking_fps, "MAX_ANALYSIS_MINUTES": max_minutes,
        "STILL_SPEED_PX_PER_SEC": 240.0, "PLAY_RESUMED_SPEED_PX_PER_SEC": 720.0,
        "MIN_CONTACT_SPEED_PX_PER_SEC": 360.0,
        "warn": lambda *a: ns.setdefault("_warnings", []).append(a[0]),
    }
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        exec(SRC, ns)
    return calls, ns

print("a long upload is cut to the first 5 minutes:")
cmds, ns = run(60.0, 20 * 60, 30, 5.0)
check("ffmpeg is told to stop at 300s",
      any("-t" in c and "300.0" in c for c in cmds), cmds)
check("and to re-encode at 30fps", any("fps=30" in " ".join(c) for c in cmds), cmds)
check("the analysed video is 5 minutes, not 20", abs(ns["TOTAL_FRAMES"] / ns["FPS"] - 300) < 2,
      ns["TOTAL_FRAMES"] / ns["FPS"])
check("a warning says the rest of the upload was ignored",
      any("only the first" in w or "Stage 0" in w for w in ns.get("_warnings", [])), ns.get("_warnings"))

print("\na short upload is not trimmed, only re-encoded:")
cmds, ns = run(60.0, 85.0, 30, 5.0)
check("no -t flag", not any("-t" in c for c in cmds), cmds)
check("still re-encoded to 30fps", any("fps=30" in " ".join(c) for c in cmds), cmds)
check("frame count halves (5100 -> 2550)", ns["TOTAL_FRAMES"] == 2550, ns["TOTAL_FRAMES"])
check("no analysis-window warning", not ns.get("_warnings"), ns.get("_warnings"))

print("\ntrim only, when the source is already at the analysis frame rate:")
cmds, ns = run(30.0, 12 * 60, 30, 5.0)
check("uses stream copy rather than a re-encode",
      any("copy" in c for c in cmds) and not any("fps=" in " ".join(c) for c in cmds), cmds)
check("still capped to 300s", abs(ns["TOTAL_FRAMES"] / ns["FPS"] - 300) < 2, ns["TOTAL_FRAMES"])

print("\nnothing to do:")
cmds, ns = run(30.0, 85.0, 30, 5.0)
check("a short video already at the target rate is not trimmed or re-timed",
      not any("-t" in c or "fps=" in " ".join(c) for c in cmds), cmds)
check("and VIDEO_PATH still points at the original", ns["VIDEO_PATH"] == "/in/src.mp4", ns["VIDEO_PATH"])
cmds, ns = run(60.0, 20 * 60, 0, 0)
check("both caps disabled means no trim and no re-time",
      not any("-t" in c or "fps=" in " ".join(c) for c in cmds), cmds)

print("\nan already-prepared file is reused rather than rebuilt:")
cmds, ns = run(60.0, 85.0, 30, 5.0, existing=("/out/src_30fps.mp4",))
check("the prepared file is not rebuilt",
      not any("fps=30" in " ".join(c) for c in cmds), cmds)
check("but VIDEO_PATH still switches to it", ns["VIDEO_PATH"] == "/out/src_30fps.mp4", ns["VIDEO_PATH"])

print("\nthe small TrackNet copy:")
cmds, ns = run(60.0, 85.0, 30, 5.0)
check("a separate 640px-wide copy is built for TrackNet",
      any("scale=640:-2" in " ".join(c) for c in cmds), cmds)
check("it is a different file from the analysis video",
      ns["TRACKNET_VIDEO_PATH"] != ns["VIDEO_PATH"], (ns["TRACKNET_VIDEO_PATH"], ns["VIDEO_PATH"]))
check("the analysis video keeps full resolution, so YOLO still sees big players",
      (ns["FRAME_W"], ns["FRAME_H"]) == (1792, 800), (ns["FRAME_W"], ns["FRAME_H"]))
check("scale factors map TrackNet pixels back to analysis pixels",
      abs(ns["TRACKNET_SCALE_X"] - 1792 / 640) < 1e-6, ns["TRACKNET_SCALE_X"])
check("the vertical factor is derived separately (ffmpeg rounds height to even)",
      abs(ns["TRACKNET_SCALE_Y"] - 800 / (round(800 * 640 / 1792 / 2) * 2)) < 1e-6,
      ns["TRACKNET_SCALE_Y"])
check("TrackNet sees under a fifth of the pixels per frame",
      ns["TRACKNET_W"] * ns["TRACKNET_H"] < 0.2 * 1792 * 800,
      f'{ns["TRACKNET_W"] * ns["TRACKNET_H"] / (1792 * 800):.0%}')
cmds, ns = run(60.0, 85.0, 30, 5.0, tracknet_width=0)
check("disabling it falls back to the analysis video at scale 1",
      ns["TRACKNET_VIDEO_PATH"] == ns["VIDEO_PATH"] and ns["TRACKNET_SCALE_X"] == 1.0,
      (ns["TRACKNET_VIDEO_PATH"], ns["TRACKNET_SCALE_X"]))

print("\nspeed thresholds follow the frame rate that was actually settled on:")
_, ns60 = run(60.0, 85.0, 0, 0)
_, ns30 = run(60.0, 85.0, 30, 5.0)
check("60fps -> 4.0 px/frame still", abs(ns60["STILL_SPEED_THRESH_PX_PER_FRAME"] - 4.0) < 1e-6,
      ns60["STILL_SPEED_THRESH_PX_PER_FRAME"])
check("30fps -> 8.0 px/frame still (same real speed, half the frames)",
      abs(ns30["STILL_SPEED_THRESH_PX_PER_FRAME"] - 8.0) < 1e-6, ns30["STILL_SPEED_THRESH_PX_PER_FRAME"])
check("in-play bar scales too (12 -> 24 px/frame)",
      abs(ns30["PLAY_RESUMED_SPEED_PX_PER_FRAME"] - 24.0) < 1e-6, ns30["PLAY_RESUMED_SPEED_PX_PER_FRAME"])
check("contact bar scales too (6 -> 12 px/frame)",
      abs(ns30["MIN_CONTACT_SPEED_PX_PER_FRAME"] - 12.0) < 1e-6, ns30["MIN_CONTACT_SPEED_PX_PER_FRAME"])
check("both describe the same real-world speed",
      abs(ns60["STILL_SPEED_THRESH_PX_PER_FRAME"] * 60 - ns30["STILL_SPEED_THRESH_PX_PER_FRAME"] * 30) < 1e-6)

print("\n" + ("ALL CHECKS PASSED" if not failures else f"{len(failures)} FAILURE(S): {failures}"))
sys.exit(1 if failures else 0)
