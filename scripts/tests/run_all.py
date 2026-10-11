"""Runs every check against notebooks/pipeline.ipynb.

These exist because the failures that have actually cost time here are not exceptions -- they are
silent wrong ANSWERS: a rally disappearing, dead time being counted, a threshold quietly meaning
something different at a new frame rate. Each suite executes the notebook's real cell source
against synthetic footage with a known answer, so those show up as a failing count rather than as
a puzzling number three stages later.

    python scripts/tests/run_all.py
"""
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).parent
SUITES = [
    ("check_nb.py", "every cell parses and every name resolves"),
    ("test_segmentation.py", "end-to-end: 6 synthetic points in, 6 rallies out"),
    ("test_crossings.py", "a shuttle that never crosses the net is not play"),
    ("test_prepare.py", "length cap, frame-rate cap, TrackNet copy, threshold scaling"),
    ("test_corners.py", "serve corner not counted; batched frame reader"),
    ("test_batch.py", "TrackNet batch/worker count adapts to the runtime"),
]

failed = []
for name, what in SUITES:
    result = subprocess.run([sys.executable, str(HERE / name)], capture_output=True, text=True)
    passes = result.stdout.count("PASS")
    status = "ok" if result.returncode == 0 else "FAILED"
    print(f"{status:>6}  {name:<22} {passes:>3} checks  {what}")
    if result.returncode != 0:
        failed.append(name)
        print(result.stdout[-1500:] or result.stderr[-1500:])

print()
print("all suites passed" if not failed else f"FAILED: {failed}")
sys.exit(1 if failed else 0)
