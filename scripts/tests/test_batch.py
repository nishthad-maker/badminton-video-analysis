"""The batch size doubles as the DataLoader worker count in predict.py, so picking it wrong is
what kills workers on a small runtime. Checked against the notebook's real cell source."""
import json, sys, types
NL = chr(10)
failures = []
NB = r"c:\Users\HP\OneDrive\Documents\badminton-video-analysis\notebooks\pipeline.ipynb"
CELLS = [c for c in json.load(open(NB, encoding="utf-8"))["cells"] if c["cell_type"] == "code"]

def cell_src(sig):
    m = ["".join(c["source"]) for c in CELLS if sig in "".join(c["source"])]
    assert len(m) == 1, f"{sig!r} matched {len(m)}"
    return m[0]

def check(label, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {label}{'' if cond else '  -> ' + str(detail)}")
    if not cond: failures.append(label)

SRC = cell_src("def _available_ram_gb")
start = SRC.index("def _available_ram_gb")
end = SRC.index("import torch", start)
BLOCK = SRC[start:end]

def choose(ram_gb, configured):
    ns = {"TRACKNET_BATCH_SIZE": configured, "open": open, "print": lambda *a, **k: None}
    exec(BLOCK.replace("_ram_gb = _available_ram_gb()", f"_ram_gb = {ram_gb}"), ns)
    return ns["tracknet_batch"]

print("batch size chosen from available RAM (0 = pick automatically):")
for ram, expect_workers in [(80, 16), (24, 16), (12.7, 8), (8, 8), (4, 4)]:
    b = choose(ram, 0)
    print(f"  {ram:>5}GB -> batch {b:>2}, {min(b, 16):>2} workers")
    check(f"{ram}GB gives at most {expect_workers} workers", min(b, 16) <= expect_workers, b)

check("a big runtime is not throttled unnecessarily", choose(80, 0) == 32, choose(80, 0))
check("a stock T4 (12.7GB) drops to 8 workers, not 16", choose(12.7, 0) == 8, choose(12.7, 0))
check("a tiny runtime drops further still", choose(4, 0) == 4, choose(4, 0))
check("an explicit setting always wins", choose(4, 32) == 32, choose(4, 32))
check("choice is monotonic in RAM",
      choose(4, 0) <= choose(12.7, 0) <= choose(24, 0) <= choose(80, 0))

# The retry ladder must genuinely get leaner, and must not lose InpaintNet on the way.
S = cell_src("lean_cmd = [")
check("there are three tiers: fast, lean, then streaming",
      "fast_cmd = [" in S and "lean_cmd = [" in S and "safe_cmd = [" in S)
# Comments discuss --large_video at length, so count only actual code lines.
code = NL.join(l for l in S.splitlines() if not l.strip().startswith("#"))
check("only the streaming tier passes --large_video",
      code.count('"--large_video"') == 1 and '"--large_video"' in code.split("safe_cmd = [")[1],
      code.count('"--large_video"'))
check("the lean tier is derived from the fast one, so it keeps InpaintNet",
      "lean_cmd = [a if a != str(tracknet_batch) else \"2\" for a in fast_cmd]" in S)
fast = ["python", "predict.py", "--batch_size", "8", "--inpaintnet_file", "w.pt"]
lean = [a if a != "8" else "2" for a in fast]
check("...and it really does lower the batch", lean[3] == "2" and "--inpaintnet_file" in lean, lean)

print("\n" + ("ALL CHECKS PASSED" if not failures else f"{len(failures)} FAILURE(S): {failures}"))
sys.exit(1 if failures else 0)
