"""Static check of every code cell: it must parse, and every name it reads must be bound by an
earlier cell (or be a builtin / IPython runtime name)."""
import ast, builtins, json, sys
NB = r"c:\Users\HP\OneDrive\Documents\badminton-video-analysis\notebooks\pipeline.ipynb"
nb = json.load(open(NB, encoding="utf-8"))
defined = set(dir(builtins)) | {"get_ipython", "_", "__", "exit", "quit", "display"}
problems = []

def strip_magics(s):
    out = []
    for line in s.split("\n"):
        t = line.lstrip()
        out.append(" " * (len(line) - len(t)) + "pass" if t.startswith(("!", "%")) else line)
    return "\n".join(out)

class Scope(ast.NodeVisitor):
    def __init__(self): self.binds, self.loads, self.stack = set(), set(), []
    def visit_Name(self, n):
        if isinstance(n.ctx, ast.Store):
            (self.stack[-1] if self.stack else self.binds).add(n.id)
        elif isinstance(n.ctx, ast.Load) and not any(n.id in s for s in self.stack):
            self.loads.add(n.id)
        self.generic_visit(n)
    def visit_FunctionDef(self, n):
        (self.stack[-1] if self.stack else self.binds).add(n.name)
        for d in n.decorator_list: self.visit(d)
        a = n.args
        params = [x.arg for x in a.posonlyargs + a.args + a.kwonlyargs]
        if a.vararg: params.append(a.vararg.arg)
        if a.kwarg: params.append(a.kwarg.arg)
        for d in a.defaults + [d for d in a.kw_defaults if d]: self.visit(d)
        self.stack.append(set(params))
        for st in n.body: self.visit(st)
        self.stack.pop()
    visit_AsyncFunctionDef = visit_FunctionDef
    def visit_Lambda(self, n):
        a = n.args
        self.stack.append({x.arg for x in a.posonlyargs + a.args + a.kwonlyargs})
        self.visit(n.body); self.stack.pop()
    def visit_ClassDef(self, n): self.binds.add(n.name); self.generic_visit(n)
    def _comp(self, n):
        for g in n.generators: self.visit(g)
        for part in ([n.key, n.value] if isinstance(n, ast.DictComp) else [n.elt]): self.visit(part)
    visit_ListComp = visit_SetComp = visit_GeneratorExp = visit_DictComp = _comp
    def visit_Import(self, n):
        for al in n.names: self.binds.add((al.asname or al.name).split(".")[0])
    def visit_ImportFrom(self, n):
        for al in n.names: self.binds.add(al.asname or al.name)
    def visit_ExceptHandler(self, n):
        if n.name: self.binds.add(n.name)
        self.generic_visit(n)
    def visit_Global(self, n): self.binds.update(n.names)

for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code": continue
    try:
        tree = ast.parse(strip_magics("".join(c["source"])))
    except SyntaxError as e:
        problems.append(f"cell {i}: SYNTAX ERROR line {e.lineno}: {e.msg}"); continue
    sc = Scope(); sc.visit(tree)
    unknown = sorted(sc.loads - defined - sc.binds)
    if unknown: problems.append(f"cell {i}: undefined name(s): {unknown}")
    defined |= sc.binds

n = sum(1 for c in nb["cells"] if c["cell_type"] == "code")
print("\n".join(problems) if problems else f"OK -- all {n} code cells parse and every name resolves.")
sys.exit(1 if problems else 0)
