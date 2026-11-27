"""Developer tool: run the ORIGINAL app/app-cli.py on the CPU.

app-cli.py hard-codes `device="cuda:0"` and the checkpoint path; this wrapper
executes its source with those two strings replaced, so that its CSV output
can be compared with deepbryo-cli on a machine without a GPU.

With --tolerate-degenerate two more changes are made, needed when testing
with random weights (many empty masks): the original raises ZeroDivisionError
or ValueError for a mask without a measurable outline and stops.  With the
flag such an object is skipped in the table and removed by the auto-filter,
which is what the Rust port does.

    cd /path/to/DeepBryo && PYTHONPATH=. python .../run_original_cli.py \
        [--tolerate-degenerate] CHECKPOINT -i IN -o OUT [...]
"""
import ast
import sys
from pathlib import Path

argv = sys.argv[1:]
tolerate = "--tolerate-degenerate" in argv
if tolerate:
    argv.remove("--tolerate-degenerate")
ckpt = argv[0]
src = Path("app/app-cli.py").read_text()
assert 'device="cuda:0"' in src and '"./inference/deepbryo_tiny.pth"' in src
src = src.replace('device="cuda:0"', 'device="cpu"').replace('"./inference/deepbryo_tiny.pth"', repr(ckpt))
tree = ast.parse(src)

if tolerate:
    errors = ast.Tuple([ast.Name("ZeroDivisionError", ast.Load()), ast.Name("ValueError", ast.Load())], ast.Load())

    def guard(body, on_error):
        return [ast.Try(body=body, handlers=[ast.ExceptHandler(type=errors, name=None, body=[on_error])], orelse=[], finalbody=[])]

    for fn in tree.body:
        if isinstance(fn, ast.FunctionDef) and fn.name == "autocondition":
            fn.body = guard(fn.body, ast.Return(ast.Constant(True)))
        if isinstance(fn, ast.FunctionDef) and fn.name == "summarize":
            loops = [n for n in ast.walk(fn) if isinstance(n, ast.For) and getattr(n.iter, "func", None) is not None
                     and isinstance(n.iter.args[0], ast.Name) and n.iter.args[0].id == "structure"]
            assert len(loops) == 1
            loops[0].body = guard(loops[0].body, ast.Continue())
    ast.fix_missing_locations(tree)

sys.argv = ["app-cli.py"] + argv[1:]
exec(compile(tree, "app/app-cli.py", "exec"), {"__name__": "__main__"})
