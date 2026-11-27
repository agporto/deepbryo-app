"""Developer tool: run the ORIGINAL `summarize()` from DeepBryo's app.py on
synthetic predictions and store its CSV output, to test the Rust table/CSV
code (crates/core/tests/table.rs).

    python tools/dev/make_table_fixture.py /path/to/DeepBryo crates/core/tests/fixtures
"""
import ast
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pycocotools.mask as mask_util

repo, out = Path(sys.argv[1]), Path(sys.argv[2])
# take mask_stats() and summarize() verbatim from the app's source
src = (repo / "app" / "app.py").read_text()
ns = dict(cv2=cv2, np=np, pd=pd, math=math, mask_util=mask_util)
for node in ast.parse(src).body:
    if isinstance(node, ast.FunctionDef) and node.name in ("mask_stats", "summarize"):
        exec(compile(ast.Module([node], []), "app.py", "exec"), ns)

fx = json.loads((out / "mask_stats.json").read_text())
rng = np.random.RandomState(3)
classes = ("autozooid", "orifice", "avicularium", "spiramen", "ovicell", "ascopore", "opesia")
H, W = 900, 1200
objs = []
bboxes = [[] for _ in classes]
masks = [[] for _ in classes]
for k, case in enumerate(fx["cases"][:24]):
    m = case["mask"]
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(m["bits"]), np.uint8))[: m["w"] * m["h"]].reshape(m["h"], m["w"])
    x0, y0 = int(rng.randint(0, W - m["w"])), int(rng.randint(0, H - m["h"]))
    full = np.zeros((H, W), np.uint8)
    full[y0:y0 + m["h"], x0:x0 + m["w"]] = bits
    cls = int(rng.randint(0, len(classes)))
    box = np.array([x0 + rng.rand() * 3, y0 + rng.rand() * 3, x0 + m["w"] - rng.rand() * 3, y0 + m["h"] - rng.rand() * 3, rng.uniform(0.3, 1.0)], np.float32)
    bboxes[cls].append(box)
    masks[cls].append(mask_util.encode(np.asfortranarray(full)))
    objs.append(dict(case=k, x0=x0, y0=y0, class_id=cls, bbox=[float(v) for v in box[:4]], score=float(box[4])))
bboxes = [np.stack(b) if b else np.zeros((0, 5), np.float32) for b in bboxes]
# objects in the order summarize() visits them: by class, then insertion order
order = sorted(range(len(objs)), key=lambda i: objs[i]["class_id"])
objs = [objs[i] for i in order]

name = "colony, 01.tif"
result = dict(image=name, width=W, height=H, classes=list(classes), objects=objs, numpy=np.__version__, pandas=pd.__version__)
result["csv_pixels"] = ns["summarize"]((bboxes, masks), 0, classes, name).to_csv()
result["csv_mm"] = ns["summarize"]((bboxes, masks), 0, classes, name, scale=2.5).to_csv()
df = ns["summarize"]((bboxes, masks), 0, classes, name, scale=0.731)
result["csv_mm_dropped"] = df.drop(index=[0, 3, 7]).to_csv()
result["csv_class3"] = ns["summarize"]((bboxes, masks), 3, classes, name).to_csv()
(out / "table.json").write_text(json.dumps(result))
print(result["csv_pixels"][:700])
print(result["csv_mm"].splitlines()[1])
