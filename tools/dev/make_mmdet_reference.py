"""Developer tool: run the ORIGINAL DeepBryo code path (vendored mmdetection)
and dump its detections so the Rust pipeline can be compared against it.

Needs the original environment (torch 1.10, mmcv-full 1.4.0) and the DeepBryo
repository on PYTHONPATH:

    PYTHONPATH=/path/to/DeepBryo python tools/dev/make_mmdet_reference.py \
        /path/to/DeepBryo checkpoint.pth out.json image1.png image2.png ...
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from mmdet.apis import inference_detector, init_detector

repo, ckpt, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
images = sys.argv[4:]
device = "cuda:0" if torch.cuda.is_available() else "cpu"
model = init_detector(str(repo / "configs/swin/mask_config_serve_tiny.py"), ckpt, device=device)

results = []
for path in images:
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), 1)
    img_hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)  # app.py, verbatim
    img_hsv[:, :, 2] = cv2.equalizeHist(img_hsv[:, :, 2])
    img = cv2.cvtColor(img_hsv, cv2.COLOR_HSV2RGB)
    # the equalised image, so the Rust test can start from identical pixels
    eq_name = Path(path).stem + "_eq.png"
    cv2.imwrite(str(out.parent / eq_name), img)
    boxes, masks = inference_detector(model, img)
    per_class = []
    for b, ms in zip(boxes, masks):
        items = []
        for row, m in zip(b, ms):
            ys, xs = np.nonzero(m)
            if len(xs) == 0:
                crop = dict(x=0, y=0, w=0, h=0, bits="")
            else:
                x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
                sub = m[y0:y1, x0:x1].astype(np.uint8)
                crop = dict(x=int(x0), y=int(y0), w=int(x1 - x0), h=int(y1 - y0),
                            bits=np.packbits(sub, axis=None).tobytes().hex())
            items.append(dict(bbox=[float(v) for v in row[:4]], score=float(row[4]),
                              area=int(m.sum()), mask=crop))
        per_class.append(items)
    n = sum(len(c) for c in per_class)
    print(f"{path}: {img.shape[1]}x{img.shape[0]}  {n} detections")
    results.append(dict(image=Path(path).name, equalized=eq_name, width=img.shape[1], height=img.shape[0], classes=per_class))
out.write_text(json.dumps(dict(device=device, torch=torch.__version__, images=results)))
print("wrote", out)
