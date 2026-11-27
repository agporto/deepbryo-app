"""Developer tool: reference values from OpenCV / pycocotools for the Rust tests.

Run with the library versions of the original DeepBryo environment
(opencv-python 4.6, pycocotools):

    python tools/dev/make_cv_fixtures.py crates/core/tests/fixtures
"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pycocotools.mask as mask_util

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
rng = np.random.RandomState(7)


# ---- morphometrics (app.py: mask_stats / autocondition) ---------------------
def mask_stats(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(contours, key=cv2.contourArea)
    M = cv2.moments(cnt)
    cX = int(M["m10"] / M["m00"])
    cY = int(M["m01"] / M["m00"])
    area = cv2.contourArea(cnt)
    perimeter = cv2.arcLength(cnt, True)
    hull = cv2.convexHull(cnt)
    solidity = float(area) / cv2.contourArea(hull)
    (xc, yc), (d1, d2), angle = cv2.minAreaRect(cnt)
    circularity = 4 * math.pi * area / (perimeter * perimeter)
    hu = cv2.HuMoments(cv2.moments(cnt))
    return dict(
        area=area, perimeter=perimeter, solidity=solidity, circularity=circularity,
        cx=cX, cy=cY, d1=d1, d2=d2, angle=angle, rect_cx=xc, rect_cy=yc,
        hu=[float(h[0]) for h in hu],
    )


def random_mask(i):
    h, w = rng.randint(40, 220), rng.randint(40, 220)
    m = np.zeros((h, w), np.uint8)
    kind = i % 6
    cx, cy = rng.randint(w // 4, 3 * w // 4), rng.randint(h // 4, 3 * h // 4)
    if kind == 0:
        cv2.ellipse(m, (cx, cy), (rng.randint(5, w // 3), rng.randint(5, h // 3)), rng.uniform(0, 180), 0, 360, 1, -1)
    elif kind == 1:
        pts = np.stack([rng.randint(2, w - 2, 7), rng.randint(2, h - 2, 7)], 1).astype(np.int32)
        cv2.fillPoly(m, [pts], 1)
    elif kind == 2:  # union of blobs, possibly disconnected
        for _ in range(rng.randint(2, 5)):
            cv2.circle(m, (rng.randint(5, w - 5), rng.randint(5, h - 5)), rng.randint(3, 25), 1, -1)
    elif kind == 3:  # blob with holes
        cv2.ellipse(m, (cx, cy), (w // 3, h // 3), rng.uniform(0, 180), 0, 360, 1, -1)
        for _ in range(3):
            cv2.circle(m, (cx + rng.randint(-w // 6, w // 6), cy + rng.randint(-h // 6, h // 6)), rng.randint(2, 8), 0, -1)
    elif kind == 4:  # rotated rectangle + thin spur
        box = cv2.boxPoints(((cx, cy), (rng.randint(8, w // 2), rng.randint(8, h // 2)), rng.uniform(0, 180)))
        cv2.fillPoly(m, [box.astype(np.int32)], 1)
        cv2.line(m, (cx, cy), (rng.randint(2, w - 2), rng.randint(2, h - 2)), 1, 1)
    else:  # noisy thresholded blob touching the border sometimes
        g = cv2.GaussianBlur(rng.rand(h, w).astype(np.float32), (0, 0), 6)
        m = (g > np.percentile(g, 70)).astype(np.uint8)
    return m


def pack(m):
    return dict(w=int(m.shape[1]), h=int(m.shape[0]), bits=np.packbits(m, axis=None).tobytes().hex())


cases = []
i = 0
while len(cases) < 90:
    m = random_mask(i)
    i += 1
    try:
        st = mask_stats(m)
    except (ZeroDivisionError, ValueError):
        continue
    if not all(np.isfinite(v) for v in [st["solidity"], st["circularity"]]):
        continue
    rle = mask_util.encode(np.asfortranarray(m))
    st["bbox"] = [int(v) for v in mask_util.toBbox(rle)]
    # a second evaluation of the same shape shifted to large coordinates checks
    # that absolute positions are handled like OpenCV does
    off = (int(rng.randint(0, 3000)), int(rng.randint(0, 3000)))
    big = np.zeros((m.shape[0] + off[1], m.shape[1] + off[0]), np.uint8)
    big[off[1]:, off[0]:] = m
    st_off = mask_stats(big)
    cases.append(dict(mask=pack(m), stats=st, offset=off, stats_offset=st_off))
(out / "mask_stats.json").write_text(json.dumps(dict(opencv=cv2.__version__, cases=cases)))

# ---- pre-processing ---------------------------------------------------------
def natural(h, w):
    base = cv2.GaussianBlur(rng.rand(h, w, 3).astype(np.float32), (0, 0), 9)
    base = (base - base.min()) / (base.max() - base.min())
    img = (base * rng.uniform(120, 255)).clip(0, 255).astype(np.uint8) // 3 * 3
    img[: h // 10, : w // 10] = rng.randint(0, 256, (h // 10, w // 10, 3))  # full-range noise patch
    return img


def equalize(img_bgr):  # app.py, verbatim
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_RGB2HSV)
    img_hsv[:, :, 2] = cv2.equalizeHist(img_hsv[:, :, 2])
    return cv2.cvtColor(img_hsv, cv2.COLOR_HSV2RGB)


def rescale(img, scale=(1333, 800)):  # mmcv.imrescale
    h, w = img.shape[:2]
    f = min(max(scale) / max(h, w), min(scale) / min(h, w))
    new = (int(w * float(f) + 0.5), int(h * float(f) + 0.5))
    return cv2.resize(img, new, interpolation=cv2.INTER_LINEAR)


pre = []
for idx, (h, w) in enumerate([(97, 131), (240, 180), (640, 1400), (1000, 1250), (301, 900), (64, 64), (55, 80)]):
    img = natural(h, w)
    if idx == 5:
        img[:] = 77  # constant image: equalizeHist special case
    if idx == 6:
        img = np.repeat(img[:, :, :1], 3, 2)  # grey
    eq = equalize(img)
    rs = rescale(eq)
    cv2.imwrite(str(out / f"pre_{idx}_src.png"), img)
    if h * w < 400_000:  # keep the repository small: big cases only check the final result
        cv2.imwrite(str(out / f"pre_{idx}_eq.png"), eq)
    if idx in (0, 2, 3, 4):
        cv2.imwrite(str(out / f"pre_{idx}_resized.png"), rs)
    pre.append(dict(index=idx, w=w, h=h, resized_w=rs.shape[1], resized_h=rs.shape[0], has_eq=h * w < 400_000, has_resized=idx in (0, 2, 3, 4)))
(out / "preprocess.json").write_text(json.dumps(dict(opencv=cv2.__version__, cases=pre)))
print("ok", len(cases), "mask cases;", len(pre), "preprocess cases; OpenCV", cv2.__version__)
