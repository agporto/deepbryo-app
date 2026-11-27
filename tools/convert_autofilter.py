"""Convert DeepBryo's pickled XGBoost auto-filter into the compact JSON that
`deepbryo-core` embeds (crates/core/assets/autofilter.json.gz).

The pickle (app/automated_filtering.dat in the original repository) was written
with xgboost 1.5.2, so run this with that version:

    uv run --python 3.8 --with "xgboost==1.5.2" --with "scikit-learn<1.2" --with "numpy<1.24" \
        tools/convert_autofilter.py path/to/automated_filtering.dat

Optionally writes test vectors for the Rust evaluator with --fixtures.
"""
import argparse
import gzip
import json
import pickle
import tempfile
from pathlib import Path

import numpy as np

FEATURES = [
    "class_id", "area", "perimeter", "solidity", "circularity", "eccentricity",
    "image_height", "image_width", "angle", "center_x", "center_y",
    "bbox_x", "bbox_y", "bbox_w", "bbox_h",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pickle", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=Path("crates/core/assets/autofilter.json.gz"))
    ap.add_argument("--fixtures", type=Path, default=None)
    args = ap.parse_args()

    clf = pickle.load(open(args.pickle, "rb"))
    booster = clf.get_booster()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.json"
        booster.save_model(str(path))
        full = json.loads(path.read_text())

    learner = full["learner"]
    assert learner["objective"]["name"] == "binary:logistic"
    assert learner["gradient_booster"]["name"] == "gbtree"
    assert int(learner["learner_model_param"]["num_feature"]) == len(FEATURES)
    trees = []
    for t in learner["gradient_booster"]["model"]["trees"]:
        assert not t.get("categories"), "categorical splits are not supported"
        trees.append(
            {
                "left": t["left_children"],
                "right": t["right_children"],
                "feature": t["split_indices"],
                # for leaves this is the leaf value
                "value": t["split_conditions"],
                "default_left": [int(bool(d)) for d in t["default_left"]],
            }
        )
    compact = {
        "format": 1,
        "objective": "binary:logistic",
        "base_score": float(learner["learner_model_param"]["base_score"]),
        "features": FEATURES,
        "trees": trees,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(args.out, "wb", mtime=0) as f:
        f.write(json.dumps(compact, separators=(",", ":")).encode())
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e3:.0f} kB, {len(trees)} trees)")

    if args.fixtures:
        rng = np.random.RandomState(0)
        n = 400
        h = rng.choice([768, 960, 1024, 2048], n)
        w = rng.choice([1024, 1280, 2048, 2560], n)
        bw = rng.uniform(5, 600, n)
        bh = rng.uniform(5, 600, n)
        x = np.stack(
            [
                rng.randint(0, 7, n),
                bw * bh * rng.uniform(0.3, 0.9, n),
                (bw + bh) * rng.uniform(1.5, 3.5, n),
                rng.uniform(0.3, 1.0, n),
                rng.uniform(0.05, 1.0, n),
                rng.uniform(0.1, 1.0, n),
                h,
                w,
                rng.uniform(0, 90, n),
                rng.uniform(0, 1, n) * w,
                rng.uniform(0, 1, n) * h,
                np.floor(rng.uniform(0, 1, n) * w),
                np.floor(rng.uniform(0, 1, n) * h),
                np.floor(bw),
                np.floor(bh),
            ],
            axis=1,
        ).astype(float)
        proba = clf.predict_proba(x)
        args.fixtures.write_text(
            json.dumps({"x": x.tolist(), "p0": proba[:, 0].astype(float).tolist()})
        )
        print(f"wrote {args.fixtures}")


if __name__ == "__main__":
    main()
