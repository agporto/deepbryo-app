# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch>=2.4,<2.16",
#   "onnx>=1.16",
#   "onnxruntime>=1.20",
#   "numpy",
# ]
# [tool.uv.sources]
# torch = { index = "pytorch-cpu", marker = "sys_platform == 'linux'" }
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Convert a DeepBryo checkpoint (mmdetection Swin-T Mask R-CNN) to ONNX.

Usage (one command, https://docs.astral.sh/uv/ installs the dependencies):

    uv run tools/export_onnx.py path/to/deepbryo-tiny.pth

or, in any Python >= 3.10 environment with torch, onnx and onnxruntime:

    python tools/export_onnx.py path/to/deepbryo-tiny.pth

Add --zip to also get models/deepbryo-tiny-onnx.zip, the file the release
workflow bundles into the installers.

The script does not need mmdetection, mmcv or a GPU.  It rebuilds the neural
network layers of the model in plain PyTorch using the same parameter names as
the mmdetection checkpoint, loads the weights strictly (every tensor must
match), and writes three ONNX graphs plus a metadata file:

    models/deepbryo-tiny/backbone.onnx    image -> FPN features + RPN outputs
    models/deepbryo-tiny/bbox_head.onnx   RoI features (7x7)   -> class scores, box deltas
    models/deepbryo-tiny/mask_head.onnx   RoI features (14x14) -> mask logits
    models/deepbryo-tiny/model.json       classes, pre/post-processing settings

Everything between those graphs (anchors, box decoding, NMS, RoIAlign, mask
pasting) is implemented in Rust in `crates/core`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Order used by app/app.py and app/app-cli.py of the original DeepBryo
# (`model.CLASSES = tuple(classes[1:])`).
DEFAULT_CLASSES = [
    "autozooid",
    "orifice",
    "avicularium",
    "spiramen",
    "ovicell",
    "ascopore",
    "opesia",
]

VARIANTS = {
    # configs/swin/mask_config_serve_tiny.py
    "tiny": dict(embed_dim=96, depths=(2, 2, 6, 2), num_heads=(3, 6, 12, 24)),
    # configs/swin/mask_config_serve.py
    "small": dict(embed_dim=96, depths=(2, 2, 18, 2), num_heads=(3, 6, 12, 24)),
    "base": dict(embed_dim=128, depths=(2, 2, 18, 2), num_heads=(4, 8, 16, 32)),
}

WINDOW = 7


# --------------------------------------------------------------------------
# Swin Transformer backbone (same maths as mmdet/models/backbones/
# swin_transformer.py, written so that the spatial size stays dynamic when
# traced: no Python branching on tensor shapes).
# --------------------------------------------------------------------------
class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class WindowAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, ws: int = WINDOW):
        super().__init__()
        self.dim = dim
        self.ws = ws
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * ws - 1) * (2 * ws - 1), num_heads)
        )
        coords = torch.stack(
            torch.meshgrid(torch.arange(ws), torch.arange(ws), indexing="ij")
        )
        flat = torch.flatten(coords, 1)
        rel = (flat[:, :, None] - flat[:, None, :]).permute(1, 2, 0).contiguous()
        rel[:, :, 0] += ws - 1
        rel[:, :, 1] += ws - 1
        rel[:, :, 0] *= 2 * ws - 1
        self.register_buffer("relative_position_index", rel.sum(-1))
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, mask=None):
        # x: (nW, N, C)
        n = self.ws * self.ws
        qkv = self.qkv(x).reshape(-1, n, 3, self.num_heads, self.dim // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q * self.scale) @ k.transpose(-2, -1)
        bias = self.relative_position_bias_table[self.relative_position_index.view(-1)]
        bias = bias.view(n, n, -1).permute(2, 0, 1).contiguous()
        attn = attn + bias.unsqueeze(0)
        if mask is not None:
            attn = attn + mask.unsqueeze(1)
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(-1, n, self.dim)
        return self.proj(x)


class SwinBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, shift: int, ws: int = WINDOW):
        super().__init__()
        self.dim = dim
        self.ws = ws
        self.shift = shift
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, num_heads, ws)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, dim * 4)

    def forward(self, x, h, w, pad_b, pad_r, mask):
        # x: (1, h*w, C)
        ws, c = self.ws, self.dim
        shortcut = x
        x = self.norm1(x).view(1, h, w, c)
        x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))
        hp, wp = h + pad_b, w + pad_r
        if self.shift > 0:
            x = torch.roll(x, shifts=(-self.shift, -self.shift), dims=(1, 2))
        x = x.view(1, hp // ws, ws, wp // ws, ws, c).permute(0, 1, 3, 2, 4, 5)
        x = x.reshape(-1, ws * ws, c)
        x = self.attn(x, mask if self.shift > 0 else None)
        x = x.view(1, hp // ws, wp // ws, ws, ws, c).permute(0, 1, 3, 2, 4, 5)
        x = x.reshape(1, hp, wp, c)
        if self.shift > 0:
            x = torch.roll(x, shifts=(self.shift, self.shift), dims=(1, 2))
        x = x[:, :h, :w, :].reshape(1, h * w, c)
        x = shortcut + x
        return x + self.mlp(self.norm2(x))


class PatchMerging(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(4 * dim)

    def forward(self, x, h, w):
        # h and w are even here: the input image is padded to a multiple of 32
        c = x.shape[-1]
        x = x.view(1, h, w, c)
        x = torch.cat(
            [x[:, 0::2, 0::2, :], x[:, 1::2, 0::2, :], x[:, 0::2, 1::2, :], x[:, 1::2, 1::2, :]],
            -1,
        )
        x = x.view(1, (h // 2) * (w // 2), 4 * c)
        return self.reduction(self.norm(x))


def _region_ids(n, ws: int, shift: int):
    """0 for [0, n-ws), 1 for [n-ws, n-shift), 2 for [n-shift, n)."""
    idx = torch.arange(n)
    return (idx >= n - ws).to(torch.float32) + (idx >= n - shift).to(torch.float32)


class BasicLayer(nn.Module):
    def __init__(self, dim: int, depth: int, num_heads: int, downsample: bool, ws: int = WINDOW):
        super().__init__()
        self.ws = ws
        self.shift = ws // 2
        self.blocks = nn.ModuleList(
            [SwinBlock(dim, num_heads, 0 if i % 2 == 0 else ws // 2, ws) for i in range(depth)]
        )
        self.downsample = PatchMerging(dim) if downsample else None

    def forward(self, x, h, w):
        ws = self.ws
        pad_b = (ws - h % ws) % ws
        pad_r = (ws - w % ws) % ws
        hp, wp = h + pad_b, w + pad_r
        ids = _region_ids(hp, ws, self.shift)[:, None] * 3 + _region_ids(wp, ws, self.shift)[None, :]
        mw = ids.view(hp // ws, ws, wp // ws, ws).permute(0, 2, 1, 3).reshape(-1, ws * ws)
        diff = mw.unsqueeze(1) - mw.unsqueeze(2)
        mask = (diff != 0).to(torch.float32) * -100.0
        for blk in self.blocks:
            x = blk(x, h, w, pad_b, pad_r, mask)
        if self.downsample is not None:
            return x, self.downsample(x, h, w)
        return x, x


class PatchEmbed(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=4, stride=4)
        self.norm = nn.LayerNorm(embed_dim)


class SwinTransformer(nn.Module):
    def __init__(self, embed_dim, depths, num_heads):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_embed = PatchEmbed(embed_dim)
        self.layers = nn.ModuleList(
            [
                BasicLayer(embed_dim * 2**i, depths[i], num_heads[i], i < len(depths) - 1)
                for i in range(len(depths))
            ]
        )
        self.num_features = [embed_dim * 2**i for i in range(len(depths))]
        for i, nf in enumerate(self.num_features):
            self.add_module(f"norm{i}", nn.LayerNorm(nf))

    def forward(self, x):
        x = self.patch_embed.proj(x)
        h, w = x.shape[2], x.shape[3]
        x = self.patch_embed.norm(x.flatten(2).transpose(1, 2))
        outs = []
        for i, layer in enumerate(self.layers):
            x_out, x = layer(x, h, w)
            x_out = getattr(self, f"norm{i}")(x_out)
            outs.append(x_out.view(1, h, w, self.num_features[i]).permute(0, 3, 1, 2).contiguous())
            h, w = h // 2, w // 2
        return outs


# --------------------------------------------------------------------------
# FPN neck, RPN head, RoI heads (parameter names follow mmdet's ConvModule)
# --------------------------------------------------------------------------
class ConvModule(nn.Module):
    def __init__(self, cin, cout, k, padding=0):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, padding=padding)

    def forward(self, x):
        return self.conv(x)


class FPN(nn.Module):
    def __init__(self, in_channels, out_channels=256):
        super().__init__()
        self.lateral_convs = nn.ModuleList([ConvModule(c, out_channels, 1) for c in in_channels])
        self.fpn_convs = nn.ModuleList(
            [ConvModule(out_channels, out_channels, 3, padding=1) for _ in in_channels]
        )

    def forward(self, inputs):
        lat = [conv(x) for conv, x in zip(self.lateral_convs, inputs)]
        for i in range(len(lat) - 1, 0, -1):
            # Every level is exactly twice the size of the next one because the
            # input is padded to a multiple of 32, so nearest "size=" upsampling
            # in mmdet equals a x2 nearest upsample.
            lat[i - 1] = lat[i - 1] + F.interpolate(lat[i], scale_factor=2.0, mode="nearest")
        outs = [conv(x) for conv, x in zip(self.fpn_convs, lat)]
        outs.append(F.max_pool2d(outs[-1], 1, stride=2))
        return outs


class RPNHead(nn.Module):
    def __init__(self, channels=256, num_anchors=3):
        super().__init__()
        self.rpn_conv = nn.Conv2d(channels, channels, 3, padding=1)
        self.rpn_cls = nn.Conv2d(channels, num_anchors, 1)
        self.rpn_reg = nn.Conv2d(channels, num_anchors * 4, 1)

    def forward(self, x):
        x = F.relu(self.rpn_conv(x))
        return self.rpn_cls(x), self.rpn_reg(x)


class Shared2FCBBoxHead(nn.Module):
    def __init__(self, num_classes, in_channels=256, roi=7, fc=1024):
        super().__init__()
        self.shared_fcs = nn.ModuleList([nn.Linear(in_channels * roi * roi, fc), nn.Linear(fc, fc)])
        self.fc_cls = nn.Linear(fc, num_classes + 1)
        self.fc_reg = nn.Linear(fc, 4 * num_classes)

    def forward(self, x):
        x = x.flatten(1)
        for fc in self.shared_fcs:
            x = F.relu(fc(x))
        return self.fc_cls(x), self.fc_reg(x)


class FCNMaskHead(nn.Module):
    def __init__(self, num_classes, channels=256):
        super().__init__()
        self.convs = nn.ModuleList([ConvModule(channels, channels, 3, padding=1) for _ in range(4)])
        self.upsample = nn.ConvTranspose2d(channels, channels, 2, stride=2)
        self.conv_logits = nn.Conv2d(channels, num_classes, 1)

    def forward(self, x):
        for conv in self.convs:
            x = F.relu(conv(x))
        x = F.relu(self.upsample(x))
        return self.conv_logits(x)


class RoIHead(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.bbox_head = Shared2FCBBoxHead(num_classes)
        self.mask_head = FCNMaskHead(num_classes)


class MaskRCNN(nn.Module):
    """Container whose state_dict keys equal the mmdet checkpoint's."""

    def __init__(self, variant: str, num_classes: int):
        super().__init__()
        cfg = VARIANTS[variant]
        self.backbone = SwinTransformer(**cfg)
        self.neck = FPN(self.backbone.num_features)
        self.rpn_head = RPNHead()
        self.roi_head = RoIHead(num_classes)


class BackboneGraph(nn.Module):
    """image (1,3,H,W), H and W multiples of 32  ->
    feat0..feat3 (FPN P2..P5), rpn_scores (A,), rpn_deltas (A,4), where the
    anchors of all five levels are concatenated in level order and, inside a
    level, ordered as (row, column, anchor) exactly like mmdet."""

    def __init__(self, m: MaskRCNN):
        super().__init__()
        self.backbone, self.neck, self.rpn_head = m.backbone, m.neck, m.rpn_head

    def forward(self, image):
        feats = self.neck(self.backbone(image))
        scores, deltas = [], []
        for f in feats:
            cls, reg = self.rpn_head(f)
            scores.append(cls.permute(0, 2, 3, 1).reshape(-1).sigmoid())
            deltas.append(reg.permute(0, 2, 3, 1).reshape(-1, 4))
        return (*feats[:4], torch.cat(scores, 0), torch.cat(deltas, 0))


class BBoxGraph(nn.Module):
    def __init__(self, m: MaskRCNN):
        super().__init__()
        self.head = m.roi_head.bbox_head

    def forward(self, roi_feats):
        cls, reg = self.head(roi_feats)
        return cls.softmax(dim=-1), reg


class MaskGraph(nn.Module):
    def __init__(self, m: MaskRCNN):
        super().__init__()
        self.head = m.roi_head.mask_head

    def forward(self, roi_feats):
        return self.head(roi_feats).sigmoid()


# --------------------------------------------------------------------------
def load_checkpoint(path: Path):
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:  # checkpoints with pickled metadata (your own file)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    meta = ckpt.get("meta", {}) if isinstance(ckpt, dict) else {}
    state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
    return state, meta


def detect_variant(state) -> str:
    dim = state["backbone.patch_embed.proj.weight"].shape[0]
    depth3 = len({k.split(".")[4] for k in state if k.startswith("backbone.layers.2.blocks.")})
    for name, cfg in VARIANTS.items():
        if cfg["embed_dim"] == dim and cfg["depths"][2] == depth3:
            return name
    raise SystemExit(f"Unsupported Swin backbone (embed_dim={dim}, stage-3 depth={depth3})")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export(module, args, path, input_names, output_names, dynamic_axes, opset):
    module.eval()
    kwargs = dict(
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=opset,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(module, args, str(path), dynamo=False, **kwargs)
    except TypeError:  # torch < 2.5 has no `dynamo` argument
        torch.onnx.export(module, args, str(path), **kwargs)


def check(path, module, inputs, names, tol=2e-3):
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    worst = 0.0
    for x in inputs:
        with torch.no_grad():
            ref = module(x)
        ref = [ref] if isinstance(ref, torch.Tensor) else list(ref)
        got = sess.run(None, {names[0]: x.numpy()})
        for r, g in zip(ref, got):
            r = r.numpy()
            if r.shape != g.shape:
                raise SystemExit(f"{path.name}: shape mismatch {r.shape} vs {g.shape}")
            scale = max(1.0, float(np.abs(r).max()))
            worst = max(worst, float(np.abs(r - g).max()) / scale)
    status = "ok" if worst < tol else "MISMATCH"
    print(f"  {path.name}: max relative difference vs PyTorch = {worst:.2e}  [{status}]")
    if worst >= tol:
        raise SystemExit("ONNX output differs from PyTorch; please report this.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path, help="mmdetection checkpoint, e.g. deepbryo-tiny.pth")
    ap.add_argument("-o", "--out-dir", type=Path, default=Path("models/deepbryo-tiny"))
    ap.add_argument("--classes", nargs="+", default=None, help="class names in label order")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--no-verify", action="store_true", help="skip the ONNX Runtime check")
    ap.add_argument("--zip", action="store_true", help="also write <out-dir>-onnx.zip (to attach to a GitHub release)")
    args = ap.parse_args(argv)

    state, meta = load_checkpoint(args.checkpoint)
    variant = detect_variant(state)
    num_classes = state["roi_head.mask_head.conv_logits.weight"].shape[0]
    classes = args.classes or DEFAULT_CLASSES
    if len(classes) != num_classes:
        raise SystemExit(
            f"The checkpoint predicts {num_classes} classes but {len(classes)} names were given; "
            "pass --classes name1 name2 ..."
        )
    ckpt_classes = list(meta.get("CLASSES", []) or [])
    if ckpt_classes and [c.strip() for c in ckpt_classes] != classes:
        print(
            "NOTE: the checkpoint's own class list differs from the one the DeepBryo app uses.\n"
            f"  checkpoint meta: {ckpt_classes}\n"
            f"  exporting with:  {classes}\n"
            "  (the original app overrides the checkpoint's list in the same way; pass --classes "
            "to change it)",
            file=sys.stderr,
        )

    model = MaskRCNN(variant, num_classes)
    own = model.state_dict()
    missing = sorted(set(own) - set(state))
    unexpected = sorted(k for k in set(state) - set(own))
    if missing or unexpected:
        raise SystemExit(
            "Checkpoint does not match the expected Swin Mask R-CNN layout.\n"
            f"  missing keys: {missing[:8]}{' ...' if len(missing) > 8 else ''}\n"
            f"  unexpected keys: {unexpected[:8]}{' ...' if len(unexpected) > 8 else ''}"
        )
    model.load_state_dict(state, strict=True)
    model.eval()
    print(f"Loaded Swin-{variant} Mask R-CNN with {num_classes} classes from {args.checkpoint}")

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    backbone, bbox, mask = BackboneGraph(model), BBoxGraph(model), MaskGraph(model)
    with torch.no_grad():
        export(
            backbone,
            (torch.randn(1, 3, 448, 608),),
            out / "backbone.onnx",
            ["image"],
            ["feat0", "feat1", "feat2", "feat3", "rpn_scores", "rpn_deltas"],
            {
                "image": {2: "height", 3: "width"},
                "feat0": {2: "h4", 3: "w4"},
                "feat1": {2: "h8", 3: "w8"},
                "feat2": {2: "h16", 3: "w16"},
                "feat3": {2: "h32", 3: "w32"},
                "rpn_scores": {0: "anchors"},
                "rpn_deltas": {0: "anchors"},
            },
            args.opset,
        )
        export(
            bbox,
            (torch.randn(3, 256, 7, 7),),
            out / "bbox_head.onnx",
            ["roi_feats"],
            ["scores", "deltas"],
            {"roi_feats": {0: "n"}, "scores": {0: "n"}, "deltas": {0: "n"}},
            args.opset,
        )
        export(
            mask,
            (torch.randn(3, 256, 14, 14),),
            out / "mask_head.onnx",
            ["roi_feats"],
            ["masks"],
            {"roi_feats": {0: "n"}, "masks": {0: "n"}},
            args.opset,
        )

    if not args.no_verify:
        print("Checking the exported graphs against PyTorch with ONNX Runtime:")
        check(
            out / "backbone.onnx",
            backbone,
            [torch.randn(1, 3, 448, 608), torch.randn(1, 3, 800, 1344), torch.randn(1, 3, 672, 416)],
            ["image"],
        )
        check(out / "bbox_head.onnx", bbox, [torch.randn(5, 256, 7, 7)], ["roi_feats"])
        check(out / "mask_head.onnx", mask, [torch.randn(2, 256, 14, 14)], ["roi_feats"])

    meta_out = {
        "format": 1,
        "name": f"deepbryo-{variant}",
        "classes": classes,
        "source_checkpoint": args.checkpoint.name,
        "source_sha256": sha256(args.checkpoint),
        # mmdet test pipeline (configs/_base_/datasets/coco_instance.py)
        "preprocess": {
            "max_long_edge": 1333,
            "max_short_edge": 800,
            "size_divisor": 32,
            "mean": [123.675, 116.28, 103.53],
            "std": [58.395, 57.12, 57.375],
        },
        # configs/_base_/models/mask_rcnn_swin_fpn.py
        "rpn": {
            "strides": [4, 8, 16, 32, 64],
            "anchor_scale": 8,
            "anchor_ratios": [0.5, 1.0, 2.0],
            "nms_pre": 3000,
            "max_per_img": 3000,
            "nms_iou": 0.7,
        },
        "rcnn": {
            "roi_strides": [4, 8, 16, 32],
            "finest_scale": 56,
            "bbox_stds": [0.1, 0.1, 0.2, 0.2],
            "score_thr": 0.05,
            "nms_iou": 0.5,
            "max_per_img": 500,
            "mask_thr": 0.5,
        },
        "files": {
            name: sha256(out / name) for name in ("backbone.onnx", "bbox_head.onnx", "mask_head.onnx")
        },
    }
    (out / "model.json").write_text(json.dumps(meta_out, indent=2) + "\n")
    total = sum((out / n).stat().st_size for n in meta_out["files"]) / 1e6
    print(f"Wrote {out}/ ({total:.0f} MB). Point DeepBryo at this folder or copy it next to the app.")
    if args.zip:
        import zipfile

        archive = out.parent / f"{out.name}-onnx.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            for name in (*meta_out["files"], "model.json"):
                z.write(out / name, f"{out.name}/{name}")
        print(f"Wrote {archive} ({archive.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
