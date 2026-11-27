"""Developer tool: write a random-weight checkpoint with DeepBryo's exact layout.

Used to test the whole pipeline (export -> ONNX -> Rust) against mmdetection
without the trained weights.  Head layers are scaled up so that scores, boxes
and masks are well spread instead of all sitting near chance level.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import export_onnx as E  # noqa: E402

out = Path(sys.argv[1])
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
GAINS = [float(v) for v in sys.argv[3:6]] or [40.0, 100.0, 300.0]
torch.manual_seed(seed)
m = E.MaskRCNN("tiny", 7)
with torch.no_grad():
    for name, p in m.named_parameters():
        if "relative_position_bias_table" in name:
            p.normal_(0, 0.5)
        elif ".norm" in name or name.startswith("backbone.norm"):
            p.add_(torch.randn_like(p) * 0.2)
    rh, rpn = m.roi_head, m.rpn_head
    # Random features share a large common component, which would make one
    # class win everywhere.  Remove each classifier's response to that common
    # component (zero-mean weight rows, zero bias) and amplify what is left.
    for layer, gain in ((rpn.rpn_cls, GAINS[0]), (rh.bbox_head.fc_cls, GAINS[1]), (rh.mask_head.conv_logits, GAINS[2])):
        w = layer.weight
        w.sub_(w.mean(dim=1, keepdim=True)).mul_(gain)
        layer.bias.zero_()
    rpn.rpn_reg.weight.mul_(8)
    rh.bbox_head.fc_reg.weight.mul_(6)
torch.save({"state_dict": m.state_dict(), "meta": {}}, out, _use_new_zipfile_serialization=True)
print("wrote", out)
