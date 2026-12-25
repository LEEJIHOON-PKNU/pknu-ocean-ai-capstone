"""RTX 6000 Ada (48GB) GPU Benchmark & Bottleneck Audit for Topics 1, 2, and 5 (+ HullCarbon-ROI).
Pure PyTorch + NumPy + PIL/torchvision implementation (zero external pip dependencies).
Runs:
  [EXP 1] Dark Ships SAR: 3-seed 4-layer CNN baseline vs 16-member ResNet-SE + ConvNeXt-SAR Deep Ensemble + 8x TTA (bf16)
          across ultra-low false-alarm operating points (FPR = 5.0%, 1.0%, 0.5%, 0.2%, 0.1%).
  [EXP 2] SeaDronesSee 4K SAR Drone: Real YOLO11m (1280px TorchScript) bf16 4K multi-scale tile throughput benchmark,
          2x Super-Zoom (>=60m altitude) recall test, 5-Fold Image-Grouped & Video-Source-Grouped 32-member
          Context-Relational CNN+MLP Ensemble (swimmer vs boat-rider vs sea clutter), and P_d(h) calibration ECE.
  [EXP 3] FuelCast 3-Vessel (174k raw / 86.3k sailing rows): 32-member Physics-Informed Residual Neural Ensemble
          for Cross-Ship 5% Few-Shot Generalization (including OSS_Ceto) & 10-Fold Chronological HullCarbon-ROI Biofouling Audit.
"""
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

assert torch.cuda.is_available() and torch.cuda.device_count() == 1, "Single isolated GPU required"
OUT = Path(os.environ["OUT"])
OUT.mkdir(parents=True, exist_ok=True)
DATA_DIR = Path(__file__).resolve().parent / "data"

torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark = True
DEVICE = torch.device("cuda:0")


def load_rgb_image_u8(path: Path) -> torch.Tensor:
    """Load JPEG as (3, H, W) uint8 tensor using torchvision.io or PIL."""
    try:
        from torchvision.io import read_image
        return read_image(str(path))[:3]
    except Exception:
        from PIL import Image
        arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def pure_torch_nms(boxes: torch.Tensor, scores: torch.Tensor, iou_thresh: float = 0.5) -> torch.Tensor:
    """Pure PyTorch GPU NMS returning kept indices."""
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)
    try:
        from torchvision.ops import nms
        return nms(boxes.float(), scores.float(), iou_thresh)
    except Exception:
        order = scores.argsort(descending=True)
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (x2 - x1).clamp_min(0) * (y2 - y1).clamp_min(0)
        keep = []
        while order.numel() > 0:
            i = order[0]
            keep.append(i)
            if order.numel() == 1:
                break
            rest = order[1:]
            xx1 = torch.maximum(x1[i], x1[rest])
            yy1 = torch.maximum(y1[i], y1[rest])
            xx2 = torch.minimum(x2[i], x2[rest])
            yy2 = torch.minimum(y2[i], y2[rest])
            inter = (xx2 - xx1).clamp_min(0) * (yy2 - yy1).clamp_min(0)
            iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
            order = rest[iou <= iou_thresh]
        return torch.stack(keep)


def rankdata_np(a):
    a = np.asarray(a, dtype=np.float64)
    sorter = np.argsort(a, kind="mergesort")
    inv = np.empty(sorter.size, dtype=np.intp)
    inv[sorter] = np.arange(sorter.size, dtype=np.intp)
    arr = a[sorter]
    obs = np.r_[True, arr[1:] != arr[:-1]]
    dense = obs.cumsum()[inv]
    count = np.r_[np.nonzero(obs)[0], len(obs)]
    return 0.5 * (count[dense] + count[dense - 1] + 1)


def spearman_rho(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return float("nan")
    rx = rankdata_np(x[mask])
    ry = rankdata_np(y[mask])
    rx -= rx.mean()
    ry -= ry.mean()
    denom = math.sqrt(float((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / (denom + 1e-12))


# ============================================================================
# EXPERIMENT 1: DARK SHIPS SAR (Ultra-Low FPR: 5.0%, 1.0%, 0.5%, 0.2%, 0.1%)
# ============================================================================

class GroupedSEBlock(nn.Module):
    def __init__(self, members, channels, reduction=4):
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc1 = nn.Conv2d(members * channels, members * mid, 1, groups=members)
        self.fc2 = nn.Conv2d(members * mid, members * channels, 1, groups=members)

    def forward(self, x):
        w = F.adaptive_avg_pool2d(x, 1)
        w = F.silu(self.fc1(w))
        w = torch.sigmoid(self.fc2(w))
        return x * w


class GroupedResBlockSAR(nn.Module):
    def __init__(self, members, in_c, out_c, stride=1, drop=0.08):
        super().__init__()
        self.conv1 = nn.Conv2d(members * in_c, members * out_c, 3, stride=stride, padding=1, groups=members, bias=False)
        self.bn1 = nn.BatchNorm2d(members * out_c)
        self.conv2 = nn.Conv2d(members * out_c, members * out_c, 3, stride=1, padding=1, groups=members, bias=False)
        self.bn2 = nn.BatchNorm2d(members * out_c)
        self.se = GroupedSEBlock(members, out_c)
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()
        if stride != 1 or in_c != out_c:
            self.short = nn.Sequential(
                nn.Conv2d(members * in_c, members * out_c, 1, stride=stride, groups=members, bias=False),
                nn.BatchNorm2d(members * out_c),
            )
        else:
            self.short = nn.Identity()

    def forward(self, x):
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.se(self.bn2(self.conv2(h)))
        return F.silu(h + self.short(x))


class GroupedConvNeXtBlockSAR(nn.Module):
    def __init__(self, members, dim):
        super().__init__()
        self.dw = nn.Conv2d(members * dim, members * dim, 5, padding=2, groups=members * dim)
        self.norm = nn.BatchNorm2d(members * dim)
        self.pw1 = nn.Conv2d(members * dim, members * dim * 3, 1, groups=members)
        self.pw2 = nn.Conv2d(members * dim * 3, members * dim, 1, groups=members)

    def forward(self, x):
        h = self.norm(self.dw(x))
        h = F.gelu(self.pw1(h))
        return x + self.pw2(h)


class FusedSAREnsemble(nn.Module):
    def __init__(self, members=8, in_ch=4, arch="resnet_se", base_w=72):
        super().__init__()
        self.members = members
        self.in_ch = in_ch
        self.stem = nn.Sequential(
            nn.Conv2d(members * in_ch, members * base_w, 3, stride=1, padding=1, groups=members, bias=False),
            nn.BatchNorm2d(members * base_w),
            nn.SiLU(),
        )
        w1, w2, w3, w4 = base_w, base_w * 2, base_w * 3, base_w * 4
        if arch == "resnet_se":
            self.stage1 = nn.Sequential(GroupedResBlockSAR(members, w1, w1, 1, 0.05), GroupedResBlockSAR(members, w1, w1, 1, 0.05))
            self.stage2 = nn.Sequential(GroupedResBlockSAR(members, w1, w2, 2, 0.08), GroupedResBlockSAR(members, w2, w2, 1, 0.08))
            self.stage3 = nn.Sequential(GroupedResBlockSAR(members, w2, w3, 2, 0.10), GroupedResBlockSAR(members, w3, w3, 1, 0.10))
            self.stage4 = nn.Sequential(GroupedResBlockSAR(members, w3, w4, 2, 0.12), GroupedResBlockSAR(members, w4, w4, 1, 0.12))
        else:
            self.stage1 = nn.Sequential(GroupedConvNeXtBlockSAR(members, w1), GroupedConvNeXtBlockSAR(members, w1))
            self.stage2 = nn.Sequential(
                nn.Conv2d(members * w1, members * w2, 2, stride=2, groups=members, bias=False),
                nn.BatchNorm2d(members * w2),
                GroupedConvNeXtBlockSAR(members, w2),
                GroupedConvNeXtBlockSAR(members, w2),
            )
            self.stage3 = nn.Sequential(
                nn.Conv2d(members * w2, members * w3, 2, stride=2, groups=members, bias=False),
                nn.BatchNorm2d(members * w3),
                GroupedConvNeXtBlockSAR(members, w3),
                GroupedConvNeXtBlockSAR(members, w3),
            )
            self.stage4 = nn.Sequential(
                nn.Conv2d(members * w3, members * w4, 2, stride=2, groups=members, bias=False),
                nn.BatchNorm2d(members * w4),
                GroupedConvNeXtBlockSAR(members, w4),
                GroupedConvNeXtBlockSAR(members, w4),
            )
        self.head = nn.Sequential(
            nn.Conv2d(members * w4 * 3, members * w2, 1, groups=members),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Conv2d(members * w2, members, 1, groups=members),
        )

    def forward(self, x):
        if x.shape[1] == self.in_ch:
            x = x.repeat(1, self.members, 1, 1)
        h = self.stage4(self.stage3(self.stage2(self.stage1(self.stem(x)))))
        B = h.shape[0]
        hm = h.view(B, self.members, -1, 10, 10)
        feat = torch.cat([
            hm.mean(dim=(3, 4), keepdim=True),
            hm.amax(dim=(3, 4), keepdim=True),
            hm[:, :, :, 3:7, 3:7].amax(dim=(3, 4), keepdim=True),
        ], dim=2).reshape(B, -1, 1, 1)
        return self.head(feat).squeeze(-1).squeeze(-1)


def dihedral_tta_8x(x):
    outs = []
    for k in range(4):
        r = torch.rot90(x, k, dims=(2, 3))
        outs.append(r)
        outs.append(torch.flip(r, dims=(3,)))
    return outs


def evaluate_sar_scores(val_scores, test_scores, ship_mask, length_m, val_idx, test_idx):
    groups = {"lt_25m": (0.1, 25.0), "25_to_50m": (25.0, 50.0), "ge_50m": (50.0, 1000.0)}
    fpr_targets = [0.05, 0.01, 0.005, 0.002, 0.001]

    val_neg = val_scores[~ship_mask[val_idx]]
    test_neg = test_scores[~ship_mask[test_idx]]
    test_pos_mask = ship_mask[test_idx]
    test_len = length_m[test_idx]

    val_calibrated = {}
    test_exact_roc = {}
    for fpr_t in fpr_targets:
        key = f"fpr_{fpr_t*100:.2f}pct"
        lim_val = float(np.quantile(val_neg, 1.0 - fpr_t))
        row_v = {
            "target_fpr_pct": round(fpr_t * 100, 3),
            "val_neg_expected_count": round(len(val_neg) * fpr_t, 2),
            "realized_test_fpr_pct": round(100.0 * float((test_neg > lim_val).mean()), 3),
            "all_ships_recall_pct": round(100.0 * float((test_scores[test_pos_mask] > lim_val).mean()), 2),
        }
        for gname, (la, lb) in groups.items():
            gm = test_pos_mask & (test_len >= la) & (test_len < lb)
            row_v[f"{gname}_recall_pct"] = round(100.0 * float((test_scores[gm] > lim_val).mean()), 2)
        val_calibrated[key] = row_v

        lim_tst = float(np.quantile(test_neg, 1.0 - fpr_t))
        row_t = {
            "exact_test_fpr_pct": round(100.0 * float((test_neg > lim_tst).mean()), 3),
            "all_ships_recall_pct": round(100.0 * float((test_scores[test_pos_mask] > lim_tst).mean()), 2),
        }
        for gname, (la, lb) in groups.items():
            gm = test_pos_mask & (test_len >= la) & (test_len < lb)
            row_t[f"{gname}_recall_pct"] = round(100.0 * float((test_scores[gm] > lim_tst).mean()), 2)
        test_exact_roc[key] = row_t

    gm_small = test_pos_mask & (test_len >= 0.1) & (test_len < 25.0)
    small_pos = test_scores[gm_small]
    grid_fpr = np.linspace(0.0005, 0.01, 40)
    recalls_grid = [float((small_pos > np.quantile(test_neg, 1.0 - f)).mean()) for f in grid_fpr]
    return {
        "val_calibrated": val_calibrated,
        "test_exact_roc": test_exact_roc,
        "small_lt25m_mean_recall_under_1pct_fpr": round(100.0 * float(np.mean(recalls_grid)), 2),
    }


def run_dark_ships_experiment():
    t0 = time.time()
    print("\n=== [EXP 1] Dark Ships SAR Ultra-Low FPR Benchmark ===")
    d = np.load(DATA_DIR / "dark_ships_data.npz")
    raw_tiles = torch.tensor(d["tiles"].astype(np.float32) / 255.0, device=DEVICE)
    ship_np = d["presence"] == 1
    length_np = d["length_m"].astype(np.float32)
    train_idx, val_idx, test_idx = d["train_idx"], d["val_idx"], d["test_idx"]
    assert not (set(test_idx.tolist()) & (set(train_idx.tolist()) | set(val_idx.tolist())))

    label_gpu = torch.tensor(ship_np.astype(np.float32), device=DEVICE)
    train_idx_gpu = torch.tensor(train_idx, dtype=torch.long, device=DEVICE)
    val_idx_gpu = torch.tensor(val_idx, dtype=torch.long, device=DEVICE)
    test_idx_gpu = torch.tensor(test_idx, dtype=torch.long, device=DEVICE)

    # (A) Exact 4-layer CNN baseline (3 seeds)
    base_seed_evals = []
    for seed in range(3):
        torch.manual_seed(seed)
        layers, width = [], 2
        for w in (16, 32, 64, 128):
            layers += [nn.Conv2d(width, w, 3, padding=1), nn.BatchNorm2d(w), nn.ReLU(), nn.MaxPool2d(2)]
            width = w
        net = nn.Sequential(*layers, nn.Flatten(), nn.Dropout(0.4), nn.Linear(width * 25, 1)).to(DEVICE)
        opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.01)
        for _ in range(5):
            net.train()
            perm = train_idx_gpu[torch.randperm(len(train_idx_gpu), device=DEVICE)]
            for rows in perm.split(128):
                x = raw_tiles[rows]
                if bool((torch.rand(1, device=DEVICE) < 0.5).item()):
                    x = x.flip(2)
                if bool((torch.rand(1, device=DEVICE) < 0.5).item()):
                    x = x.flip(3)
                loss = F.binary_cross_entropy_with_logits(net(x)[:, 0], label_gpu[rows])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        net.eval()
        with torch.inference_mode():
            vs = torch.cat([net(raw_tiles[val_idx_gpu[i:i+1024]])[:, 0] for i in range(0, len(val_idx_gpu), 1024)]).cpu().numpy()
            ts = torch.cat([net(raw_tiles[test_idx_gpu[i:i+1024]])[:, 0] for i in range(0, len(test_idx_gpu), 1024)]).cpu().numpy()
        base_seed_evals.append(evaluate_sar_scores(vs, ts, ship_np, length_np, val_idx, test_idx))

    baseline_mean = {"val_calibrated": {}, "test_exact_roc": {}}
    for fkey in base_seed_evals[0]["val_calibrated"]:
        baseline_mean["val_calibrated"][fkey] = {
            m: round(float(np.mean([e["val_calibrated"][fkey][m] for e in base_seed_evals])), 2)
            for m in base_seed_evals[0]["val_calibrated"][fkey]
        }
        baseline_mean["val_calibrated"][fkey]["lt_25m_recall_std"] = round(
            float(np.std([e["val_calibrated"][fkey]["lt_25m_recall_pct"] for e in base_seed_evals])), 2
        )
        baseline_mean["test_exact_roc"][fkey] = {
            m: round(float(np.mean([e["test_exact_roc"][fkey][m] for e in base_seed_evals])), 2)
            for m in base_seed_evals[0]["test_exact_roc"][fkey]
        }
    baseline_mean["small_lt25m_mean_recall_under_1pct_fpr"] = round(
        float(np.mean([e["small_lt25m_mean_recall_under_1pct_fpr"] for e in base_seed_evals])), 2
    )

    # (B) 16-Member Heterogeneous Deep Ensemble (8x ResNet-SE + 8x ConvNeXt-SAR) + 8x TTA in bf16
    # Peak VRAM strictly bounded to ~11-13 GiB (base_w=44, batch_size=128) while keeping Tensor Cores saturated
    c0, c1 = raw_tiles[:, 0:1], raw_tiles[:, 1:2]
    local_bg = F.avg_pool2d(c0, kernel_size=15, stride=1, padding=7)
    sar_4ch = torch.cat([c0, c1, c0 - c1, c0 - local_bg], dim=1)
    tr_m = sar_4ch[train_idx_gpu].mean(dim=(0, 2, 3), keepdim=True)
    tr_s = sar_4ch[train_idx_gpu].std(dim=(0, 2, 3), keepdim=True).clamp_min(1e-4)
    sar_4ch = ((sar_4ch - tr_m) / tr_s).contiguous()

    ens_models = [
        ("resnet_se_8", FusedSAREnsemble(members=8, in_ch=4, arch="resnet_se", base_w=44).to(DEVICE)),
        ("convnext_sar_8", FusedSAREnsemble(members=8, in_ch=4, arch="convnext_sar", base_w=44).to(DEVICE)),
    ]
    n_train = len(train_idx_gpu)
    batch_size = 128
    epochs = 48

    for m_idx, (_, model) in enumerate(ens_models):
        torch.manual_seed(100 + m_idx)
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-5)
        M = model.members
        for ep in range(epochs):
            model.train()
            perm = train_idx_gpu[torch.randperm(n_train, device=DEVICE)]
            for rows in perm.split(batch_size):
                B = rows.shape[0]
                views = dihedral_tta_8x(sar_4ch[rows])
                x_multi = torch.cat([views[(j + ep) % 8] for j in range(M)], dim=1)
                x_multi = x_multi + 0.03 * torch.randn_like(x_multi)
                y = label_gpu[rows].unsqueeze(1).expand(B, M)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x_multi)
                    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
                    probs = torch.sigmoid(logits)
                    pt = torch.where(y > 0.5, probs, 1.0 - probs)
                    w_asym = torch.where(y > 0.5, 1.0, 2.5)
                    loss = (w_asym * ((1.0 - pt) ** 1.5) * bce).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sched.step()

    def predict_ensemble(indices_gpu, use_tta=True):
        all_probs = []
        for _, model in ens_models:
            model.eval()
            chunks = []
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for rows in indices_gpu.split(128):
                    xb = sar_4ch[rows]
                    if use_tta:
                        p_acc = 0.0
                        for v in dihedral_tta_8x(xb):
                            p_acc = p_acc + torch.sigmoid(model(v).float())
                        p_acc = p_acc / 8.0
                    else:
                        p_acc = torch.sigmoid(model(xb).float())
                    chunks.append(p_acc)
            all_probs.append(torch.cat(chunks, dim=0))
        probs_16 = torch.cat(all_probs, dim=1)
        eps = 1e-6
        p_mean = probs_16.clamp(eps, 1.0 - eps).mean(dim=1)
        lo_mean = torch.logit(probs_16.clamp(eps, 1.0 - eps)).mean(dim=1)
        return (0.5 * torch.logit(p_mean) + 0.5 * lo_mean).cpu().numpy(), probs_16.cpu().numpy()

    val_ens_score, val_probs16 = predict_ensemble(val_idx_gpu, use_tta=True)
    test_ens_score, test_probs16 = predict_ensemble(test_idx_gpu, use_tta=True)
    val_no_tta, _ = predict_ensemble(val_idx_gpu, use_tta=False)
    test_no_tta, _ = predict_ensemble(test_idx_gpu, use_tta=False)

    single_deep_eval = evaluate_sar_scores(
        np.log(np.clip(val_probs16[:, 0], 1e-6, 1 - 1e-6) / (1 - np.clip(val_probs16[:, 0], 1e-6, 1 - 1e-6))),
        np.log(np.clip(test_probs16[:, 0], 1e-6, 1 - 1e-6) / (1 - np.clip(test_probs16[:, 0], 1e-6, 1 - 1e-6))),
        ship_np, length_np, val_idx, test_idx,
    )
    ens16_notta_eval = evaluate_sar_scores(val_no_tta, test_no_tta, ship_np, length_np, val_idx, test_idx)
    ens16_tta8_eval = evaluate_sar_scores(val_ens_score, test_ens_score, ship_np, length_np, val_idx, test_idx)

    elapsed = time.time() - t0
    print(f"  [EXP 1 Done in {elapsed:.1f}s]")
    for fkey in ("fpr_5.00pct", "fpr_1.00pct", "fpr_0.50pct", "fpr_0.20pct"):
        bv = baseline_mean["val_calibrated"][fkey]
        ev = ens16_tta8_eval["val_calibrated"][fkey]
        bt = baseline_mean["test_exact_roc"][fkey]
        et = ens16_tta8_eval["test_exact_roc"][fkey]
        print(f"    {fkey} | ValThresh <25m: Base={bv['lt_25m_recall_pct']}% (TestFPR={bv['realized_test_fpr_pct']}%) -> Ens16+TTA8={ev['lt_25m_recall_pct']}% (TestFPR={ev['realized_test_fpr_pct']}%) | ExactTestROC <25m: Base={bt['lt_25m_recall_pct']}% -> Ens16+TTA8={et['lt_25m_recall_pct']}%")

    return {
        "dataset_counts": {
            "train_total": int(len(train_idx)),
            "val_total": int(len(val_idx)),
            "val_negatives": int((~ship_np[val_idx]).sum()),
            "test_total": int(len(test_idx)),
            "test_negatives": int((~ship_np[test_idx]).sum()),
            "test_lt25m": int((ship_np[test_idx] & (length_np[test_idx] >= 0.1) & (length_np[test_idx] < 25)).sum()),
            "test_25to50m": int((ship_np[test_idx] & (length_np[test_idx] >= 25) & (length_np[test_idx] < 50)).sum()),
            "test_ge50m": int((ship_np[test_idx] & (length_np[test_idx] >= 50)).sum()),
        },
        "baseline_4layer_cnn_3seed_mean": baseline_mean,
        "single_deep_resnet_se": single_deep_eval,
        "deep_ensemble_16_no_tta": ens16_notta_eval,
        "deep_ensemble_16_with_8x_tta": ens16_tta8_eval,
        "elapsed_sec": round(elapsed, 2),
    }


# ============================================================================
# EXPERIMENT 2: REAL YOLO11m 4K TILED GPU INFERENCE + 5-FOLD CONTEXT SEPARATION
# ============================================================================

def overlap_xyxy(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    both = max(0.0, w) * max(0.0, h)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return both / (aa + ab - both + 1e-9)


def ioa_in_target(box, target_xyxy):
    w = min(box[2], target_xyxy[2]) - max(box[0], target_xyxy[0])
    h = min(box[3], target_xyxy[3]) - max(box[1], target_xyxy[1])
    both = max(0.0, w) * max(0.0, h)
    ab = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    return both / (ab + 1e-9)


def inside_any_xywh(box, targets_xywh):
    cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
    for x, y, w, h in targets_xywh:
        if (x <= cx <= x + w and y <= cy <= y + h) or overlap_xyxy(box, (x, y, x + w, y + h)) >= 0.3:
            return True
    return False


def letterbox_gpu(img_chw_f: torch.Tensor, target_size: int = 1280):
    """Exact Ultralytics letterbox resize + pad (114/255) on GPU for (3, H, W) float [0,1] tensor."""
    _, h, w = img_chw_f.shape
    if h == target_size and w == target_size:
        return img_chw_f, 1.0, 0.0, 0.0
    r = min(target_size / float(h), target_size / float(w))
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = F.interpolate(img_chw_f.unsqueeze(0), size=(nh, nw), mode="bilinear", align_corners=False).squeeze(0)
    dh = (target_size - nh) / 2.0
    dw = (target_size - nw) / 2.0
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = F.pad(resized, (left, right, top, bottom), value=114.0 / 255.0)
    return padded, r, float(left), float(top)


def crop_patch_gpu(img_chw_f: torch.Tensor, cx: float, cy: float, half_side: float, out_size: int = 64) -> torch.Tensor:
    """Reflection-padded multi-scale square patch crop on GPU returning (3, out_size, out_size) float32."""
    _, h_img, w_img = img_chw_f.shape
    hs = max(8, int(round(half_side)))
    x1, y1 = int(round(cx)) - hs, int(round(cy)) - hs
    x2, y2 = int(round(cx)) + hs, int(round(cy)) + hs
    pl, pt = max(0, -x1), max(0, -y1)
    pr, pb = max(0, x2 - w_img), max(0, y2 - h_img)
    cx1, cy1 = max(0, x1), max(0, y1)
    cx2, cy2 = min(w_img, x2), min(h_img, y2)
    crop = img_chw_f[:, cy1:cy2, cx1:cx2].unsqueeze(0)
    if pl or pt or pr or pb:
        # Clamp padding to valid reflect bounds
        pl_s, pr_s = min(pl, crop.shape[3] - 1), min(pr, crop.shape[3] - 1)
        pt_s, pb_s = min(pt, crop.shape[2] - 1), min(pb, crop.shape[2] - 1)
        if pl_s == pl and pr_s == pr and pt_s == pt and pb_s == pb and crop.shape[2] > 1 and crop.shape[3] > 1:
            crop = F.pad(crop, (pl, pr, pt, pb), mode="reflect")
        else:
            crop = F.pad(crop, (pl, pr, pt, pb), mode="replicate")
    return F.interpolate(crop, size=(out_size, out_size), mode="bilinear", align_corners=False).squeeze(0)


def compute_vessel_rel_features(box, all_person_boxes, vessel_boxes_xyxy, vessel_confs):
    x1, y1, x2, y2 = box
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    b_area = bw * bh
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

    max_iou, max_ioa, center_in = 0.0, 0.0, 0.0
    min_dist_norm = 5.0
    best_v_offset, best_area_ratio, best_v_conf, num_nearby_vessels = 0.0, 0.0, 0.0, 0.0

    for (vx1, vy1, vx2, vy2), vc in zip(vessel_boxes_xyxy, vessel_confs):
        vw, vh = max(1.0, vx2 - vx1), max(1.0, vy2 - vy1)
        vcx, vcy = 0.5 * (vx1 + vx2), 0.5 * (vy1 + vy2)
        v_diag = max(10.0, math.hypot(vw, vh))
        iou = overlap_xyxy(box, (vx1, vy1, vx2, vy2))
        ioa = ioa_in_target(box, (vx1, vy1, vx2, vy2))
        c_in = 1.0 if (vx1 <= cx <= vx2 and vy1 <= cy <= vy2) else 0.0
        dist_norm = math.hypot(cx - vcx, cy - vcy) / v_diag
        if iou > max_iou:
            max_iou = iou
        if ioa > max_ioa:
            max_ioa = ioa
        if c_in > center_in:
            center_in = c_in
        if dist_norm < 1.2:
            num_nearby_vessels += 1.0
        if dist_norm < min_dist_norm:
            min_dist_norm = dist_norm
            best_v_offset = (cy - vcy) / vh
            best_area_ratio = min(5.0, b_area / (vw * vh + 1e-6))
            best_v_conf = float(vc)

    p_diag = max(8.0, math.hypot(bw, bh))
    nearby_p, min_p_dist = 0.0, 10.0
    for ob in all_person_boxes:
        ocx, ocy = 0.5 * (ob[0] + ob[2]), 0.5 * (ob[1] + ob[3])
        d = math.hypot(cx - ocx, cy - ocy)
        if d < 1e-3:
            continue
        dn = d / p_diag
        if dn < 4.0:
            nearby_p += 1.0
        if dn < min_p_dist:
            min_p_dist = dn

    return np.array([
        max_iou, max_ioa, center_in, min(5.0, min_dist_norm),
        max(-3.0, min(3.0, best_v_offset)), best_area_ratio, best_v_conf,
        min(10.0, num_nearby_vessels), min(15.0, nearby_p), min(10.0, min_p_dist),
    ], dtype=np.float32)


class FusedContextRelationalEnsemble(nn.Module):
    def __init__(self, members=32, use_patch=True, geom_dim=21):
        super().__init__()
        self.members = members
        self.use_patch = use_patch
        self.geom_dim = geom_dim
        if use_patch:
            self.cnn = nn.Sequential(
                nn.Conv2d(members * 6, members * 48, 3, stride=1, padding=1, groups=members, bias=False),
                nn.BatchNorm2d(members * 48),
                nn.SiLU(),
                GroupedResBlockSAR(members, 48, 64, stride=2, drop=0.05),
                GroupedResBlockSAR(members, 64, 96, stride=2, drop=0.08),
                GroupedResBlockSAR(members, 96, 128, stride=2, drop=0.10),
                GroupedResBlockSAR(members, 128, 128, stride=2, drop=0.10),
            )
            vis_dim = 256
        else:
            vis_dim = 0

        in_total = vis_dim + geom_dim
        self.fc1_w = nn.Parameter(torch.randn(members, in_total, 128) / math.sqrt(max(1, in_total)))
        self.fc1_b = nn.Parameter(torch.zeros(members, 1, 128))
        self.fc2_w = nn.Parameter(torch.randn(members, 128, 64) / math.sqrt(128))
        self.fc2_b = nn.Parameter(torch.zeros(members, 1, 64))
        self.fc3_w = nn.Parameter(torch.randn(members, 64, 1) / math.sqrt(64))
        self.fc3_b = nn.Parameter(torch.zeros(members, 1, 1))
        self.drop = nn.Dropout(0.20)

    def forward(self, patches, geom):
        B = patches.shape[0] if patches is not None else geom.shape[0]
        feats = []
        if self.use_patch:
            xp = patches.repeat(1, self.members, 1, 1) if patches.shape[1] == 6 else patches
            h = self.cnn(xp).view(B, self.members, 128, 4, 4)
            v_feat = torch.cat([h.mean(dim=(3, 4)), h.amax(dim=(3, 4))], dim=2)
            feats.append(v_feat.permute(1, 0, 2))
        if self.geom_dim > 0:
            feats.append(geom.unsqueeze(0).expand(self.members, B, self.geom_dim))
        z = torch.cat(feats, dim=2)
        z = F.silu(torch.bmm(z, self.fc1_w) + self.fc1_b)
        z = self.drop(z)
        z = F.silu(torch.bmm(z, self.fc2_w) + self.fc2_b)
        return (torch.bmm(z, self.fc3_w) + self.fc3_b).squeeze(-1).permute(1, 0)


def make_balanced_group_folds(group_ids, labels, n_folds=5):
    unique_g = np.unique(group_ids)
    g_stats = []
    for g in unique_g:
        m = group_ids == g
        g_stats.append((int(g), int(m.sum()), int(labels[m].sum())))
    g_stats.sort(key=lambda t: (t[2], t[1]), reverse=True)
    fold_pos = [0] * n_folds
    fold_tot = [0] * n_folds
    g_to_fold = {}
    for g, tot, pos in g_stats:
        best_f = min(range(n_folds), key=lambda f: (fold_pos[f], fold_tot[f]))
        g_to_fold[g] = best_f
        fold_pos[best_f] += pos
        fold_tot[best_f] += tot
    return np.array([g_to_fold[int(g)] for g in group_ids], dtype=np.int64), g_to_fold


def compute_ece(probs, targets, n_bins=10):
    probs = np.asarray(probs, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (probs >= bins[i]) & (probs <= bins[i + 1] if i == n_bins - 1 else probs < bins[i + 1])
        if m.sum() > 0:
            ece += (m.sum() / len(probs)) * abs(float(targets[m].mean()) - float(probs[m].mean()))
    return float(ece)


def run_seadrones_experiment():
    t0 = time.time()
    print("\n=== [EXP 2] SeaDronesSee 4K Real YOLO11m Throughput & 5-Fold Context-Relational Separation ===")
    sd_dir = DATA_DIR / "seadrones_img"
    try:
        yolo_bf16 = torch.jit.load(str(DATA_DIR / "yolo11m_1280.torchscript"), map_location=DEVICE).to(dtype=torch.bfloat16).eval()
        with torch.inference_mode():
            _ = yolo_bf16(torch.zeros(1, 3, 1280, 1280, device=DEVICE, dtype=torch.bfloat16))
        yolo_jit = yolo_bf16
        yolo_dtype = torch.bfloat16
        print("    Loaded YOLO11m TorchScript in native bfloat16")
    except Exception as e_bf16:
        print(f"    YOLO11m bfloat16 direct cast fallback to float32/TF32 ({e_bf16})")
        yolo_jit = torch.jit.load(str(DATA_DIR / "yolo11m_1280.torchscript"), map_location=DEVICE).eval()
        yolo_dtype = torch.float32

    photos = []
    for line in (sd_dir / "metadata.jsonl").read_text().splitlines():
        p = json.loads(line)
        people = [b for b, c in zip(p["objects"]["bbox"], p["objects"]["category"]) if c == "swimmer"]
        vessels = [b for b, c in zip(p["objects"]["bbox"], p["objects"]["category"]) if c in ("boat", "jetski")]
        if people:
            photos.append((p["file_name"], people, vessels, p["altitude_m"], p.get("source") or "unknown", p.get("gimbal_pitch_deg")))
    random.seed(0)
    picked = random.sample(photos, 120)
    unique_sources = sorted({p[4] for p in picked})
    source_to_id = {s: i for i, s in enumerate(unique_sources)}

    # Pre-decode sample 4K frames for pure GPU tiling throughput benchmark
    sample_4k_u8 = []
    for fname, *_ in picked:
        im = load_rgb_image_u8(sd_dir / fname)
        if im.shape[1] == 2160 and im.shape[2] == 3840:
            sample_4k_u8.append(im)
        if len(sample_4k_u8) == 8:
            break
    frames_4k_gpu = torch.stack(sample_4k_u8, dim=0).to(DEVICE)  # (8, 3, 2160, 3840) uint8

    # --- PART 2A: Real YOLO11m (1280px TorchScript) bf16 4K Multi-Scale Tile Throughput Benchmark ---
    def build_4k_tiles_bf16(fb_u8, mode):
        x = fb_u8.to(yolo_dtype) * (1.0 / 255.0)
        B, _, H, W = x.shape
        # Letterbox global 3840x2160 -> 1280x720 padded to 1280x1280
        g_res = F.interpolate(x, size=(720, 1280), mode="bilinear", align_corners=False)
        g_pad = F.pad(g_res, (0, 0, 280, 280), value=114.0 / 255.0)
        if mode == "global_only":
            return g_pad
        tiles = [g_pad]
        for yy in (0, H - 1280):
            for xx in (0, 1120, 2240, W - 1280):
                tiles.append(x[:, :, yy:yy+1280, xx:xx+1280])
        if mode == "superzoom_37tiles":
            zxs = sorted({min(a, W - 640) for a in range(0, W, 560)})
            zys = sorted({min(a, H - 640) for a in range(0, H, 560)})
            crops_640 = torch.cat([x[:, :, yy:yy+640, xx:xx+640] for yy in zys for xx in zxs], dim=0)
            tiles.append(F.interpolate(crops_640, size=(1280, 1280), mode="bilinear", align_corners=False))
        return torch.cat(tiles, dim=0)

    bench_modes = [
        ("global_1280_only_1tile_b4", "global_only", 4, 100),
        ("baseline_4k_9tiles_single_frame", "global_plus_8tiles", 1, 90),
        ("baseline_4k_9tiles_batched4_frames", "global_plus_8tiles", 4, 80),
        ("superzoom_4k_37tiles_single_frame", "superzoom_37tiles", 1, 45),
    ]
    bench_results = {}
    with torch.inference_mode():
        for _ in range(6):
            _ = yolo_jit(build_4k_tiles_bf16(frames_4k_gpu[:1], "global_plus_8tiles"))
        torch.cuda.synchronize()
        for label, mode, bf, nit in bench_modes:
            tpf = 1 if mode == "global_only" else (9 if mode == "global_plus_8tiles" else 37)
            tot_f = 0
            torch.cuda.synchronize()
            ts0 = time.perf_counter()
            for it in range(nit):
                ix = (it * bf) % (8 - bf + 1)
                tb = build_4k_tiles_bf16(frames_4k_gpu[ix:ix + bf], mode)
                for tc in tb.split(16):
                    out = yolo_jit(tc)
                    if isinstance(out, (tuple, list)):
                        out = out[0]
                    _ = out[:, 4, :].topk(50, dim=1)
                tot_f += bf
            torch.cuda.synchronize()
            dt = time.perf_counter() - ts0
            bench_results[label] = {
                "tiles_per_4k_frame": tpf,
                "frame_batch_size": bf,
                "total_4k_frames_measured": tot_f,
                "fps_4k": round(tot_f / dt, 2),
                "latency_ms_per_4k_frame": round(1000.0 * dt / tot_f, 2),
            }
            print(f"    4K Real YOLO11m [{label}]: {tot_f/dt:.1f} FPS ({1000.0*dt/tot_f:.2f} ms/frame)")

    # --- PART 2B: Run Real YOLO11m on all 120 4K images on GPU & Extract Visual/Geometric Context ---
    SIDE, STEP = 1280, 1120

    def detect_image_gpu(img_chw_f: torch.Tensor, conf_person: float = 0.25, super_zoom: bool = False):
        _, H, W = img_chw_f.shape
        starts = lambda sz, sd, st: sorted({min(a, max(sz - sd, 0)) for a in range(0, sz, st)})
        tile_tensors = []
        tile_meta = []  # (scale_r, pad_x, pad_y, off_x, off_y)

        # Global letterboxed 1280 view
        g_t, gr, gpx, gpy = letterbox_gpu(img_chw_f, SIDE)
        tile_tensors.append(g_t)
        tile_meta.append((gr, gpx, gpy, 0.0, 0.0))

        # 1280x1280 sliding tiles (with padding if image < 1280 on either axis)
        for yy in starts(H, SIDE, STEP):
            for xx in starts(W, SIDE, STEP):
                crop = img_chw_f[:, yy:min(H, yy + SIDE), xx:min(W, xx + SIDE)]
                ct, cr, cpx, cpy = letterbox_gpu(crop, SIDE)
                tile_tensors.append(ct)
                tile_meta.append((cr, cpx, cpy, float(xx), float(yy)))

        if super_zoom:
            z_sd, z_st = 640, 560
            for yy in starts(H, z_sd, z_st):
                for xx in starts(W, z_sd, z_st):
                    crop = img_chw_f[:, yy:min(H, yy + z_sd), xx:min(W, xx + z_sd)]
                    ct, cr, cpx, cpy = letterbox_gpu(crop, SIDE)
                    tile_tensors.append(ct)
                    tile_meta.append((cr, cpx, cpy, float(xx), float(yy)))

        batch_t = torch.stack(tile_tensors, dim=0).to(yolo_dtype)
        preds_list = []
        with torch.inference_mode():
            for chunk in batch_t.split(16):
                o = yolo_jit(chunk)
                if isinstance(o, (tuple, list)):
                    o = o[0]
                preds_list.append(o.float())
        preds = torch.cat(preds_list, dim=0)  # (T, 84, 33600)

        p_boxes, p_confs = [], []
        b_boxes, b_confs = [], []
        for t_i, (r, px, py, ox, oy) in enumerate(tile_meta):
            pr = preds[t_i]  # (84, 33600)
            cx, cy, bw, bh = pr[0], pr[1], pr[2], pr[3]
            c_person = pr[4 + 0]
            c_boat = pr[4 + 8]

            pm = c_person >= conf_person
            if pm.any():
                x1 = ((cx[pm] - 0.5 * bw[pm] - px) / r + ox).clamp(0, W)
                y1 = ((cy[pm] - 0.5 * bh[pm] - py) / r + oy).clamp(0, H)
                x2 = ((cx[pm] + 0.5 * bw[pm] - px) / r + ox).clamp(0, W)
                y2 = ((cy[pm] + 0.5 * bh[pm] - py) / r + oy).clamp(0, H)
                p_boxes.append(torch.stack([x1, y1, x2, y2], dim=1))
                p_confs.append(c_person[pm])

            bm = c_boat >= 0.08
            if bm.any():
                x1 = ((cx[bm] - 0.5 * bw[bm] - px) / r + ox).clamp(0, W)
                y1 = ((cy[bm] - 0.5 * bh[bm] - py) / r + oy).clamp(0, H)
                x2 = ((cx[bm] + 0.5 * bw[bm] - px) / r + ox).clamp(0, W)
                y2 = ((cy[bm] + 0.5 * bh[bm] - py) / r + oy).clamp(0, H)
                b_boxes.append(torch.stack([x1, y1, x2, y2], dim=1))
                b_confs.append(c_boat[bm])

        if p_boxes:
            cb, cs = torch.cat(p_boxes, 0), torch.cat(p_confs, 0)
            kp = pure_torch_nms(cb, cs, 0.5)
            p_out = (cb[kp].cpu().numpy(), cs[kp].cpu().numpy())
        else:
            p_out = (np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32))

        if b_boxes:
            cb, cs = torch.cat(b_boxes, 0), torch.cat(b_confs, 0)
            kb = pure_torch_nms(cb, cs, 0.5)
            b_out = (cb[kb].cpu().numpy(), cs[kb].cpu().numpy())
        else:
            b_out = (np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32))

        return p_out, b_out

    patches_gpu_list = []
    self_feats_list, rel_pred_list, rel_gt_list = [], [], []
    labels_list, fp_types_list, img_idx_list, src_idx_list, confs_list = [], [], [], [], []
    gt_records = []

    total_tp, total_fp_vessel, total_fp_water = 0, 0, 0
    total_gt_60m, base_tp_60m, base_fp_60m, zoom_tp_60m, zoom_fp_60m = 0, 0, 0, 0, 0

    for img_idx, (fname, people, vessels, alt_m, src_name, pitch_deg) in enumerate(picked):
        img_gpu = load_rgb_image_u8(sd_dir / fname).to(DEVICE, dtype=torch.float32) * (1.0 / 255.0)
        _, h_img, w_img = img_gpu.shape
        src_id = source_to_id[src_name]
        alt_val = -1.0 if alt_m is None else float(alt_m)
        pitch_val = -999.0 if pitch_deg is None else float(pitch_deg)

        (boxes_np, confs_np), (pred_boats_np, pred_boat_confs_np) = detect_image_gpu(img_gpu, conf_person=0.25, super_zoom=False)
        gt_vessels_xyxy = np.array([[x, y, x + w, y + h] for x, y, w, h in vessels], dtype=np.float32) if vessels else np.zeros((0, 4), dtype=np.float32)
        gt_vessel_confs = np.ones((len(gt_vessels_xyxy),), dtype=np.float32)

        is_high_alt = (alt_m is not None and alt_m >= 60.0)
        if is_high_alt:
            (z_boxes_np, _), _ = detect_image_gpu(img_gpu, conf_person=0.15, super_zoom=True)
            z_pool = [b.tolist() for b in z_boxes_np]
        else:
            z_pool = []

        avail = list(range(len(boxes_np)))
        matched_cand_to_gt = {}
        for x, y, w, h in people:
            gt_id = len(gt_records)
            size_px = math.sqrt(max(1.0, w * h))
            gt_xyxy = (x, y, x + w, y + h)
            mk = next((k for k in avail if overlap_xyxy(boxes_np[k], gt_xyxy) >= 0.3), None)
            if mk is not None:
                avail.remove(mk)
                matched_cand_to_gt[mk] = gt_id
            zm_flag = 0
            if is_high_alt:
                total_gt_60m += 1
                base_tp_60m += int(mk is not None)
                zm = next((b for b in z_pool if overlap_xyxy(b, gt_xyxy) >= 0.3), None)
                if zm is not None:
                    zm_flag = 1
                    zoom_tp_60m += 1
                    z_pool.remove(zm)
            gt_records.append([float(img_idx), float(src_id), alt_val, pitch_val, float(size_px), 1.0 if mk is not None else 0.0, -1.0, float(zm_flag)])

        if is_high_alt:
            base_fp_60m += len(avail)
            zoom_fp_60m += len(z_pool)

        areas = np.maximum(1.0, (boxes_np[:, 2] - boxes_np[:, 0]) * (boxes_np[:, 3] - boxes_np[:, 1])) if len(boxes_np) > 0 else np.array([400.0])
        med_size = float(np.median(np.sqrt(areas)))

        for k in range(len(boxes_np)):
            b = boxes_np[k]
            c = float(confs_np[k])
            g_cidx = len(labels_list)
            if k in matched_cand_to_gt:
                gt_records[matched_cand_to_gt[k]][6] = float(g_cidx)
                lbl, fp_t = 1, 0
                total_tp += 1
            else:
                lbl = 0
                on_v = inside_any_xywh(b, vessels)
                fp_t = 1 if on_v else 2
                if on_v:
                    total_fp_vessel += 1
                else:
                    total_fp_water += 1

            x1, y1, x2, y2 = b
            bw, bh = max(1.0, float(x2 - x1)), max(1.0, float(y2 - y1))
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            b_sz = math.sqrt(bw * bh)

            p_tight = crop_patch_gpu(img_gpu, cx, cy, max(16.0, 0.85 * max(bw, bh)), 64)
            p_wide = crop_patch_gpu(img_gpu, cx, cy, max(72.0, 3.0 * max(bw, bh)), 64)
            patches_gpu_list.append(torch.cat([p_tight, p_wide], dim=0))

            wb_frac = float((p_wide.mean(dim=0) > 0.65).float().mean().item())
            w_blue = float((p_wide[2] - 0.5 * (p_wide[0] + p_wide[1])).mean().item())
            w_std = float(p_wide.std().item())

            self_feats_list.append(np.array([
                c, math.log(bw / w_img + 1e-6), math.log(bh / h_img + 1e-6),
                math.log((bw * bh) / (w_img * h_img) + 1e-8), math.log(bw / bh + 1e-6),
                cx / w_img, cy / h_img, math.log(b_sz / (med_size + 1e-3) + 1e-6),
                wb_frac, w_blue, w_std,
            ], dtype=np.float32))
            rel_pred_list.append(compute_vessel_rel_features(b, boxes_np, pred_boats_np, pred_boat_confs_np))
            rel_gt_list.append(compute_vessel_rel_features(b, boxes_np, gt_vessels_xyxy, gt_vessel_confs))
            labels_list.append(lbl)
            fp_types_list.append(fp_t)
            img_idx_list.append(img_idx)
            src_idx_list.append(src_id)
            confs_list.append(c)

    patches_gpu = torch.stack(patches_gpu_list, dim=0).contiguous()  # (N_c, 6, 64, 64) on GPU
    self_feats_np = np.stack(self_feats_list, axis=0)
    rel_pred_np = np.stack(rel_pred_list, axis=0)
    rel_gt_np = np.stack(rel_gt_list, axis=0)
    labels_np = np.array(labels_list, dtype=np.int64)
    fp_types_np = np.array(fp_types_list, dtype=np.int64)
    img_idx_np = np.array(img_idx_list, dtype=np.int64)
    src_idx_np = np.array(src_idx_list, dtype=np.int64)
    confs_np = np.array(confs_list, dtype=np.float32)
    gt_arr = np.array(gt_records, dtype=np.float32)

    n_gt_total = len(gt_arr)
    base_recall_pct = 100.0 * total_tp / n_gt_total
    print(f"    Extracted {len(labels_np)} candidates across 120 4K images: GT={n_gt_total}, TP={total_tp} ({base_recall_pct:.1f}%), VesselFP={total_fp_vessel}, WaterFP={total_fp_water}")
    print(f"    >=60m Super-Zoom check: GT={total_gt_60m}, Base1280 TP={base_tp_60m} ({100*base_tp_60m/max(1,total_gt_60m):.1f}%, FP={base_fp_60m}) -> 2xSuperZoom(640->1280,conf=0.15) TP={zoom_tp_60m} ({100*zoom_tp_60m/max(1,total_gt_60m):.1f}%, FP={zoom_fp_60m})")

    def eval_oof_scores(oof_probs, scheme_name):
        res_ops = {}
        for max_loss_pp in (2.0, 1.0, 0.5):
            min_tp_needed = int(math.ceil(((base_recall_pct - max_loss_pp) / 100.0) * n_gt_total - 1e-9))
            tp_scores = np.sort(oof_probs[labels_np == 1])
            thresh = float(tp_scores[max(0, len(tp_scores) - min_tp_needed)]) - 1e-7
            kept = oof_probs >= thresh
            kept_tp = int((kept & (fp_types_np == 0)).sum())
            kept_v = int((kept & (fp_types_np == 1)).sum())
            kept_w = int((kept & (fp_types_np == 2)).sum())
            new_rec = 100.0 * kept_tp / n_gt_total
            res_ops[f"loss_le_{max_loss_pp:.1f}pp"] = {
                "swimmer_recall_pct": round(new_rec, 2),
                "recall_loss_pp": round(base_recall_pct - new_rec, 2),
                "remaining_vessel_fp": kept_v,
                "vessel_fp_removed_pct": round(100.0 * (total_fp_vessel - kept_v) / max(1, total_fp_vessel), 2),
                "remaining_water_fp": kept_w,
                "water_fp_removed_pct": round(100.0 * (total_fp_water - kept_w) / max(1, total_fp_water), 2),
                "total_fp_removed_pct": round(100.0 * ((total_fp_vessel + total_fp_water) - (kept_v + kept_w)) / max(1, total_fp_vessel + total_fp_water), 2),
            }
        pos_s = oof_probs[fp_types_np == 0][:, None]
        all_fp_s = oof_probs[fp_types_np > 0][None, :]
        ves_fp_s = oof_probs[fp_types_np == 1][None, :]
        return {
            "scheme": scheme_name,
            "auroc_swimmer_vs_all_fp": round(100.0 * float((pos_s > all_fp_s).mean() + 0.5 * (pos_s == all_fp_s).mean()), 2),
            "auroc_swimmer_vs_vessel_fp": round(100.0 * float((pos_s > ves_fp_s).mean() + 0.5 * (pos_s == ves_fp_s).mean()), 2),
            "candidate_ece_pct": round(100.0 * compute_ece(oof_probs, labels_np, 10), 2),
            "operating_points": res_ops,
        }

    def train_5fold_context(group_ids, use_patch=True, geom_np=None, seed_base=200):
        folds, g_to_fold = make_balanced_group_folds(group_ids, labels_np, 5)
        oof_probs = np.zeros(len(labels_np), dtype=np.float32)
        labels_gpu = torch.tensor(labels_np.astype(np.float32), device=DEVICE)
        geom_dim = 0 if geom_np is None else geom_np.shape[1]

        for f in range(5):
            tr_m = folds != f
            va_m = folds == f
            tr_idx = torch.tensor(np.nonzero(tr_m)[0], dtype=torch.long, device=DEVICE)
            va_idx = torch.tensor(np.nonzero(va_m)[0], dtype=torch.long, device=DEVICE)

            if geom_dim > 0:
                gm = geom_np[tr_m].mean(axis=0, keepdims=True)
                gs = np.maximum(geom_np[tr_m].std(axis=0, keepdims=True), 1e-4)
                geom_g = torch.tensor((geom_np - gm) / gs, dtype=torch.float32, device=DEVICE)
            else:
                geom_g = None

            if use_patch:
                pm = patches_gpu[tr_idx].mean(dim=(0, 2, 3), keepdim=True)
                ps = patches_gpu[tr_idx].std(dim=(0, 2, 3), keepdim=True).clamp_min(1e-4)
                p_norm = (patches_gpu - pm) / ps
            else:
                p_norm = None

            torch.manual_seed(seed_base + f)
            M = 32
            model = FusedContextRelationalEnsemble(members=M, use_patch=use_patch, geom_dim=geom_dim).to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=2e-2)
            epochs = 60
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

            for ep in range(epochs):
                model.train()
                perm = tr_idx[torch.randperm(len(tr_idx), device=DEVICE)]
                for rows in perm.split(512):
                    B = rows.shape[0]
                    if use_patch:
                        xp_rep = p_norm[rows].repeat(1, M, 1, 1)
                        xp_flp = torch.flip(xp_rep, dims=(3,))
                        m_flp = (torch.arange(M, device=DEVICE) % 2 == (ep % 2)).repeat_interleave(6).view(1, M * 6, 1, 1)
                        xp_in = torch.where(m_flp, xp_flp, xp_rep) + 0.03 * torch.randn_like(xp_rep)
                    else:
                        xp_in = None
                    xg_in = geom_g[rows] if geom_dim > 0 else None
                    yb = labels_gpu[rows].unsqueeze(1).expand(B, M)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss = F.binary_cross_entropy_with_logits(model(xp_in, xg_in), yb)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                sched.step()

            model.eval()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                xg_v = geom_g[va_idx] if geom_dim > 0 else None
                if use_patch:
                    xv = p_norm[va_idx]
                    pv = 0.5 * (torch.sigmoid(model(xv, xg_v).float()) + torch.sigmoid(model(torch.flip(xv, dims=(3,)), xg_v).float()))
                else:
                    pv = torch.sigmoid(model(None, xg_v).float())
                oof_probs[va_m] = pv.mean(dim=1).cpu().numpy()

        return oof_probs, g_to_fold

    geom_pred = np.concatenate([self_feats_np, rel_pred_np], axis=1)
    geom_gt = np.concatenate([self_feats_np, rel_gt_np], axis=1)

    oof_img_vis, _ = train_5fold_context(img_idx_np, use_patch=True, geom_np=self_feats_np, seed_base=200)
    oof_img_geom, _ = train_5fold_context(img_idx_np, use_patch=False, geom_np=geom_pred, seed_base=300)
    oof_img_fused, img_fold_map = train_5fold_context(img_idx_np, use_patch=True, geom_np=geom_pred, seed_base=400)
    oof_img_oracle, _ = train_5fold_context(img_idx_np, use_patch=True, geom_np=geom_gt, seed_base=500)
    oof_src_fused, _ = train_5fold_context(src_idx_np, use_patch=True, geom_np=geom_pred, seed_base=600)

    # Altitude-conditioned P_d(h) & ECE
    known_m = gt_arr[:, 2] >= 0.0
    gt_known = gt_arr[known_m]
    gt_alts = gt_known[:, 2]
    gt_base_det = gt_known[:, 5]

    min_tp_2pp = int(math.ceil(((base_recall_pct - 2.0) / 100.0) * n_gt_total - 1e-9))
    tp_s_sorted = np.sort(oof_img_fused[labels_np == 1])
    thr_2pp = float(tp_s_sorted[max(0, len(tp_s_sorted) - min_tp_2pp)]) - 1e-7
    gt_post_det = np.array([1.0 if (int(cid) >= 0 and oof_img_fused[int(cid)] >= thr_2pp) else 0.0 for cid in gt_known[:, 6]], dtype=np.float32)

    gt_folds = np.array([img_fold_map.get(int(iid), int(iid) % 5) for iid in gt_known[:, 0]], dtype=np.int64)
    oof_pd_base = np.zeros(len(gt_known), dtype=np.float32)
    oof_pd_post = np.zeros(len(gt_known), dtype=np.float32)

    for tgt_arr, out_oof in [(gt_base_det, oof_pd_base), (gt_post_det, oof_pd_post)]:
        for f in range(5):
            tr_m, va_m = gt_folds != f, gt_folds == f
            h_tr = torch.tensor(gt_alts[tr_m] / 100.0, dtype=torch.float32, device=DEVICE).unsqueeze(1)
            y_tr = torch.tensor(tgt_arr[tr_m], dtype=torch.float32, device=DEVICE).unsqueeze(1)
            h_va = torch.tensor(gt_alts[va_m] / 100.0, dtype=torch.float32, device=DEVICE).unsqueeze(1)
            b0 = nn.Parameter(torch.tensor([1.0], device=DEVICE))
            w1 = nn.Parameter(torch.tensor([0.5], device=DEVICE))
            w2 = nn.Parameter(torch.tensor([0.5], device=DEVICE))
            opt_h = torch.optim.Adam([b0, w1, w2], lr=0.05)
            for _ in range(250):
                lh = b0 - F.softplus(w1) * h_tr - F.softplus(w2) * (F.relu(h_tr - 0.35) ** 2)
                loss_h = F.binary_cross_entropy_with_logits(lh, y_tr) + 1e-3 * (w1.pow(2) + w2.pow(2)).sum()
                opt_h.zero_grad()
                loss_h.backward()
                opt_h.step()
            with torch.inference_mode():
                lva = b0 - F.softplus(w1) * h_va - F.softplus(w2) * (F.relu(h_va - 0.35) ** 2)
                out_oof[va_m] = torch.sigmoid(lva).squeeze(1).cpu().numpy()

    alt_bands = {}
    for bname, ha, hb in [("lt_20m", 0.0, 20.0), ("20_to_40m", 20.0, 40.0), ("40_to_60m", 40.0, 60.0), ("ge_60m", 60.0, 500.0)]:
        bm = (gt_alts >= ha) & (gt_alts < hb)
        if bm.sum() > 0:
            alt_bands[bname] = {
                "n_swimmers": int(bm.sum()),
                "empirical_pd_before_pct": round(100.0 * float(gt_base_det[bm].mean()), 2),
                "predicted_pd_before_pct": round(100.0 * float(oof_pd_base[bm].mean()), 2),
                "empirical_pd_after_filter_pct": round(100.0 * float(gt_post_det[bm].mean()), 2),
                "predicted_pd_after_filter_pct": round(100.0 * float(oof_pd_post[bm].mean()), 2),
            }

    res_img_fused = eval_oof_scores(oof_img_fused, "5fold_image_grouped_patch_cnn_plus_pred_boat_geom")
    res_src_fused = eval_oof_scores(oof_src_fused, "5fold_video_source_grouped_patch_cnn_plus_pred_boat_geom")
    elapsed = time.time() - t0
    print(f"  [EXP 2 Done in {elapsed:.1f}s]")
    print(f"    5-Fold Image-Grouped (Recall loss <=2%p): VesselFP removed={res_img_fused['operating_points']['loss_le_2.0pp']['vessel_fp_removed_pct']}%, WaterFP removed={res_img_fused['operating_points']['loss_le_2.0pp']['water_fp_removed_pct']}%")
    print(f"    5-Fold Source-Grouped (Recall loss <=2%p): VesselFP removed={res_src_fused['operating_points']['loss_le_2.0pp']['vessel_fp_removed_pct']}%, WaterFP removed={res_src_fused['operating_points']['loss_le_2.0pp']['water_fp_removed_pct']}%")

    return {
        "dataset_summary": {
            "num_images": 120,
            "num_unique_video_sources": len(unique_sources),
            "total_gt_swimmers": n_gt_total,
            "baseline_tp": total_tp,
            "baseline_recall_pct": round(base_recall_pct, 2),
            "baseline_fp_vessel": total_fp_vessel,
            "baseline_fp_water": total_fp_water,
            "high_altitude_ge60m_audit": {
                "gt_swimmers": total_gt_60m,
                "baseline_1280_tp": base_tp_60m,
                "baseline_1280_recall_pct": round(100.0 * base_tp_60m / max(1, total_gt_60m), 2),
                "baseline_1280_fp": base_fp_60m,
                "superzoom_640to1280_conf015_tp": zoom_tp_60m,
                "superzoom_640to1280_conf015_recall_pct": round(100.0 * zoom_tp_60m / max(1, total_gt_60m), 2),
                "superzoom_640to1280_conf015_fp": zoom_fp_60m,
            },
        },
        "throughput_4k_real_yolo11m_bf16": bench_results,
        "context_separation_5fold": {
            "raw_yolo11m_conf": eval_oof_scores(confs_np, "raw_yolo11m_conf"),
            "image_grouped_visual_patch_only": eval_oof_scores(oof_img_vis, "5fold_image_grouped_visual_patch_only"),
            "image_grouped_pred_boat_geom_only": eval_oof_scores(oof_img_geom, "5fold_image_grouped_pred_boat_geom_only"),
            "image_grouped_fused_pred_boat": res_img_fused,
            "image_grouped_fused_oracle_gt_boat": eval_oof_scores(oof_img_oracle, "5fold_image_grouped_fused_oracle_gt_boat"),
            "video_source_grouped_fused_pred_boat": res_src_fused,
        },
        "altitude_detection_curve_pd_h": {
            "n_gt_swimmers_with_known_altitude": int(len(gt_known)),
            "ece_before_filter_pct": round(100.0 * compute_ece(oof_pd_base, gt_base_det, 8), 2),
            "brier_before_filter": round(float(np.mean((oof_pd_base - gt_base_det) ** 2)), 4),
            "ece_after_filter_pct": round(100.0 * compute_ece(oof_pd_post, gt_post_det, 8), 2),
            "brier_after_filter": round(float(np.mean((oof_pd_post - gt_post_det) ** 2)), 4),
            "altitude_bands": alt_bands,
        },
        "elapsed_sec": round(elapsed, 2),
    }


# ============================================================================
# EXPERIMENT 3: FUELCAST CROSS-SHIP GENERALIZATION & HULLCARBON-ROI AUDIT
# ============================================================================

def engineer_marine_physics_features(X_raw, ref_medians=None):
    X = X_raw.copy()
    if ref_medians is None:
        ref_medians = np.nanmedian(X, axis=0)
        ref_medians = np.where(np.isfinite(ref_medians), ref_medians, 0.0)
    inds = np.where(~np.isfinite(X))
    X[inds] = np.take(ref_medians, inds[1])

    sog = np.clip(X[:, 0], 0.1, 30.0)
    bearing_rad = np.radians(X[:, 1])
    depth = np.clip(X[:, 2], 2.5, 5000.0)
    wind_spd = np.clip(X[:, 3], 0.0, 60.0)
    wind_gust = np.clip(X[:, 4], 0.0, 80.0)
    wind_dir = np.radians(X[:, 5])
    wave_h = np.clip(X[:, 6], 0.0, 20.0)
    wave_dir = np.radians(X[:, 7])
    wave_p = np.clip(X[:, 8], 1.0, 30.0)
    swell_h = np.clip(X[:, 9], 0.0, 20.0)
    swell_dir = np.radians(X[:, 10])
    swell_p = np.clip(X[:, 11], 1.0, 30.0)
    ww_h = np.clip(X[:, 12], 0.0, 20.0)
    ww_dir = np.radians(X[:, 13])
    ww_p = np.clip(X[:, 14], 1.0, 30.0)
    curr_vel = np.clip(X[:, 15], 0.0, 10.0)
    curr_dir = np.radians(X[:, 16])
    temp2m, press, humid = X[:, 17], X[:, 18], X[:, 19]

    rel_wind_cos, rel_wind_sin = np.cos(wind_dir - bearing_rad), np.sin(wind_dir - bearing_rad)
    rel_wave_cos, rel_wave_sin = np.cos(wave_dir - bearing_rad), np.sin(wave_dir - bearing_rad)
    rel_swell_cos = np.cos(swell_dir - bearing_rad)
    rel_ww_cos = np.cos(ww_dir - bearing_rad)
    rel_curr_cos, rel_curr_sin = np.cos(curr_dir - bearing_rad), np.sin(curr_dir - bearing_rad)

    g = 9.81
    froude_depth = (sog * 0.514444) / np.sqrt(g * depth)
    wave_steep = wave_h / (g * (wave_p ** 2) + 1e-3)
    swell_steep = swell_h / (g * (swell_p ** 2) + 1e-3)

    env_feats = np.column_stack([
        sog / 10.0, (sog / 10.0) ** 2, (sog / 10.0) ** 3,
        curr_vel * rel_curr_cos, curr_vel * rel_curr_sin,
        wind_spd * rel_wind_cos, wind_spd * rel_wind_sin, (wind_spd ** 2) * rel_wind_cos / 100.0, wind_gust / 20.0,
        wave_h, (wave_h ** 2) * rel_wave_cos, wave_h * rel_wave_sin, wave_steep * 100.0,
        swell_h, (swell_h ** 2) * rel_swell_cos, swell_steep * 100.0,
        ww_h, (ww_h ** 2) * rel_ww_cos, ww_p / 10.0,
        froude_depth, 1.0 / np.sqrt(depth),
        temp2m / 25.0, (press - 1013.0) / 20.0, humid / 100.0,
    ]).astype(np.float32)
    return sog.astype(np.float32), env_feats, ref_medians


class Fused32PhysicsResidualNet(nn.Module):
    def __init__(self, members=32, env_dim=24, hidden=320):
        super().__init__()
        self.members = members
        self.alpha_phys = nn.Parameter(torch.tensor([[0.0, -2.0, -2.5, -3.5]]).repeat(members, 1))
        self.w1 = nn.Parameter(torch.randn(members, env_dim, hidden) / math.sqrt(env_dim))
        self.b1 = nn.Parameter(torch.zeros(members, 1, hidden))
        self.w2 = nn.Parameter(torch.randn(members, hidden, hidden) / math.sqrt(hidden))
        self.b2 = nn.Parameter(torch.zeros(members, 1, hidden))
        self.w3 = nn.Parameter(torch.randn(members, hidden, hidden) / math.sqrt(hidden))
        self.b3 = nn.Parameter(torch.zeros(members, 1, hidden))
        self.w4 = nn.Parameter(torch.randn(members, hidden, 1) * 0.02)
        self.b4 = nn.Parameter(torch.zeros(members, 1, 1))
        self.drop = nn.Dropout(0.10)

    def phys_prior(self, v):
        c = F.softplus(self.alpha_phys)
        vb = torch.stack([torch.ones_like(v), v, v ** 2, v ** 3], dim=1)
        return vb @ c.t()

    def env_residual(self, x_env):
        z = x_env.unsqueeze(0).expand(self.members, -1, -1) if x_env.dim() == 2 else x_env
        h1 = F.silu(torch.bmm(z, self.w1) + self.b1)
        h2 = F.silu(torch.bmm(self.drop(h1), self.w2) + self.b2) + h1
        h3 = F.silu(torch.bmm(self.drop(h2), self.w3) + self.b3) + h2
        return (torch.bmm(h3, self.w4) + self.b4).squeeze(-1).permute(1, 0)

    def forward(self, v, x_env):
        return F.relu(self.phys_prior(v) + self.env_residual(x_env)) + 1e-4


def fit_nonneg_cubic_l1_gpu(v_cal_np, y_cal_np, ridge=1e-3):
    v = torch.tensor(v_cal_np / 10.0, dtype=torch.float32, device=DEVICE)
    y = torch.tensor(y_cal_np, dtype=torch.float32, device=DEVICE)
    y_sc = float(y.mean().item())
    yn = y / max(y_sc, 1e-6)
    alpha = nn.Parameter(torch.tensor([0.2, -2.0, -0.5, -0.5], device=DEVICE))
    opt = torch.optim.Adam([alpha], lr=0.05)
    Xp = torch.stack([torch.ones_like(v), v, v ** 2, v ** 3], dim=1)
    for _ in range(600):
        c = F.softplus(alpha)
        loss = (Xp @ c - yn).abs().mean() + ridge * (c[1] ** 2 + c[2] ** 2 + 2.0 * (c[3] ** 2))
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.inference_mode():
        return (F.softplus(alpha) * y_sc).cpu().numpy()


def eval_nonneg_cubic(c_final, v_np):
    vs = v_np / 10.0
    return c_final[0] + c_final[1] * vs + c_final[2] * (vs ** 2) + c_final[3] * (vs ** 3)


def run_fuelcast_experiment():
    t0 = time.time()
    print("\n=== [EXP 3] FuelCast Cross-Ship 32-Member Physics-Residual Ensemble & HullCarbon-ROI Audit ===")
    f_npz = np.load(DATA_DIR / "fuelcast_data.npz")
    f_meta = json.loads((DATA_DIR / "fuelcast_meta.json").read_text())
    ship_names = f_meta["ship_names"]

    ships_raw = [{
        "name": name,
        "X": f_npz[f"X_{i}"],
        "y": f_npz[f"y_{i}"],
        "raw_index": f_npz[f"raw_index_{i}"],
        "draft_mean": f_npz[f"draft_mean_{i}"],
        "draft_trim": f_npz[f"draft_trim_{i}"],
        "aux_ratio": f_npz[f"aux_ratio_{i}"],
    } for i, name in enumerate(ship_names)]

    # PART 3A: Cross-Ship Generalization (First 5% calibration on unseen ship)
    cross_ship_results = {}
    for target_idx, target in enumerate(ships_raw):
        tname = target["name"]
        y_t = target["y"]
        cal = max(50, int(len(y_t) * 0.05))
        sog_t_cal = np.clip(target["X"][:cal, 0], 0.1, 30.0)
        sog_t_tst = np.clip(target["X"][cal:, 0], 0.1, 30.0)

        c_nonneg = fit_nonneg_cubic_l1_gpu(sog_t_cal, y_t[:cal], ridge=2e-3)
        pred_nonneg = eval_nonneg_cubic(c_nonneg, sog_t_tst)
        wape_nonneg = float(100.0 * np.abs(pred_nonneg - y_t[cal:]).sum() / y_t[cal:].sum())

        other_X_list, other_v_list, other_delta_list = [], [], []
        raw_other_all = np.concatenate([s["X"] for j, s in enumerate(ships_raw) if j != target_idx], axis=0)
        _, _, ref_med = engineer_marine_physics_features(raw_other_all, None)

        for j, s in enumerate(ships_raw):
            if j == target_idx:
                continue
            vj, envj, _ = engineer_marine_physics_features(s["X"], ref_med)
            cj = fit_nonneg_cubic_l1_gpu(vj, s["y"], ridge=1e-3)
            base_j = np.maximum(eval_nonneg_cubic(cj, vj), 1e-4)
            other_v_list.append(vj / 10.0)
            other_X_list.append(envj)
            other_delta_list.append(np.clip((s["y"] / base_j) - 1.0, -0.45, 0.80))

        X_tr_np = np.concatenate(other_X_list, axis=0)
        d_tr_np = np.concatenate(other_delta_list, axis=0)
        env_only_tr = X_tr_np[:, 3:]
        em = env_only_tr.mean(axis=0, keepdims=True)
        es = np.maximum(env_only_tr.std(axis=0, keepdims=True), 1e-4)
        env_tr_gpu = torch.tensor((env_only_tr - em) / es, dtype=torch.float32, device=DEVICE)
        d_tr_gpu = torch.tensor(d_tr_np, dtype=torch.float32, device=DEVICE)

        torch.manual_seed(700 + target_idx)
        M = 32
        env_net = Fused32PhysicsResidualNet(members=M, env_dim=env_only_tr.shape[1], hidden=384).to(DEVICE)
        opt = torch.optim.AdamW(env_net.parameters(), lr=1.5e-3, weight_decay=2e-2)
        epochs = 45
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

        for _ in range(epochs):
            env_net.train()
            perm = torch.randperm(len(env_tr_gpu), device=DEVICE)
            for rows in perm.split(16384):
                B = rows.shape[0]
                xb = env_tr_gpu[rows].unsqueeze(0).expand(M, B, -1)
                xb = xb + 0.03 * torch.randn_like(xb)
                yb = d_tr_gpu[rows].unsqueeze(1).expand(B, M)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred_d = 0.5 * torch.tanh(env_net.env_residual(xb))
                    loss = F.l1_loss(pred_d, yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sched.step()

        _, env_t_cal_full, cal_med = engineer_marine_physics_features(target["X"][:cal], ref_med)
        _, env_t_tst_full, _ = engineer_marine_physics_features(target["X"][cal:], cal_med)
        env_cal_g = torch.tensor((env_t_cal_full[:, 3:] - em) / es, dtype=torch.float32, device=DEVICE)
        env_tst_g = torch.tensor((env_t_tst_full[:, 3:] - em) / es, dtype=torch.float32, device=DEVICE)

        env_net.eval()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            delta_cal = (0.5 * torch.tanh(env_net.env_residual(env_cal_g).float())).mean(dim=1).cpu().numpy()
            delta_tst = (0.5 * torch.tanh(env_net.env_residual(env_tst_g).float())).mean(dim=1).cpu().numpy()

        v_c = torch.tensor(sog_t_cal / 10.0, dtype=torch.float32, device=DEVICE)
        y_c = torch.tensor(y_t[:cal], dtype=torch.float32, device=DEVICE)
        d_c = torch.tensor(delta_cal, dtype=torch.float32, device=DEVICE)
        y_sc = float(y_c.mean().item())
        alpha_a = nn.Parameter(torch.tensor([0.2, -2.0, -0.5, -0.5], device=DEVICE))
        gamma_r = nn.Parameter(torch.tensor([0.0], device=DEVICE))
        opt_a = torch.optim.Adam([alpha_a, gamma_r], lr=0.04)
        Xp_c = torch.stack([torch.ones_like(v_c), v_c, v_c ** 2, v_c ** 3], dim=1)
        for _ in range(600):
            cv = F.softplus(alpha_a)
            gm = 1.5 * torch.sigmoid(gamma_r)
            pc = (Xp_c @ cv) * (1.0 + gm * d_c)
            la = (pc - (y_c / y_sc)).abs().mean() + 2e-3 * (cv[1]**2 + cv[2]**2 + 2.0 * cv[3]**2) + 5e-3 * ((gm - 0.5) ** 2)
            opt_a.zero_grad()
            la.backward()
            opt_a.step()
        with torch.inference_mode():
            c_ad = (F.softplus(alpha_a) * y_sc).cpu().numpy()
            gamma_ad = float((1.5 * torch.sigmoid(gamma_r)).item())

        pred_ens = np.maximum(eval_nonneg_cubic(c_ad, sog_t_tst) * (1.0 + gamma_ad * delta_tst), 1e-4)
        wape_ens = float(100.0 * np.abs(pred_ens - y_t[cal:]).sum() / y_t[cal:].sum())

        # Direct 32-member full cross-ship neural net (without vessel-specific cubic re-anchoring, only 5% scalar calibration)
        fx_m = X_tr_np.mean(axis=0, keepdims=True)
        fx_s = np.maximum(X_tr_np.std(axis=0, keepdims=True), 1e-4)
        fx_tr_g = torch.tensor((X_tr_np - fx_m) / fx_s, dtype=torch.float32, device=DEVICE)
        fv_tr_g = torch.tensor(np.concatenate(other_v_list, axis=0), dtype=torch.float32, device=DEVICE)
        fy_tr_g = torch.tensor(np.concatenate([s["y"] / s["y"].mean() for j, s in enumerate(ships_raw) if j != target_idx], axis=0), dtype=torch.float32, device=DEVICE)
        dir_net = Fused32PhysicsResidualNet(members=M, env_dim=X_tr_np.shape[1], hidden=320).to(DEVICE)
        opt_d = torch.optim.AdamW(dir_net.parameters(), lr=1.5e-3, weight_decay=2e-2)
        for _ in range(35):
            dir_net.train()
            perm = torch.randperm(len(fx_tr_g), device=DEVICE)
            for rows in perm.split(16384):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    ld = F.l1_loss(dir_net(fv_tr_g[rows], fx_tr_g[rows]), fy_tr_g[rows].unsqueeze(1).expand(-1, M))
                opt_d.zero_grad(set_to_none=True)
                ld.backward()
                opt_d.step()
        dir_net.eval()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            p_dc = dir_net(torch.tensor(sog_t_cal / 10.0, device=DEVICE), torch.tensor((env_t_cal_full - fx_m) / fx_s, dtype=torch.float32, device=DEVICE)).float().mean(dim=1).cpu().numpy()
            p_dt = dir_net(torch.tensor(sog_t_tst / 10.0, device=DEVICE), torch.tensor((env_t_tst_full - fx_m) / fx_s, dtype=torch.float32, device=DEVICE)).float().mean(dim=1).cpu().numpy()
        sc_rat = float(np.median(y_t[:cal] / np.maximum(p_dc, 1e-4)))
        wape_dir = float(100.0 * np.abs(p_dt * sc_rat - y_t[cal:]).sum() / y_t[cal:].sum())

        b_info = f_meta["baselines"][tname]
        cross_ship_results[tname] = {
            "n_sailing": b_info["n_sailing"],
            "cal_5pct_rows": cal,
            "cal_sog_min_max": [round(float(sog_t_cal.min()), 2), round(float(sog_t_cal.max()), 2)],
            "test_sog_min_max": [round(float(sog_t_tst.min()), 2), round(float(sog_t_tst.max()), 2)],
            "baseline_same_ship_gbdt_wape_pct": b_info["same_ship_last30_gbdt_wape"],
            "baseline_cross_ship_gbdt_5pct_mean_wape_pct": b_info["cross_ship_5pct_gbdt_wape"],
            "baseline_unconstrained_ols_cubic_5pct_wape_pct": b_info["ols_cubic_5pct_wape"],
            "nonneg_physics_prior_only_5pct_wape_pct": round(wape_nonneg, 2),
            "gpu_32ens_direct_cross_ship_5pct_scale_wape_pct": round(wape_dir, 2),
            "gpu_32ens_physics_residual_5pct_adapter_wape_pct": round(wape_ens, 2),
            "learned_weather_gain_gamma": round(gamma_ad, 3),
            "nonneg_phys_coeffs_v10": [round(float(x), 4) for x in c_ad],
        }
        print(f"    Cross-Ship [{tname}]: GBDT={b_info['cross_ship_5pct_gbdt_wape']}% | OLS-Cubic={b_info['ols_cubic_5pct_wape']}% -> NonNeg-Phys={wape_nonneg:.2f}% -> GPU-32Ens-PhysRes={wape_ens:.2f}%")

    # PART 3B: HullCarbon-ROI Biofouling Inverse Estimation Audit (10-Fold Chronological Blocked OOF)
    biofouling_results = {}
    for s_idx, ship in enumerate(ships_raw):
        sname = ship["name"]
        y_all = ship["y"]
        N_s = len(y_all)
        v_all, env_all, _ = engineer_marine_physics_features(ship["X"], None)
        decile_edges = np.linspace(0, N_s, 11, dtype=int)
        oof_pred = np.zeros(N_s, dtype=np.float32)

        for d_idx in range(10):
            va_a, va_b = decile_edges[d_idx], decile_edges[d_idx + 1]
            va_m = np.zeros(N_s, dtype=bool)
            va_m[va_a:va_b] = True
            tr_m = ~va_m

            xm = env_all[tr_m].mean(axis=0, keepdims=True)
            xs = np.maximum(env_all[tr_m].std(axis=0, keepdims=True), 1e-4)
            y_sc = float(y_all[tr_m].mean())

            x_tr_g = torch.tensor((env_all[tr_m] - xm) / xs, dtype=torch.float32, device=DEVICE)
            v_tr_g = torch.tensor(v_all[tr_m] / 10.0, dtype=torch.float32, device=DEVICE)
            y_tr_g = torch.tensor(y_all[tr_m] / y_sc, dtype=torch.float32, device=DEVICE)
            x_va_g = torch.tensor((env_all[va_m] - xm) / xs, dtype=torch.float32, device=DEVICE)
            v_va_g = torch.tensor(v_all[va_m] / 10.0, dtype=torch.float32, device=DEVICE)

            torch.manual_seed(900 + s_idx * 20 + d_idx)
            M = 32
            net_b = Fused32PhysicsResidualNet(members=M, env_dim=env_all.shape[1], hidden=320).to(DEVICE)
            opt_b = torch.optim.AdamW(net_b.parameters(), lr=1.8e-3, weight_decay=2e-2)
            epochs_b = 45
            sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=epochs_b, eta_min=5e-5)
            b_sz = min(16384, len(x_tr_g))

            for _ in range(epochs_b):
                net_b.train()
                perm = torch.randperm(len(x_tr_g), device=DEVICE)
                for rows in perm.split(b_sz):
                    B = rows.shape[0]
                    xb = x_tr_g[rows].unsqueeze(0).expand(M, B, -1)
                    xb = xb + 0.02 * torch.randn_like(xb)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        lb = F.l1_loss(net_b(v_tr_g[rows], xb), y_tr_g[rows].unsqueeze(1).expand(B, M))
                    opt_b.zero_grad(set_to_none=True)
                    lb.backward()
                    opt_b.step()
                sched_b.step()

            net_b.eval()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                p_va = net_b(v_va_g, x_va_g).float().mean(dim=1).cpu().numpy() * y_sc
            oof_pred[va_m] = np.maximum(p_va, 1e-4)

        ratio_all = y_all / oof_pred
        oof_wape = float(100.0 * np.abs(oof_pred - y_all).sum() / y_all.sum())

        dec_meds, dec_means, dec_drafts, dec_aux = [], [], [], []
        for d_idx in range(10):
            a, b = decile_edges[d_idx], decile_edges[d_idx + 1]
            seg = ratio_all[a:b]
            dec_meds.append(round(float(np.median(seg)), 4))
            dec_means.append(round(float(np.mean(seg)), 4))
            dm = ship["draft_mean"][a:b]
            dec_drafts.append(round(float(np.nanmean(dm)), 3) if np.isfinite(dm).any() else None)
            ax = ship["aux_ratio"][a:b]
            dec_aux.append(round(100.0 * float(np.nanmean(ax)), 2) if np.isfinite(ax).any() else None)

        rho_sample = spearman_rho(np.arange(N_s, dtype=np.float64), ratio_all)
        rho_decile = spearman_rho(np.arange(1, 11, dtype=np.float64), np.array(dec_meds))
        drift_pct = round(100.0 * (dec_meds[-1] - dec_meds[0]), 2)

        max_drop_pct = 0.0
        for i in range(10):
            for j in range(i + 1, 10):
                max_drop_pct = max(max_drop_pct, 100.0 * (dec_meds[i] - dec_meds[j]))

        rho_draft = spearman_rho(ship["draft_mean"], ratio_all) if np.isfinite(ship["draft_mean"]).any() else None
        rho_trim = spearman_rho(ship["draft_trim"], ratio_all) if np.isfinite(ship["draft_trim"]).any() else None
        rho_aux = spearman_rho(ship["aux_ratio"], ratio_all) if np.isfinite(ship["aux_ratio"]).any() else None

        biofouling_results[sname] = {
            "oof_weather_physics_wape_pct": round(oof_wape, 2),
            "decile_median_ratios_D1_to_D10": dec_meds,
            "decile_mean_ratios_D1_to_D10": dec_means,
            "decile_mean_draft_m": dec_drafts,
            "decile_aux_fuel_share_pct": dec_aux,
            "spearman_rho_sample_level": round(rho_sample, 4),
            "spearman_rho_decile_level": round(rho_decile, 4),
            "net_drift_D10_minus_D1_pct": drift_pct,
            "max_spontaneous_drop_pct": round(max_drop_pct, 2),
            "is_monotonic_increasing": bool(all(dec_meds[k] <= dec_meds[k + 1] for k in range(9))),
            "confounder_spearman_rho_draft_mean": round(rho_draft, 4) if rho_draft is not None and np.isfinite(rho_draft) else None,
            "confounder_spearman_rho_draft_trim": round(rho_trim, 4) if rho_trim is not None and np.isfinite(rho_trim) else None,
            "confounder_spearman_rho_aux_fuel_share": round(rho_aux, 4) if rho_aux is not None and np.isfinite(rho_aux) else None,
            "schema_gaps": f_meta["schema_audit"][sname],
        }
        print(f"    HullCarbon [{sname}]: OOF-WAPE={oof_wape:.2f}% | rho(sample)={rho_sample:+.3f}, rho(decile)={rho_decile:+.3f} | D10-D1={drift_pct:+.2f}% | MaxDrop=-{max_drop_pct:.2f}% | rho(Draft)={None if rho_draft is None else round(rho_draft,3)} | rho(Aux)={None if rho_aux is None else round(rho_aux,3)}")

    elapsed = time.time() - t0
    print(f"  [EXP 3 Done in {elapsed:.1f}s]")
    return {
        "cross_ship_generalization": cross_ship_results,
        "hullcarbon_biofouling_audit": biofouling_results,
        "elapsed_sec": round(elapsed, 2),
    }


def main():
    t_start = time.time()
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"Running on isolated GPU: {gpu_name} ({vram_gb:.1f} GiB VRAM), PyTorch {torch.__version__}")

    exp1 = run_dark_ships_experiment()
    (OUT / "exp1_dark_ships.json").write_text(json.dumps(exp1, indent=2))
    torch.cuda.empty_cache()

    exp2 = run_seadrones_experiment()
    (OUT / "exp2_seadrones.json").write_text(json.dumps(exp2, indent=2))
    torch.cuda.empty_cache()

    exp3 = run_fuelcast_experiment()
    (OUT / "exp3_fuelcast.json").write_text(json.dumps(exp3, indent=2))
    torch.cuda.empty_cache()

    summary = {
        "gpu_device": gpu_name,
        "vram_gib": round(vram_gb, 2),
        "pytorch_version": torch.__version__,
        "total_elapsed_sec": round(time.time() - t_start, 2),
        "exp1_dark_ships": exp1,
        "exp2_seadrones": exp2,
        "exp3_fuelcast": exp3,
    }
    (OUT / "all_gpu_results.json").write_text(json.dumps(summary, indent=2))
    print(f"\nALL 3 GPU EXPERIMENTS COMPLETED SUCCESSFULLY in {summary['total_elapsed_sec']:.1f}s!")


if __name__ == "__main__":
    main()
