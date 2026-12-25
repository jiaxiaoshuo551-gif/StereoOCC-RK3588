"""为量程内的条件分布提供辅助监督，保留原模型的 65 桶交叉熵。"""
import torch
from torch.nn import functional as F

from occ.joint_b import DEPTH_BINS, DEPTH_STEP_M


def auxiliary(logits, z, trusted, kind, beta_bins=1.0):
    # 量程外仅参与原有 CE。先清理无效值，防止掩码外的 NaN 进入梯度。
    gt = z[:, ::4, ::4].float()
    valid = trusted[:, ::4, ::4].bool() & gt.isfinite() & (gt > 0) & (gt < DEPTH_BINS * DEPTH_STEP_M)
    gt_bins = torch.where(valid, gt, 0.) / DEPTH_STEP_M
    p = logits[:, :DEPTH_BINS].float().softmax(1)
    k = torch.arange(DEPTH_BINS, device=logits.device, dtype=torch.float32)[None, :, None, None]
    if kind == "smooth":
        # 以桶为长度单位，直接回归米制真值，beta=1 桶对应 3 cm。
        mean = (p * (k + .5)).sum(1)
        cost = F.smooth_l1_loss(mean, gt_bins, beta=beta_bins, reduction="none")
    elif kind in ("cdf1", "cdf2"):
        # 线性两桶目标的 CDF 在边界 i 的值等于 clamp(i+1-连续桶坐标,0,1)。
        # 最后一项恒为 1，不计入。对 63 个边界求和，然后只对有效射线取平均。
        target = (k[:, :-1] + 1.5 - gt_bins[:, None]).clamp(0, 1)
        diff = p[:, :-1].cumsum(1) - target
        cost = (diff.abs() if kind == "cdf1" else diff.square()).sum(1)
    else:
        raise ValueError(kind)
    return (cost * valid).sum() / valid.sum().clamp_min(1)
