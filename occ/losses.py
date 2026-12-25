"""深度分类与已观测体素分类；unknown=255 始终不参与监督。"""
import torch
from torch import nn
from torch.nn import functional as F

from .bins import DepthBins


# 空有效掩码用张量分母处理，保留零梯度，不把未知区域强行标成自由空间。
def weighted_ce(logits, target, weights, ignore):
    raw = F.cross_entropy(logits.float(), target, ignore_index=ignore, reduction="none")
    valid = target != ignore
    pixel_weight = weights[target.masked_fill(~valid, 0)] * valid
    numerator = (raw * pixel_weight).sum()
    denominator = pixel_weight.sum()
    return numerator / denominator.clamp_min(1), numerator.detach(), denominator.detach()


# 类别权重、远近权重、两项任务权重均由 YAML 指定。
class OccLoss(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.bins = DepthBins(config)
        self.cfg = config["loss"]
        self.register_buffer("voxel_weights", torch.tensor(self.cfg["class_weights"]))
        finite = torch.full_like(self.bins.centers, self.cfg["far_weight"])
        for maximum, weight in reversed(self.cfg["depth_distance_weights"]):
            finite = torch.where(self.bins.centers < maximum, weight, finite)
        self.register_buffer("depth_weights", torch.cat((torch.tensor([self.cfg["near_weight"]]), finite,
                                                         torch.tensor([self.cfg["far_weight"]]))))

    # 深度 target [B,45,80]；体素 target [B,100,100,32]。
    def forward(self, output, batch):
        target = self.bins.encode(batch["depth_z"], batch["depth_trusted"])
        depth, depth_num, depth_den = weighted_ce(output["depth_logits"], target, self.depth_weights,
                                                 self.bins.ignore_index)
        voxel, voxel_num, voxel_den = weighted_ce(output["voxel_logits"], batch["voxel_target"],
                                                 self.voxel_weights, self.cfg["ignore_index"])
        total = self.cfg["depth_weight"] * depth + self.cfg["voxel_weight"] * voxel
        return total, {"depth_loss": depth.detach(), "voxel_loss": voxel.detach(),
                       "depth_num": depth_num, "depth_den": depth_den,
                       "voxel_num": voxel_num, "voxel_den": voxel_den}
