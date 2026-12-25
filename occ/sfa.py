"""在已校正的双目特征上做单尺度 SFA。"""
import torch
from torch import nn
from torch.nn import functional as F


# 网格坐标采用与双目代价体相同的 1/4 采样中心。
def sample_grid(u, v):
    return torch.stack((2 * u / 159 - 1, 2 * v / 89 - 1), -1).float()[None, None]


def sample_feature(feature, grid):
    return F.grid_sample(feature.float(), grid.expand(len(feature), -1, -1, -1),
                         align_corners=True, padding_mode="border").squeeze(2)


def blend(left, right, valid_right):
    # 保留左图特征。负相似度和右图越界时不引入右图。
    left_norm = left.square().sum(1).clamp_min(1e-12).rsqrt()
    right_norm = right.square().sum(1).clamp_min(1e-12).rsqrt()
    gate = ((left * right).sum(1) * left_norm * right_norm).clamp(0, 1)
    return left + 0.5 * (gate * valid_right)[:, None] * (right - left)


class StereoRayFeatures(nn.Module):
    def __init__(self, u, v, depth, bf, integer_rows=False):
        super().__init__()
        right_u = u - bf / (4 * depth)
        self.register_buffer("valid_right", (right_u >= 0) & (right_u <= 159), persistent=False)
        self.integer_rows = integer_rows
        if integer_rows:
            # LSS 射线起于整数特征格，校正后右图只需横向线性插值。
            pixel = right_u.clamp(0, 159)
            base = pixel.floor().long()
            self.register_buffer("lo", v * 160 + base, persistent=False)
            self.register_buffer("hi", v * 160 + (base+1).clamp_max(159), persistent=False)
            self.register_buffer("fraction", (pixel-base).float(), persistent=False)
        else:
            self.register_buffer("right_grid", sample_grid(right_u, v), persistent=False)

    def forward(self, left_values, right):
        if self.integer_rows:
            flat = right.flatten(2)
            right_values = torch.lerp(flat.index_select(2, self.lo).float(),
                                      flat.index_select(2, self.hi).float(), self.fraction)
        else:
            right_values = sample_feature(right, self.right_grid)
        return blend(left_values, right_values, self.valid_right)


class VoxelCenterSFA(nn.Module):
    def __init__(self, camera):
        super().__init__()
        fx, _, cx = camera["K_rectified"][0]
        _, fy, cy = camera["K_rectified"][1]
        iz, ix, iy = torch.meshgrid(torch.arange(32), torch.arange(64), torch.arange(80),
                                    indexing="ij")
        x = (ix.double() + 0.5) * 0.03
        y = (iy.double() + 0.5) * 0.03 - 1.2
        z = (iz.double() + 0.5) * 0.03 - 0.48
        u = (cx - fx * y / x) / 4
        v = (cy - fy * z / x) / 4
        # 左目负责深度分布。只查询可插值到左目特征图的体素。
        valid = (u >= 0) & (u <= 159) & (v >= 0) & (v <= 89)
        dest = torch.where(valid.flatten())[0]
        u, v = u[valid], v[valid]
        self.register_buffer("dest", dest, persistent=False)
        self.register_buffer("left_grid", sample_grid(u, v), persistent=False)
        self.right = StereoRayFeatures(u, v, x[valid], fx * camera["baseline_m"])

        # 深度中心与体素中心共享前向网格。每个体素只取对应桶的四邻域。
        u0, v0 = u.floor().long(), v.floor().long()
        wx, wy = (u - u0).float(), (v - v0).float()
        for j, (du, dv, weight) in enumerate(((0, 0, (1-wx)*(1-wy)),
                                              (1, 0, wx*(1-wy)),
                                              (0, 1, (1-wx)*wy), (1, 1, wx*wy))):
            index = ix[valid] * 14400 + (v0+dv).clamp_max(89) * 160 + (u0+du).clamp_max(159)
            self.register_buffer(f"index{j}", index, persistent=False)
            self.register_buffer(f"weight{j}", weight, persistent=False)

    def forward(self, left, logits, right):
        probability = logits.float().softmax(1).flatten(1)
        p = sum(probability.index_select(1, getattr(self, f"index{j}")) *
                getattr(self, f"weight{j}") for j in range(4))
        values = self.right(sample_feature(left, self.left_grid), right) * p[:, None]
        b, c = values.shape[:2]
        # 每个目标体素只写一次。视野外填零。
        grid = values.new_zeros(b, c, 32 * 64 * 80).index_copy_(2, self.dest, values)
        return grid.view(b, c * 32, 64, 80)
