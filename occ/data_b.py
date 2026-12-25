"""按场景生成 B 方案清单，固定左目原点和相机几何。"""
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.io import read_image, ImageReadMode


# 跳过已从正式目录移除的样本，只收录审核通过的完整双目对。
class Pairs(Dataset):
    def __init__(self, root, paths, depth, semantic=False):
        self.paths = [Path(root)/p for p in paths]
        self.depth = depth
        self.semantic = semantic

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        p = self.paths[idx]
        # 预取 uint8 图片和标签，冻结训练阶段跳过深度解压。
        pair = torch.stack([read_image(str(p/name), ImageReadMode.RGB)
                            for name in ("left.png", "right.png")])
        with np.load(p/"bev_left_origin.npz") as a:
            if a["origin"].item() != "rectified_left_camera":
                raise ValueError(p)
            result = (pair, torch.from_numpy(a["surface_class"]), torch.from_numpy(a["evidence"]))
            if self.semantic:
                semantic = a["semantic_class"] if "semantic_class" in a else np.full(
                    result[1].shape, 255, dtype=np.uint8)
        if self.depth:
            with np.load(p/"depth.npz") as d:
                valid = (d["left_depth_status"] == 1) & d["left_geometry_trusted"]
                result += (torch.from_numpy(d["left_z_m"]), torch.from_numpy(valid))
        return result + (torch.from_numpy(semantic),) if self.semantic else result


# 双目共享色彩变换，单独模拟轻微左右曝光差。保留极线和标签几何。
def normalize(pair, aug=None):
    x = pair.float() / 255
    if aug:
        strong = None
        if aug.get("strong_probability", 0):
            strong = torch.rand((len(x), 1, 1, 1, 1), device=x.device) < aug["strong_probability"]

        def jitter(key, eyes=1, colors=1):
            amplitude = aug[key]
            if strong is not None and key in ("contrast", "brightness"):
                amplitude = torch.where(strong, aug["strong_" + key], amplitude)
            return 1 + (torch.rand(len(x), eyes, colors, 1, 1, device=x.device)*2-1)*amplitude
        x = ((x - .5)*jitter("contrast") + .5).clamp(0, 1).pow(jitter("gamma"))
        x = (x*jitter("brightness")*jitter("color", colors=3)*jitter("eye_gain", eyes=2)).clamp(0, 1)
    mean = x.new_tensor([.485,.456,.406]).view(1,1,3,1,1)
    std = x.new_tensor([.229,.224,.225]).view(1,1,3,1,1)
    return tuple(t.contiguous(memory_format=torch.channels_last) for t in ((x-mean)/std).unbind(1))


# 右图正偏移表示图像向下移动。复制边缘，不循环卷回。
def shift_right_image(right, prob_one, prob_two):
    choice = torch.rand(len(right), device=right.device)
    magnitude = (choice < prob_one + prob_two).long() + (choice < prob_two).long()
    direction = torch.randint(0, 2, (len(right),), device=right.device) * 2 - 1
    shift = magnitude * direction
    h = right.shape[2]
    row = torch.arange(h, device=right.device)[None]
    source = (row - shift[:, None]).clamp(0, h - 1)
    idx = source[:, None, :, None].expand_as(right)
    # 对应点移动后的纵坐标由原图行加偏移得到。
    corresponding = row + shift[:, None]
    valid = (corresponding >= 0) & (corresponding < h)
    return right.gather(2, idx).contiguous(memory_format=torch.channels_last), valid
