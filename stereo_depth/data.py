"""从已核对的 Scene Flow 配对清单读取左右 finalpass 图与左视差。"""
import csv
import hashlib
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


# 以子集和序列为单位留出验证集。官方 TEST 只在显式测试时加载。
def records(cfg, split):
    path = Path(cfg["manifests"]) / ("test.csv" if split == "test" else "train.csv")
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if split == "test":
        return rows
    val_keys = set()
    for subset in sorted({r["subset"] for r in rows}):
        keys = {r["sequence"] for r in rows if r["subset"] == subset}
        def order(seq):
            return hashlib.sha256(f"{cfg['seed']}/{subset}/{seq}".encode()).digest()
        count = min(len(keys)-1, max(1, round(len(keys)*cfg["val_sequence_fraction"])))
        val_keys.update((subset, s) for s in sorted(keys, key=order)[:count])
    return [r for r in rows if (((r["subset"], r["sequence"]) in val_keys) == (split == "val"))]


# PFM 单通道、端序和从底至顶的扫描线顺序。
def read_pfm(path):
    with path.open("rb") as stream:
        if stream.readline().strip() != b"Pf":
            raise ValueError(f"Expected scalar disparity: {path}")
        w, h = map(int, stream.readline().split())
        scale = float(stream.readline())
        raw = np.fromfile(stream, dtype="<f4" if scale < 0 else ">f4")
    return np.flipud(raw.reshape(h, w)).astype(np.float32) * abs(scale)


# 双眼共享裁剪和缩放。GT 最近邻采样，避免混合遮挡边缘和无效值。
class SceneFlow(Dataset):
    def __init__(self, cfg, split):
        self.cfg, self.split = cfg, split
        self.rows = records(cfg, split)
        self.root = Path(cfg["data"])

    def __len__(self):
        return len(self.rows)

    def disparity(self, path):
        return read_pfm(path)

    def __getitem__(self, index):
        r = self.rows[index]
        h, w = self.cfg["size_hw"]
        train = self.split == "train"
        disparity = self.disparity(self.root / r["left_disparity"])
        sh, sw = disparity.shape
        zoom = random.uniform(1, self.cfg["zoom_max"]) if train else 1.
        cw, ch = round(sw/zoom), round(sh/zoom)
        x = random.randint(0, sw-cw)
        y = random.randint(0, sh-ch)
        box = (x, y, x+cw, y+ch)
        # KITTI 较宽，等比例缩放后补齐，避免拉伸车辆和道路。
        rw, rh = (min(w, round(cw*h/ch)), min(h, round(ch*w/cw))) if self.cfg.get("dataset") == "kitti" else (w, h)
        gain = 1 + (random.uniform(-1, 1)*self.cfg["brightness"] if train else 0)
        images = []
        for key in ("left_image", "right_image"):
            with Image.open(self.root / r[key]) as im:
                im = im.convert("RGB").crop(box).resize((rw,rh), Image.Resampling.BILINEAR)
            a = np.asarray(im)
            eye = 1 + (random.uniform(-1,1)*self.cfg["eye_gain"] if train else 0)
            # 用每图 256 项查表融合亮度、裁剪和 ImageNet 归一化。
            levels = np.clip(np.arange(256,dtype=np.float32)/255*gain*eye, 0, 1)
            channels = [((levels-mean)/std)[a[:,:,i]] for i,(mean,std) in
                        enumerate(zip((.485,.456,.406),(.229,.224,.225)))]
            image = np.stack(channels)
            if (rw, rh) != (w, h):
                image = np.pad(image, ((0, 0), (0, h-rh), (0, w-rw)))
            images.append(torch.from_numpy(image))
        im = Image.fromarray(disparity).crop(box).resize((rw,rh), Image.Resampling.NEAREST)
        gt = np.asarray(im, dtype=np.float32)*(rw/cw)
        if (rw, rh) != (w, h):
            gt = np.pad(gt, ((0, h-rh), (0, w-rw)), constant_values=np.nan)
        gt = torch.from_numpy(gt)
        return images[0], images[1], gt


# KITTI 视差是 16 位 PNG，零值表示该像素没有视差标注。
class KITTI(SceneFlow):
    def disparity(self, path):
        with Image.open(path) as image:
            disparity = np.array(image, dtype=np.float32) / 256.0
        disparity[disparity == 0] = np.nan
        return disparity
