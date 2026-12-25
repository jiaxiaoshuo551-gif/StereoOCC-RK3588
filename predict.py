"""单对已校正双目图推理，导出体素、视差和俯视图。"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from occ.data_b import normalize
from occ.joint_b import JointB
from training.pipeline import infer


def load_model(path, device):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    net = JointB(saved['cfg'], saved['camera'], checkpoint=None)
    net.load_state_dict(saved['model'], strict=True)
    return net.eval().to(device)


@torch.inference_mode()
def predict(net, left, right):
    # RGB 原始像素值交给训练时相同的归一化函数。
    pair = np.stack([np.asarray(Image.open(p).convert('RGB')) for p in (left, right)])
    if pair.shape != (2, 360, 640, 3):
        raise ValueError('需提供两张 640×360 的校正 RGB 图像')
    pair = torch.from_numpy(pair).permute(0, 3, 1, 2)[None].to(next(net.parameters()).device)
    y, s, depth, stereo = infer(net, *normalize(pair), None)
    # 先合并三种障碍物概率做几何判别，再细分障碍语义。
    occ = y.argmax(1)
    semantic = torch.where(occ == 2, s[:, 1:].argmax(1) + 2, occ)
    return dict(occupancy=occ[0].byte().cpu().numpy(),
                semantic=semantic[0].byte().cpu().numpy(),
                disparity_px=stereo[1][0].float().squeeze().cpu().numpy(),
                depth_probability=depth[0].float().softmax(0).cpu().numpy())


def preview(volume):
    # 前方朝上、左侧朝左，显示每一列最上方的非空语义。
    z = np.where(volume > 0, np.arange(32)[:, None, None], 0).max(0)
    top = np.take_along_axis(volume, z[None], axis=0)[0, ::-1, ::-1]
    palette = np.array([[246,248,252],[107,199,197],[52,92,154],[236,147,68],[165,85,159]],np.uint8)
    return Image.fromarray(palette[top]).resize((800,640), Image.Resampling.NEAREST)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--left', default='examples/left.png')
    p.add_argument('--right', default='examples/right.png')
    p.add_argument('--weights', default='weights/best_fp.pt')
    p.add_argument('--device', default='cpu')
    p.add_argument('--out', type=Path, default=Path('runs/example'))
    args = p.parse_args()
    torch.set_num_threads(4)
    result = predict(load_model(args.weights, args.device), args.left, args.right)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / 'occ.npz', **result)
    preview(result['semantic']).save(args.out / 'bev.png')
    print(args.out, {k: v.shape for k,v in result.items()})

