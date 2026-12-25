"""几何、梯度与按子集的覆盖率检查。"""
import argparse
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, Subset

from data import SceneFlow
from model import Stereo, full_resolution, losses


# 以合成斜坡验证全尺寸插值，再验证两个损失都能产生有限梯度。
def smoke(cfg):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg["seed"])
    line = torch.arange(160,device=device).float()[None,None,None].expand(1,1,90,-1)*4
    out = full_resolution(line,(360,640))
    torch.testing.assert_close(out[0,0,:637],torch.arange(637,device=device).float(),atol=1e-4,rtol=1e-5)
    model = Stereo(cfg).to(device)
    left = torch.randn(1,3,360,640,device=device)
    right = torch.roll(left,-8,dims=-1)
    with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=="cuda" and cfg["bf16"]):
        scores,pred = model(left,right)
    gt = torch.full_like(pred,8.5)
    gt[:,0,0] = float("nan")
    loss,reg,ce,valid = losses(scores,pred,gt,cfg)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),cfg["clip_grad"],error_if_nonfinite=True)
    assert norm>0 and tuple(scores.shape)==(1,cfg["candidates"],90,160)
    assert scores.softmax(1)[:,1:,:,0].count_nonzero()==0
    assert torch.equal(valid[:,:,8],torch.zeros_like(valid[:,:,8]))
    print(device,tuple(scores.shape),tuple(pred.shape),"reg/ce/grad",reg.item(),ce.item(),norm.item())


# 在训练清单的每个子集均匀抽帧，使用无增强 resize 统计有效 GT 范围。
def coverage(cfg,n):
    data = SceneFlow(cfg,"train")
    data.split = "val"
    for name in sorted({r["subset"] for r in data.rows}):
        keys = [i for i,r in enumerate(data.rows) if r["subset"]==name]
        if n:
            keys = [keys[i] for i in torch.linspace(0,len(keys)-1,min(n,len(keys))).long().tolist()]
        good = outside = 0
        for _,_,gt in DataLoader(Subset(data,keys),batch_size=cfg["batch"],num_workers=cfg["workers"]):
            mask = torch.isfinite(gt)&(gt>=0)
            good += mask.sum().item()
            outside += (mask&(gt>4*(cfg["candidates"]-1))).sum().item()
        print(name,len(keys),"pairs; outside %",100*outside/good,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",default=str(Path(__file__).parent / "experiments/msca_compare/msca_fused_inverted_cost.yaml"))
    parser.add_argument("--coverage",type=int,help="每子集抽样帧数，0 为完整训练划分")
    args=parser.parse_args()
    cfg=yaml.safe_load(Path(args.config).read_text())
    if args.coverage is None:
        smoke(cfg)
    else:
        coverage(cfg,args.coverage)
