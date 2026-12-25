"""在可见空闲区按 BEV 连通块挖掘高分障碍，训练阶段使用。"""
import cv2
import numpy as np
import torch
from torch.nn import functional as F

cv2.setNumThreads(1)


def distances(pos):
    # 欧氏距离按栅格中心计算，空帧每个位置都可获得完整权重。
    if not pos.any():
        return np.full(pos.shape,np.inf,dtype=np.float32)
    return cv2.distanceTransform((~pos).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)


def select(pos,score,cfg):
    # 墙边先截断容差带，避免连到墙上的误报长条整体被丢弃。
    gap = distances(pos)
    w = np.clip((gap-cfg['tolerance'])/(cfg['full']-cfg['tolerance']),0.,1.)
    mask = (w>0) & (score>=cfg['score'])
    chosen = np.zeros_like(score,dtype=np.float32)
    if not mask.any():
        return chosen
    _,labels = cv2.connectedComponents(mask.astype(np.uint8),connectivity=8)
    # 先按连通块分组，再按加权风险降序，每块最多取三个位置。
    ids = np.flatnonzero(mask)
    risk = (score*w).ravel()
    group = labels.ravel()
    ids = ids[np.lexsort((-risk[ids],group[ids]))]
    ranked = group[ids]
    starts = np.r_[True,ranked[1:]!=ranked[:-1]]
    index = np.arange(len(ids))
    ids = ids[(index-np.maximum.accumulate(index*starts))<cfg['cap_per_component']]
    ids = ids[np.argsort(-risk[ids],kind='stable')[:cfg['max_sites']]]
    chosen.ravel()[ids] = w.ravel()[ids]
    return chosen


def penalty(logits,gt,cfg):
    # 只从明确的空闲或地面体素选最高障碍分数，含真实障碍的整列排除。
    with torch.no_grad():
        margin = logits[:,2].float()-logits[:,:2].float().amax(1)
        peak,idx = margin.masked_fill((gt!=0)&(gt!=1),-torch.inf).max(1)
        pos = (gt==2).any(1)
        pair = torch.stack((pos.float(),peak.sigmoid()),1).cpu().numpy()
        weights = np.stack([select(a>0,b,cfg) for a,b in pair])
        w = torch.as_tensor(weights,device=gt.device)
        count = (w>0).sum((1,2))
    # 只降低错误的障碍概率，地面和空闲的区别由原来的三分类监督负责。
    values = logits.gather(2,idx[:,None,None].expand(-1,3,1,-1,-1)).squeeze(2).float()
    raw = F.softplus(values[:,2]-torch.logaddexp(values[:,0],values[:,1]))
    cost = ((raw*w).sum((1,2))/count.clamp_min(cfg['min_denom'])).mean()
    return cost,count.float().mean(),(count>0).float().mean()


def check():
    import yaml
    from pathlib import Path
    cfg = yaml.safe_load(Path(__file__).with_name('five_hard_ab.yaml').read_text())['hard']
    # 墙外 6、9、12 cm 权重应分别为 0、0.5、1。伸出容差带的误报必须能被选中。
    pos = np.zeros((11,15),bool)
    pos[:,2]=True
    score = np.zeros(pos.shape,np.float32)
    score[4,2:7]=.9
    w = select(pos,score,cfg)
    assert np.allclose(w[4,2:7],[0,0,0,.5,1])
    assert not select(pos,np.zeros_like(score),cfg).any()
    assert select(pos,np.ones_like(score),cfg).astype(bool).sum()==3
    # 整列有障碍则排除，部分可见列排除未知高度，只让分数最高的已知负样本收到梯度。
    gt=torch.full((2,3,11,15),255,dtype=torch.long)
    gt[0,0,4,2]=2
    gt[0,1,4,2]=0
    gt[0,0,4,4]=1
    gt[0,0,4,8]=0
    gt[0,1,4,8]=1
    gt[1,0,7,6]=1
    val=torch.zeros(2,3,3,11,15)
    val[:,2]=2
    val[0,2,1,4,8]=4
    val[0,2,2,4,8]=8
    val.requires_grad_()
    c,n,_=penalty(val,gt,cfg)
    c.backward()
    assert n.item()==1 and val.grad[:,2].nonzero().tolist()==[[0,1,4,8],[1,0,7,6]]
    assert val.grad[0,2,1,4,8]>0
    cost,_,_=penalty(val,torch.full_like(gt,255),cfg)
    assert cost.item()==0 and torch.isfinite(cost)
    print('墙边容差、连通块上限、遮挡、空帧和梯度位置检查通过')


if __name__=='__main__':
    check()
