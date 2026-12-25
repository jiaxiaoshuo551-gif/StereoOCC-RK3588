"""几何占用、障碍子类与低矮及细窄障碍难例。"""
import torch
import numpy as np
import cv2
import torch.nn.functional as F
from occ.joint_b import lovasz
from occ.losses import weighted_ce

def objective(base, out, surface, gt, sem):
    # 与 JointB.loss 的五类单头完全相同。固定前端的深度与视差损失对头的梯度为零。
    ce = weighted_ce(out, gt, base.weights, 255)[0]
    known = (gt == 2) & (sem > 0) & (sem != 255)
    subtype = (sem - 1).masked_fill(~known, 255)
    aux = weighted_ce(surface[:, 1:], subtype, base.semantic_weights[1:], 255)[0]
    return ce + base.cfg["lovasz_weight"] * lovasz(out, gt) + base.cfg["semantic"]["loss_weight"] * aux
def narrow_mask(pos,width):
    # 仅按可见障碍足迹的横向宽度统计。挨着其他物体的细腿可能合并，不推断实例类别。
    n,lab,tab,_=cv2.connectedComponentsWithStats(pos.astype(np.uint8),connectivity=8)
    ok=tab[:,cv2.CC_STAT_WIDTH]<=width
    ok[0]=False
    return ok[lab]
def pick(group,priority,mask,rule):
    # 同一连通块分配有限名额，按置信度或漏检程度降序。
    ids=np.flatnonzero(mask)
    if ids.size==0:
        return ids
    risk=priority.ravel()
    label=group.ravel()
    ids=ids[np.lexsort((-risk[ids],label[ids]))]
    ranks=label[ids]
    starts=np.r_[True,ranks[1:]!=ranks[:-1]]
    pos=np.arange(len(ids))
    ids=ids[pos-np.maximum.accumulate(pos*starts)<rule['cap_per_component']]
    return ids[np.argsort(-risk[ids],kind='stable')[:rule['max_sites']]]

def term(out,idx,weights,positive_class,rule):
    # 同列只对一个真实高度反传。借助 softplus 计算稳定的二分类损失。
    logits=out.gather(2,idx[:,None,None].expand(-1,3,1,-1,-1)).squeeze(2).float()
    delta=logits[:,2]-torch.logaddexp(logits[:,0],logits[:,1])
    cost=F.softplus(-delta if positive_class else delta)
    w=torch.from_numpy(weights).to(out.device)
    count=(w>0).sum((1,2))
    loss=((cost*w).sum((1,2))/count.clamp_min(rule['min_denom'])).mean()
    return loss*rule['weight'],count.float().mean(),(count>0).float().mean()
def shape_positive(out,gt,cfg):
    # 只在真值障碍的已知高度寻找最可信的一格，忽略列中其他高度的响应。
    e,p=cfg['eval'],cfg['positive']
    with torch.no_grad():
        pos=gt==2
        occupied=pos.any(1)
        margin=out[:,2].float()-out[:,:2].float().amax(1)
        peak,idx=margin.masked_fill(~pos,-torch.inf).max(1)
        # 低矮与细窄两种口径与验证一致。低矮仅限近处，细窄覆盖整个量程。
        h=torch.arange(gt.shape[1],device=gt.device)[None,:,None,None]
        ground=torch.where(gt==1,h,-100).amax(1)
        local=F.max_pool2d(ground[:,None].float(),5,1,2).squeeze(1)
        top=torch.where(pos,h,-100).amax(1)
        low=occupied & (local>=0) & (top>=local) & (top-local<e['low_span_bins'])
        low[:,e['near_cells']:]=False
        maps=torch.stack([occupied.float(),low.float(),peak.sigmoid()],1).cpu().numpy()
        selected=np.zeros_like(maps[:,0])
        # 不读写跨轮难例记录。两种条件取并集，同一列只计一次。
        import cv2
        for j,(mask,short,score) in enumerate(maps):
            obj=mask>0
            allowed=(short>0)|narrow_mask(obj,e['narrow_width_cells'])
            candidate=obj & allowed & (score<p['score'])
            if candidate.any():
                _,labels=cv2.connectedComponents(obj.astype(np.uint8),connectivity=8)
                ids=pick(labels,1.-score,candidate,p)
                selected[j].flat[ids]=1.
    return term(out,idx,selected,True,p)
