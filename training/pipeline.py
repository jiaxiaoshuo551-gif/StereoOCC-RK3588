"""左目 1.92 m 数据准备与前向。"""
import numpy as np
import torch
import torch.nn.functional as F
from occ.data_b import normalize,shift_right_image
from training.head_ab_metrics import HeadABMetrics
from training.data import batches

N=64

def prepare(data,train,aug):
    pair,s,e,z,ok,label=data
    known=((s==0)&((e&1)!=0))|(((s==1)|(s==2))&((e&2)!=0))
    gt=s.masked_fill(~known,255).permute(0,3,1,2).long()
    assert gt.shape[1:]==(32,100,100)
    gt=gt[:,:,:N,10:90]
    flip=None
    if train:
        # 同一对图像共享运动模糊方向，噪声独立。
        x=pair.float()
        rand=lambda:torch.rand(len(x),1,1,1,1,device=x.device)
        k=3 if np.random.rand()<.5 else 5
        kernel=(1,k) if np.random.rand()<.5 else (k,1)
        flat=x.flatten(0,1)
        blurred=F.avg_pool2d(flat,kernel,1,(kernel[0]//2,kernel[1]//2),count_include_pad=False)
        x=torch.where(rand()<aug['blur'],blurred.view_as(x),x)
        pair=(x+torch.randn_like(x)*(1+3*rand())*(rand()<aug['noise'])).clamp_(0,255)
        flip=torch.rand(len(x),1,1,1,device=x.device)<aug['mirror']
    left,right=normalize(pair,aug if train else None)
    if train:
        right,_=shift_right_image(right,aug['shift'],0)

    return left,right,gt,label[:,:N,10:90,:],z,ok,flip

# 只替换双目前端，投影使用标准 softmax。
def infer(net,left,right,flip):
    st=net.stereo(left,right,return_cost_features=True)
    d=net.depth_net(st[4])
    b=net.pool(net.context(st[3]),d)
    if flip is not None:b=torch.where(flip,b.flip(-1),b)
    y,s=net.head(b)
    return y,s,d,st[:2]

@torch.no_grad()
def validate(models,val):
    meters={k:HeadABMetrics('cuda',False) for k in models}
    tally={k:torch.zeros(6,dtype=torch.float64,device='cuda') for k in models}
    bands=[(0,17),(17,33),(33,50),(50,64),(0,64)]+([(64,80)] if N==80 else [])
    sums=torch.zeros(len(bands),7,device='cuda',dtype=torch.float64)
    for data in batches(val):
        l,r,g,_,z,ok,_=prepare(data,False,None)
        z=z[:,::4,::4].float()
        valid=ok[:,::4,::4].bool()&z.isfinite()&(z>0)&(z<N*.03)
        for k,net in models.items():
            net.eval()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                y,s,d,_=infer(net,l,r,None)
            meters[k].update(y,None,g,None)
            a=g==2
            b=(g!=255)&(y.argmax(1)==2)
            for j,(lo,hi) in enumerate(bands):
                t=a[:,:,lo:hi]
                h=b[:,:,lo:hi]
                col=t.any(1)
                pred=h.any(1)
                low=col & (t.sum(1)<=3)
                sums[j]+=torch.stack([(t&h).sum(),t.sum(),h.sum(),(~col&pred).sum(),(col&~pred).sum(),low.sum(),(low&~pred).sum()])
            depth=(d[:,:N].float().softmax(1)*((torch.arange(N,device='cuda')[None,:,None,None]+.5)*.03)).sum(1)
            tally[k]+=torch.stack([(a&b).sum(),a.sum(),b.sum(),(depth-z).abs().masked_fill(~valid,0).double().sum(),valid.sum(),((~a.any(1))&b.any(1)).sum()])
    out={}
    for k,m in meters.items():
        tp,n,p,err,num,fp=tally[k].tolist()
        out[k]=dict(m.compute(),arg_iou=tp/(n+p-tp),arg_precision=tp/max(p,1),arg_recall=tp/n,mae_cm=100*err/num,fp_area=fp*.0009/m.frames)
        for (lo,hi),(hit,truth,pr,false,miss,low,lmiss) in zip(bands,sums.tolist()):
            prefix=f'cells_{lo}_{hi}/'
            out[k].update({prefix+'iou':hit/max(truth+pr-hit,1),prefix+'recall':hit/max(truth,1),prefix+'fp_area':false*.0009/m.frames,prefix+'miss_columns':miss/m.frames,prefix+'thin_miss':lmiss/max(low,1)})
    return out

