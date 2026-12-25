"""对已校正的独立测试集做整帧和近场评估。"""
import argparse,json
from pathlib import Path
import torch,numpy as np
import training.pipeline as r
from training.data import loader
from occ.joint_b import JointB

@torch.no_grad()
def evaluate(path,test,folder,out):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    cfg=ck['cfg']
    net=JointB(cfg,ck['camera'],None)
    net.load_state_dict(ck['model'])
    net=net.cuda().to(memory_format=torch.channels_last).eval()
    cfg['data']=folder
    paths=test
    rows=[]
    t=torch.arange(-2,3,device='cuda')**2
    disk=(t[:,None]+t[None,:]<=4).float()[None,None]
    bins=(torch.arange(64,device='cuda')+.5)*.03
    for data in r.batches(loader(cfg,paths,False,True,True)):
        l,rr,g,_,z,ok,_=r.prepare(data,False,None)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            y,_,d,_=r.infer(net,l,rr,None)
        a=g==2
        b=(g!=255)&(y.argmax(1)==2)
        ac,bc=a.any(1),b.any(1)
        fp=~ac&bc
        pure=fp&(torch.nn.functional.conv2d(ac[:,None].float(),disk,padding=2)[:,0]==0)
        thin=ac&(a.sum(1)<=3)
        z=z[:,::4,::4].float()
        valid=ok[:,::4,::4].bool()&z.isfinite()&(z>0)&(z<1.92)
        depth=(d[:,:64].float().softmax(1)*bins[None,:,None,None]).sum(1)
        counts=[m.flatten(1).sum(1) for m in [a&b,a,b,ac&bc,ac,bc,thin,thin&~bc,valid]]
        counts.append((depth-z).abs().masked_fill(~valid,0).double().sum((1,2)))
        counts.extend(m.sum((1,2)) for v in (fp,pure) for m in (v,v[:,:33],v[:,:33,30:50]))
        rows.append(torch.stack(counts,1).cpu().numpy())
    data=np.concatenate(rows)
    assert len(data)==len(paths)
    tp,n,p,bt,bn,bp,thin,miss,num,err=data[:,:10].sum(0)
    result=dict(epoch=ck['epoch'],frames=len(data),iou=tp/(n+p-tp),precision=tp/p,recall=tp/n,bev_iou=bt/(bn+bp-bt),thin_miss=miss/thin,depth_cm=100*err/num)
    for name,x in zip(['raw','raw_near','raw_center','pure','pure_near','pure_center'],data[:,10:].T):
        result[name]=dict(mean_area=x.mean()*.0009,zero_rate=(x==0).mean(),**dict(zip(['p50','p95','p99','max'],np.percentile(x,[50,95,99,100],method='inverted_cdf').tolist())))
    print(path,result,flush=True)
    np.savez_compressed(out.with_suffix('.npz'),counts=data[:,10:].astype('int32'))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--weights',default='weights/best_fp.pt')
    p.add_argument('--split',default='data/split.json')
    p.add_argument('--data',default='data')
    p.add_argument('--out',type=Path,default=Path('runs/test.json'))
    args=p.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    result=evaluate(args.weights,json.loads(Path(args.split).read_text('utf8'))['test'],args.data,args.out)
    args.out.write_text(json.dumps(result,indent=2))
