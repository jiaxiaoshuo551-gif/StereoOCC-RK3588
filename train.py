"""在 CUDA 上训练 1.92 m 五类语义 OCC。"""
import argparse,json,math,time
from pathlib import Path
import numpy as np
import torch,yaml
from torch.optim import AdamW

from occ.joint_b import JointB,disparity_loss,metric_depth_loss
from training.data import loader,batches,save
from training.objective import objective,shape_positive
from training.depth_cdf import auxiliary
from training.hard_negative import penalty
from training.pipeline import prepare,infer,validate,N

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/occ.yaml')
    parser.add_argument('--check',action='store_true',help='仅验证冻结及联合训练各一个 batch')
    args=parser.parse_args()
    from torch.utils.tensorboard import SummaryWriter
    cfg=yaml.safe_load(Path(args.config).read_text('utf8'))
    smoke=args.check
    root=Path(cfg['output']) / 'check' if smoke else Path(cfg['output'])
    root.mkdir(exist_ok=True,parents=True)
    split=json.loads(Path(cfg['split']).read_text('utf8'))
    if smoke:
        split['train']=split['train'][:cfg['batch']]
        split['val']=split['val'][:cfg['batch']]
    cfg['warmup_steps']=len(split['train'])//cfg['batch']
    torch.manual_seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    small=JointB(cfg,split['camera'],cfg['checkpoint'])
    assert small.pool.dest.max()<32*N*80 and (small.pool.dest//80%N).max()==N-1
    net=small.cuda().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW([dict(params=[p for n,p in net.named_parameters() if not n.startswith('stereo.')]),dict(params=net.stereo.parameters())],weight_decay=cfg['weight_decay'],fused=True)
    train=loader(cfg,split['train'],True,True,True)
    val=loader(cfg,split['val'],False,True,True)
    print('samples',len(split['train']),len(split['val']),N)
    start=1
    best={'iou':-1.,'balanced':-1.,'fp':-100.}
    stale=0
    if not smoke and (root/'last.pt').exists():
        ck=torch.load(root/'last.pt',map_location='cpu',weights_only=False)
        net.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        best,stale,start=ck['best'],ck['stale'],ck['epoch']+1
        torch.set_rng_state(ck['rng'])
        torch.cuda.set_rng_state(ck['cuda_rng'])
        np.random.set_state(ck['numpy_rng'])
    writer=SummaryWriter(str(root/'tb'))
    if not smoke:
        (root/'config.yaml').write_text(yaml.safe_dump(cfg))
    for ep in ([1,6] if smoke else range(start,cfg['epochs']+1)):
        if not smoke and stale>=cfg['patience'] and ep>25:break
        net.begin_epoch(ep)
        tic=time.monotonic()
        for i,data in enumerate(batches(train),1):
            step=(ep-1)*len(train)+i
            phase=step/len(train)
            ramp=min(1,max(0,(phase-cfg['freeze_epochs'])/10))
            l,r,g,label,z,ok,flip=prepare(data,True,cfg['augment'])
            sem=net.semantic_lookup[label.long()].permute(0,3,1,2)
            g=torch.where(flip,g.flip(-1),g)
            sem=torch.where(flip,sem.flip(-1),sem)
            for group,lr,delay in zip(opt.param_groups,[cfg['occ_lr'],cfg['joint_stereo_lr']],[0,cfg['freeze_epochs']]):
                group['lr']=lr*min(1,max(0,phase-delay))*(.525+.475*math.cos(math.pi*phase/cfg['epochs']))
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                y,s,d,st=infer(net,l,r,flip)
                loss=objective(net,y,s,g,sem)+.5*(metric_depth_loss(d,z,ok)+cfg['cdf_weight']*auxiliary(d,z,ok,'cdf1'))
                if ramp:
                    valid=ok.bool() & z.isfinite() & (z>0)
                    target=net.bf/z.float().masked_fill(~valid,float('nan'))
                    loss=loss+cfg['stereo_weight']*disparity_loss(*st,target,cfg)[0]
            if ramp:
                loss=loss+ramp*(cfg['hard']['weight']*penalty(y,g,cfg['hard'])[0]+shape_positive(y,g,cfg)[0])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
            opt.step()
            if i==1 or i%50==0:
                writer.add_scalar('train/loss',loss.item(),step)
                writer.add_scalar('train/lr',opt.param_groups[0]['lr'],step)
                print(ep,i,len(train),round(time.monotonic()-tic,2),loss.item(),tuple(y.shape),tuple(d.shape))
            if smoke:break
        scores=validate({'run':net},val)['run']
        print('val',ep,scores['arg_iou'],scores['fp_area'])
        if smoke:continue
        for name,v in scores.items():writer.add_scalar('val/'+name,v,ep)
        writer.flush()
        state=dict(model=net.state_dict(),cfg=cfg,camera=split['camera'],epoch=ep,metrics=scores)
        iou=scores['arg_iou']
        fp=scores['fp_area']
        stale=stale+1 if iou<=best['iou'] else 0
        ranks=dict(iou=iou,balanced=iou-.5*fp-.1*scores['cells_0_64/thin_miss'])
        if scores['arg_recall']>=.82:ranks['fp']=-fp
        for name,value in ranks.items():
            if value>best[name]:
                best[name]=value
                save(root/('best_'+name+'.pt'),state)
        save(root/'last.pt',dict(state,optimizer=opt.state_dict(),best=best,stale=stale,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),numpy_rng=np.random.get_state()))
        with (root/'history.jsonl').open('a') as f:print(json.dumps(dict(epoch=ep,**scores)),file=f)
    writer.close()
    if not smoke:(root/'complete').write_text(json.dumps(best))
    print('success',N,smoke)


if __name__=='__main__':
    main()
