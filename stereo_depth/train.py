"""独立视差训练、验证、恢复与官方测试入口。"""
import argparse
import json
import math
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from data import KITTI, SceneFlow
from model import Stereo, full_resolution, losses


# 编码器与新层分学习率，只对卷积权重使用权重衰减。
def optimizer_for(model, cfg):
    groups = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lr = cfg["encoder_lr"] if name.startswith("encoder.") else cfg["head_lr"]
        if name.startswith("refiner."):
            lr = cfg["logit_gru"]["lr"]
        decay = cfg["weight_decay"] if param.ndim > 1 else 0.
        groups.setdefault((lr, decay), []).append(param)
    return torch.optim.AdamW([dict(params=p, lr=lr, peak_lr=lr, weight_decay=d)
                              for (lr,d),p in groups.items()], fused=next(model.parameters()).is_cuda)


# 调度按优化器更新计步，包括最后一个不足累积轮数的窗口。
def lr_factor(step, steps, cfg):
    warm = min(cfg["warmup_steps"], steps-1)
    if step < warm:
        return .1 + .9*step/max(1,warm)
    t = (step-warm)/max(1,steps-warm-1)
    floor = cfg["min_lr_ratio"]
    return floor + (1-floor)*(1+math.cos(math.pi*t))/2


# 工作进程持续预取，页锁定内存配合异步 H2D。
def loader(cfg, split):
    workers = cfg["workers"]
    kwargs = dict(persistent_workers=True, prefetch_factor=cfg["prefetch"]) if workers else {}
    # 对照实验让采样顺序和 worker 增强种子独立于模型初始化。
    if "loader_seed" in cfg:
        kwargs["generator"] = torch.Generator().manual_seed(cfg["loader_seed"])
    dataset = KITTI if cfg.get("dataset") == "kitti" else SceneFlow
    return DataLoader(dataset(cfg,split), batch_size=cfg["batch"], shuffle=split=="train",
                      num_workers=workers, pin_memory=True, **kwargs)


# 在独立 CUDA stream 搬运下一批，用事件保护跨流张量的生命周期。
def device_batches(batches, device, cfg):
    stream = torch.cuda.Stream() if device.type == "cuda" else None
    def transfer(batch):
        left,right,gt = batch
        fmt = torch.channels_last if cfg.get("channels_last",False) else torch.contiguous_format
        return (left.to(device,non_blocking=True,memory_format=fmt),
                right.to(device,non_blocking=True,memory_format=fmt),gt.to(device,non_blocking=True))
    if stream is None:
        for batch in batches:
            yield transfer(batch)
        return
    for batch in batches:
        with torch.cuda.stream(stream):
            gpu = transfer(batch)
        current = torch.cuda.current_stream()
        current.wait_stream(stream)
        for value in gpu:
            value.record_stream(current)
        yield gpu


# 验证按有效像素汇总，全尺寸报告 EPE、Bad-1 和超搜索范围比例。
@torch.no_grad()
def evaluate(model, batches, cfg, device, writer=None, step=0):
    model.eval()
    sums = torch.zeros(5, dtype=torch.float64, device=device)
    bilinear_error = torch.zeros((), dtype=torch.float64, device=device)
    gru = cfg.get("logit_gru")
    recurrent = cfg.get("recurrent_disparity")
    recurrent_errors = torch.zeros(recurrent["iterations"] + 1, device=device) if recurrent else None
    recurrent_count = torch.zeros((), device=device) if recurrent else None
    labels = ("overall", "8_12px", "edge")
    if cfg.get("dataset") != "kitti":
        labels += ("2.5_3m", "3_3.5m")
    names = ("initial", *(f"gru_step{i}" for i in range(1, gru["iterations"])), "refined") if gru else ("native",)
    native = torch.zeros(len(names), len(labels), 4, dtype=torch.float64, device=device)
    for index,(left,right,gt) in enumerate(device_batches(batches,device,cfg)):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg["bf16"] and device.type=="cuda"):
            if recurrent:
                logits, pred, disparities = model(left, right, return_stages=True)
                stages = ((logits, pred),)
            elif gru:
                stages = model(left, right, return_stages=True)
            else:
                stages = (model(left, right),)
        logits, pred = stages[-1]
        _,_,_,valid = losses(logits,pred,gt,cfg)
        if recurrent:
            native_valid = valid[:, ::4, ::4]
            native_gt = gt[:, ::4, ::4]
            recurrent_errors += torch.stack([
                (disp[:, 0] - native_gt).abs().masked_fill(~native_valid, 0).sum()
                for disp in disparities
            ])
            recurrent_count += native_valid.sum()
        err = (pred-gt).abs().masked_fill(~valid,0)
        if cfg.get("spatial_upsampling"):
            centers = 4 * torch.arange(logits.shape[1], device=logits.device)[None, :, None, None]
            disparity = disparities[-1] if recurrent else (logits.softmax(1) * centers).sum(1, keepdim=True)
            bilinear = full_resolution(disparity, gt.shape[-2:])
            bilinear_error += (bilinear-gt).abs().masked_fill(~valid, 0).sum()
        # 固定验证集首帧。两张视差图使用相同量程，误差图截断在 5 px。
        if writer is not None and index == 0:
            image = left[0].float()
            std = image.new_tensor([.229,.224,.225])[:,None,None]
            mean = image.new_tensor([.485,.456,.406])[:,None,None]
            writer.add_image("preview/left", (image*std+mean).clamp(0,1), step)
            limit = 4*(cfg["candidates"]-1)
            for tag,value in (("gt",gt[0]/limit),("prediction",pred[0]/limit),
                              ("error_5px",err[0]/5)):
                writer.add_image("preview/"+tag,value.masked_fill(~valid[0],0).clamp(0,1)[None],step)
            writer.add_image("preview/valid",valid[0,None].float(),step)
        finite = torch.isfinite(gt) & (gt>=0)
        sums += torch.stack([err.sum(), (err>1).sum(), valid.sum(),
                             (finite & (gt>4*(cfg["candidates"]-1))).sum(),finite.sum()])
        native += native_scores(stages, gt, valid, cfg["candidates"])[:, :len(labels)]
        if gru and writer is not None and index == 0:
            initial_error = (stages[0][1][0] - gt[0]).abs() / 5
            writer.add_image("preview/initial_error_5px",
                             initial_error.masked_fill(~valid[0], 0).clamp(0, 1)[None], step)
    e,b,v,o,f = sums.tolist()
    if not v:
        raise RuntimeError("Validation has no supervised pixels")
    metrics = dict(epe=e/v, bad1_pct=100*b/v, outside_pct=100*o/f, valid_pixels=int(v))
    if recurrent:
        metrics.update({f"recurrent/step{i}/epe": error
                        for i, error in enumerate((recurrent_errors / recurrent_count.clamp_min(1)).tolist())})
    if cfg.get("spatial_upsampling"):
        metrics["bilinear_epe"] = bilinear_error.item()/v
    for stage, rows in zip(names, native.tolist(), strict=True):
        for region, (n, epe, bad, mass) in zip(labels, rows, strict=True):
            if n:
                prefix = f"{stage}/{region}"
                metrics[f"{prefix}/epe"] = epe/n
                metrics[f"{prefix}/bad1_pct"] = 100*bad/n
                metric = "mass_inside3m_pct" if region in ("2.5_3m", "3_3.5m") else "mass_within1px_pct"
                metrics[f"{prefix}/{metric}"] = 100*mass/n
    return metrics


# 各阶段用相同采样点，按标定统计三米边界两侧的概率质量。
def native_scores(stages, gt, valid, bins):
    gt = gt[:, ::4, ::4]
    valid = valid[:, ::4, ::4]
    edge = torch.zeros_like(valid)
    dx = valid[..., 1:] & valid[..., :-1] & ((gt[..., 1:] - gt[..., :-1]).abs() > 4)
    dy = valid[:, 1:] & valid[:, :-1] & ((gt[:, 1:] - gt[:, :-1]).abs() > 4)
    edge[..., 1:] |= dx
    edge[..., :-1] |= dx
    edge[:, 1:] |= dy
    edge[:, :-1] |= dy
    bf = 24.496864001
    masks = torch.stack((valid, valid & (gt >= 8) & (gt < 12), edge,
                         valid & (gt > bf/3) & (gt <= bf/2.5),
                         valid & (gt > bf/3.5) & (gt <= bf/3))).reshape(5, -1).float()
    centers = 4 * torch.arange(bins, device=gt.device)[None, :, None, None]
    near_gt = (centers - gt[:, None]).abs() <= 1
    rows = []
    for logits, _ in stages:
        probability = logits.softmax(1)
        disparity = (probability * centers).sum(1)
        error = (disparity - gt).abs().masked_fill(~valid, 0)
        mass_gt = (probability * near_gt).sum(1)
        mass_inside = (probability * (centers > bf/3)).sum(1)
        stats = torch.stack((torch.ones_like(error), error, error > 1, mass_gt, mass_inside)).reshape(5, -1)
        scores = masks @ stats.T
        scores[3:, 3] = scores[3:, 4]
        rows.append(scores[:, :4])
    return torch.stack(rows)


# 临时文件与同盘替换使上一轮检查点始终可恢复。
def save(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state,temp)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",default=str(Path(__file__).parent / "experiments/msca_compare/msca_fused_inverted_cost.yaml"))
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--test",type=Path)
    parser.add_argument("--stop-after-epoch", type=int,
                        help="跑到指定轮结束后退出，学习率仍按 YAML 的总轮数计算")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = args.test or args.resume
    state = torch.load(checkpoint,map_location="cpu",weights_only=True) if checkpoint else None
    net = Stereo(cfg, pretrained=cfg["imagenet"] and state is None,
                 zipdepth_pretrained=state is None).to(device)
    if cfg.get("channels_last",False):
        net.to(memory_format=torch.channels_last)
    if state:
        net.load_state_dict(state["model"])
    elif cfg.get("init_checkpoint"):
        source = torch.load(cfg["init_checkpoint"], map_location="cpu", weights_only=True)
        # 重新初始化指定的代价聚合阶段，其余双目权重严格匹配。
        reset = tuple(cfg.get("init_reset_prefixes", ()))
        additions = {name: value for name, value in net.state_dict().items()
                     if name.startswith(("refiner.", "zipdepth_prior.") + reset)}
        dropped = tuple(cfg.get("init_drop_prefixes", ()))
        inherited = {name: value for name, value in source["model"].items()
                     if not name.startswith(reset + dropped)}
        net.load_state_dict({**additions, **inherited})
        print(f"Initialized from epoch {source['epoch'] + 1}. Parameters: {sum(p.numel() for p in net.parameters()):,}",
              flush=True)
        del source
    model = torch.compile(net, mode="default", dynamic=False) if cfg["compile"] else net
    if args.test:
        print(evaluate(model,loader(cfg,"test"),cfg,device))
        return

    # 记录本次配置及序列划分规模，恢复时从已完成 epoch 的下一轮开始。
    out = Path(cfg["output"])
    out.mkdir(parents=True,exist_ok=True)
    (out/"config.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False))
    batches,val = loader(cfg,"train"),loader(cfg,"val")
    print("Train/val pairs:",len(batches.dataset),len(val.dataset),flush=True)
    optimizer = optimizer_for(net,cfg)
    distill = None
    if cfg.get("vit_distill"):
        from vit_distill import ViTDistillation
        distill = ViTDistillation(cfg["vit_distill"], 128, device)
        optimizer.add_param_group(dict(params=distill.projection.parameters(),
                                       peak_lr=cfg["head_lr"], lr=cfg["head_lr"]))
    start,step,best = 0,0,float("inf")
    if state:
        if distill is not None:
            distill.projection.load_state_dict(state["vit_projection"])
        optimizer.load_state_dict(state["optimizer"])
        start,step,best = state["epoch"]+1,state["step"],state["best"]
    # 新训练独立建日志目录，恢复时复用 run 并清除检查点之后的旧事件。
    from torch.utils.tensorboard import SummaryWriter
    run_name = (state or {}).get("tb_run") or datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    del state
    writer = SummaryWriter(str(out/"tensorboard"/run_name),
                           purge_step=step+1 if args.resume else None, flush_secs=10)
    print("TensorBoard:",writer.log_dir,flush=True)
    acc = cfg["accumulate"]
    steps = math.ceil(len(batches)/acc)*cfg["epochs"]
    end = min(cfg["epochs"], args.stop_after_epoch or cfg["epochs"])
    gru = cfg.get("logit_gru")
    recurrent = cfg.get("recurrent_disparity")
    for epoch in range(start,end):
        model.train()
        for m in net.encoder.modules():
            if isinstance(m,torch.nn.BatchNorm2d):
                m.eval()
        optimizer.zero_grad(set_to_none=True)
        totals = torch.zeros(3,device=device)
        window = torch.zeros_like(totals)
        count = 0
        samples = 0
        timer = time.perf_counter()
        for i,(left,right,gt) in enumerate(device_batches(batches,device,cfg)):
            samples += left.shape[0]
            length = min(acc,len(batches)-(i//acc)*acc)
            with torch.autocast(device.type,dtype=torch.bfloat16,enabled=cfg["bf16"] and device.type=="cuda"):
                if recurrent:
                    logits, pred, disparities = model(left, right, return_stages=True)
                    stages = ((logits, pred),)
                elif distill is None:
                    stages = model(left,right,return_stages=True) if gru else (model(left,right),)
                else:
                    logits, pred, fused16 = model(left, right, return_fused16=True)
                    stages = ((logits, pred),)
                    prior_loss = distill(left, fused16)
            logits, pred = stages[-1]
            loss,reg,ce,valid = losses(logits,pred,gt,cfg)
            if recurrent:
                # 原分辨率监督最终输出，原生网格监督初始视差和各轮更新。
                mask = valid[:, ::4, ::4]
                target = gt[:, ::4, ::4].masked_fill(~mask, 0)
                native_losses = [
                    (torch.nn.functional.smooth_l1_loss(disp[:, 0], target, beta=cfg["beta_px"],
                         reduction="none") * mask).sum() / mask.sum().clamp_min(1)
                    for disp in disparities
                ]
                loss = loss + recurrent["native_weight"] * torch.stack(native_losses).mean()
            if distill is not None:
                loss = loss + distill.weight * prior_loss
            if gru:
                for weight, (scores, prediction) in zip(gru["aux_weights"], stages[:-1], strict=True):
                    loss = loss + weight * losses(scores, prediction, gt, cfg)[0]
            (loss/length).backward()
            values = torch.stack((reg.detach(),ce.detach(),loss.detach()))
            totals += values
            window += values
            count += 1
            if (i+1)%acc==0 or i+1==len(batches):
                for group in optimizer.param_groups:
                    group["lr"] = group["peak_lr"]*lr_factor(step,steps,cfg)
                grad = torch.nn.utils.clip_grad_norm_(net.parameters(),cfg["clip_grad"],error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step == 1 or step%cfg.get("tb_log_steps",20)==0 or i+1==len(batches):
                    r,c,mean_loss = (window/count).tolist()
                    elapsed = time.perf_counter()-timer
                    speed = samples/elapsed
                    writer.add_scalar("speed/pairs_per_second",speed,step)
                    if step == 1 or step%100==0:
                        print(f"step {step}, {speed:.1f} pairs/s, loss {mean_loss:.3f}",flush=True)
                    samples = 0
                    timer = time.perf_counter()
                    for tag,value in (("loss",mean_loss),
                                      ("smooth_l1",r),("soft_ce",c),("grad_norm_preclip",grad.item()),
                                      ("lr_encoder",cfg["encoder_lr"]*lr_factor(step-1,steps,cfg)),
                                      ("lr_head",cfg["head_lr"]*lr_factor(step-1,steps,cfg))):
                        writer.add_scalar("train/"+tag,value,step)
                    if gru:
                        writer.add_scalar("train/lr_gru", gru["lr"]*lr_factor(step-1,steps,cfg), step)
                    if distill is not None:
                        writer.add_scalar("train/vit_feature_loss", prior_loss.detach().item(), step)
                    window.zero_()
                    count = 0
                if step%100==0:
                    print("epoch",epoch+1,"step",step,"reg/ce",(totals[:2]/(i+1)).tolist(),flush=True)
        metrics = evaluate(model,val,cfg,device,writer,step)
        for tag,value in metrics.items():
            writer.add_scalar("val/"+tag,value,step)
        writer.flush()
        improved = metrics["epe"] < best
        best = min(best,metrics["epe"])
        snapshot = dict(model=net.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,step=step,best=best,tb_run=run_name)
        if distill is not None:
            snapshot["vit_projection"] = distill.projection.state_dict()
        save(out/"last.pt",snapshot)
        if improved:
            save(out/"best.pt",snapshot)
        record = dict(epoch=epoch+1,step=step,train_reg_ce=(totals[:2]/len(batches)).tolist(),**metrics)
        with (out/"metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(record)+"\n")
        print(record,flush=True)
    writer.close()


if __name__=="__main__":
    main()
