"""B 方案，左目原点，前向 64 格、左向 80 格、向上 32 格。"""
import math
from pathlib import Path

import torch
import yaml
from torch import nn
from stereo_depth.model import Stereo, losses as disparity_loss
from .bev_resnet import BEVResNet18Head
from .losses import weighted_ce
from .sfa import StereoRayFeatures, VoxelCenterSFA

DEPTH_STEP_M = 0.03
DEPTH_BINS = 64


class DisparityPrior(nn.Module):
    def __init__(self, bf, candidates, weight):
        super().__init__()
        # 视差桶宽 4 px，首桶截到 0。按逆投影区间的视差重叠长度分配概率。
        centers = torch.arange(candidates, dtype=torch.float64) * 4
        lower = (centers - 2).clamp_min(0)
        upper = centers + 2
        edges = bf / (torch.arange(DEPTH_BINS + 1, dtype=torch.float64) * DEPTH_STEP_M)
        depth_lower = torch.cat((edges[1:], edges.new_zeros(1)))
        depth_upper = torch.cat((edges[:-1], edges[-1:]))
        overlap = (torch.minimum(upper[:, None], depth_upper) -
                   torch.maximum(lower[:, None], depth_lower)).clamp_min(0)
        self.register_buffer("mapping", (overlap / (upper - lower)[:, None]).float(),
                             persistent=False)
        self.weight = weight

    def forward(self, depth_logits, disparity_prob):
        # 保持概率计算为 FP32，平滑零概率以允许 DepthNet 修正先验。
        with torch.autocast(device_type=depth_logits.device.type, enabled=False):
            distribution = disparity_prob.float().permute(0, 2, 3, 1) @ self.mapping
            log_prior = (distribution + 1e-4).log().permute(0, 3, 1, 2)
            return depth_logits.float() + self.weight * log_prior


# 输入为左目标签的 [B,X,Y,Z]。地毯材质不改变原始地面或障碍类别。
def left_target(surface, evidence):
    s = surface[:, :64, 10:90, :]
    e = evidence[:, :64, 10:90, :]
    free = (s == 0) & ((e & 1) != 0)
    hit = ((s == 1) | (s == 2)) & ((e & 2) != 0)
    return s.masked_fill(~(free | hit), 255).permute(0, 3, 1, 2).long()


def semantic_target(labels, occupancy, lookup):
    # 仅监督有明确语义的左目表面。未知和空闲保持忽略。
    semantic = lookup[labels[:, :64, 10:90, :].long()].permute(0, 3, 1, 2)
    return semantic.masked_fill((occupancy != 1) & (occupancy != 2), 255)


# 固定校正相机预计算投影索引。零视差或超范围类别只参与 softmax。
class LeftLift(nn.Module):
    def __init__(self, camera, metric_depth=False, geometry_evidence=False, stereo_sfa=False,
                 candidates=32):
        super().__init__()
        fx, _, cx = camera["K_rectified"][0]
        _, fy, cy = camera["K_rectified"][1]
        bins = torch.arange(DEPTH_BINS) if metric_depth else torch.arange(1, candidates)
        k, v, u = torch.meshgrid(bins, torch.arange(90),
                                 torch.arange(160), indexing="ij")
        if metric_depth:
            x = (k.double() + 0.5) * DEPTH_STEP_M
            matchable = torch.ones_like(u, dtype=torch.bool)
        else:
            x = fx * camera["baseline_m"] / (4 * k.double())
            matchable = u >= k
        y, z = (cx - 4 * u.double()) * x / fx, (cy - 4 * v.double()) * x / fy
        ix, iy, iz = (a.floor().long() for a in (x / .03, (y + 1.2) / .03, (z + .48) / .03))
        valid = (matchable & (ix >= 0) & (ix < DEPTH_BINS) & (iy >= 0) & (iy < 80)
                 & (iz >= 0) & (iz < 32))
        ray = v[valid] * 160 + u[valid]
        self.register_buffer("ray", ray, persistent=False)
        self.register_buffer("source", k[valid] * 14400 + ray, persistent=False)
        self.register_buffer("dest", ((iz * DEPTH_BINS + ix) * 80 + iy)[valid], persistent=False)
        self.geometry_evidence = geometry_evidence
        self.sfa = (StereoRayFeatures(u[valid], v[valid], x[valid], fx * camera["baseline_m"],
                                     integer_rows=True)
                    if stereo_sfa else None)
        if geometry_evidence:
            if not metric_depth:
                raise ValueError("几何证据需要米制深度分布")
            count = torch.bincount(self.dest, minlength=32 * DEPTH_BINS * 80)
            self.register_buffer("ray_count", count.clamp_min(1).float(), persistent=False)

    def forward(self, feature, logits, right=None):
        # 同一体素多次命中时累加，按 [C,Z] 折叠，梯度回传到特征及视差分布。
        b, c = feature.shape[:2]
        probability = logits.float().softmax(1)
        p = probability.flatten(1).index_select(1, self.source)
        values = feature.flatten(2).index_select(2, self.ray).float()
        if self.sfa is not None:
            values = self.sfa(values, right)
        values = values * p[:, None]
        if self.geometry_evidence:
            # 空闲证据仅累加当前层之后的表面概率，包含超范围类。
            farther = probability[:, 1:].flip(1).cumsum(1).flip(1)
            free = farther.flatten(1).index_select(1, self.source)
            values = torch.cat((values, p[:, None], free[:, None]), dim=1)
            c += 2
        grid = values.new_zeros(b, c, 32 * DEPTH_BINS * 80)
        grid.index_add_(2, self.dest, values)
        if self.geometry_evidence:
            # 几何通道按穿过该体素的射线数平均，外观通道保留原来的累加。
            grid = torch.cat((grid[:, :-2], grid[:, -2:] / self.ray_count), dim=1)
        return grid.view(b, c * 32, DEPTH_BINS, 80)


# 在 1/4 图像网格上用相邻米制中心做软标签，范围外使用单独的类别。
def metric_depth_loss(logits, depth_z, trusted):
    z = depth_z[:, ::4, ::4].float()
    valid = trusted[:, ::4, ::4].bool() & torch.isfinite(z) & (z > 0)
    safe = torch.where(valid, z, 0.)
    overflow = safe >= DEPTH_BINS * DEPTH_STEP_M
    position = (safe / DEPTH_STEP_M - 0.5).clamp(0, DEPTH_BINS - 1)
    lo = position.long()
    hi = (lo + 1).clamp_max(DEPTH_BINS - 1)
    fraction = position - lo
    lo = lo.masked_fill(overflow, DEPTH_BINS)
    hi = hi.masked_fill(overflow, DEPTH_BINS)
    logp = logits.float().log_softmax(1)
    low = logp.gather(1, lo[:, None])[:, 0]
    high = logp.gather(1, hi[:, None])[:, 0]
    ce = -torch.lerp(low, high, fraction)
    return (ce * valid).sum() / valid.sum().clamp_min(1)


# 对边界两侧的有效射线同时监督累计概率，避免单方面提高量程内概率。
def range_boundary_loss(logits, depth_z, trusted):
    z = depth_z[:, ::4, ::4].float()
    valid = trusted[:, ::4, ::4].bool() & (z >= 1.2) & (z < 2.4)
    scores = logits.float()
    losses = []
    for i in (50, 54, 58, 62, 64):
        # 两侧概率的对数比。最后一个分界线右侧只剩超量程类。
        odds = torch.logsumexp(scores[:, i:], 1) - torch.logsumexp(scores[:, :i], 1)
        label = (z >= i * DEPTH_STEP_M).float()
        losses.append(torch.nn.functional.binary_cross_entropy_with_logits(odds, label, reduction="none"))
    return (torch.stack(losses).mean(0) * valid).sum() / valid.sum().clamp_min(1)


# 俯视列辅助损失。负样本必须看到了地面且整列未见障碍，正样本只取有障碍真值的高度。
def floor_column_loss(logits, target):
    score = logits[:, 2].float() - logits[:, :2].float().amax(1)
    obstacle = target == 2
    positive = obstacle.any(1)
    negative = (target == 1).any(1) & ~positive
    # 未观测高度永远不参与最大值，负样本保留可见的空闲和地面高度。
    valid = torch.where(positive[:, None], obstacle, target != 255)
    margin = score.masked_fill(~valid, -1e4).amax(1)
    error = torch.nn.functional.binary_cross_entropy_with_logits(
        margin, positive.float(), reduction="none")
    known = positive | negative
    return (error * known).sum() / known.sum().clamp_min(1)


class JointB(nn.Module):
    def __init__(self, cfg, camera, checkpoint):
        super().__init__()
        # 严格加载训练过的双目模型，替换 OCC 头时不改动原始双目代码。
        frontend = cfg.get("stereo_frontend", "small_x1")
        if frontend == "small_x1":
            source = Path(__file__).resolve().parents[1] / cfg["stereo_config"]
            stereo_cfg = yaml.safe_load(source.read_text(encoding="utf8"))
            self.stereo = Stereo(stereo_cfg)
            if checkpoint is not None:
                self.stereo.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
            match_channels, cost_channels = 32, stereo_cfg["cost_channels"][0]
            candidates = stereo_cfg["candidates"]
        else:
            from experiments.lightstereo.frontend import LightStereoFrontend

            self.stereo = LightStereoFrontend(frontend, checkpoint)
            match_channels = self.stereo.feature_channels
            cost_channels, candidates = self.stereo.cost_channels, self.stereo.candidates
        c = cfg["lift_channels"]
        self.context = nn.Conv2d(match_channels, c, 1)
        geometry = cfg.get("geometry_evidence", False)
        metric_depth = cfg.get("depth_net", False)
        direct = cfg.get("direct_disparity_lift", False)
        sfa = cfg.get("sfa")
        if sfa and (not metric_depth or geometry or direct or cfg.get("disparity_prior_weight")):
            raise ValueError("SFA 需要 3 cm DepthNet，使用独立投影配置")
        if sfa not in (None, "lss", "voxel"):
            raise ValueError(f"未知 SFA 方案 {sfa}")
        self.sfa = sfa
        if direct and not metric_depth:
            raise ValueError("双路投影需要启用 DepthNet")
        self.pool = (VoxelCenterSFA(camera) if sfa == "voxel" else
                     LeftLift(camera, metric_depth=metric_depth, geometry_evidence=geometry,
                              stereo_sfa=sfa == "lss", candidates=candidates))
        self.disparity_pool = LeftLift(camera, candidates=candidates) if direct else None
        lift_channels = c * (1 + direct) + 2 * geometry
        semantic_config = cfg.get("semantic")
        single_head = cfg.get("single_head", False)
        if single_head and (not semantic_config or len(semantic_config["classes"]) != 4
                            or semantic_config["classes"][0]["name"] != "floor"):
            raise ValueError("五类单头需要地面在首位的四类语义配置")
        self.head = BEVResNet18Head(lift_channels=lift_channels, channels=cfg["bev_channels"],
                                    semantic_classes=len(semantic_config["classes"]) if semantic_config else 0,
                                    single_head=single_head, middle_skip=cfg.get("middle_skip", False))
        if semantic_config:
            semantic_lookup = torch.full((256,), 255, dtype=torch.long)
            for idx, entry in enumerate(semantic_config["classes"]):
                source_ids = entry["ids"] if "ids" in entry else [entry["id"]]
                semantic_lookup[source_ids] = idx
            self.register_buffer("semantic_lookup", semantic_lookup, persistent=False)
            self.register_buffer("semantic_weights", torch.tensor(
                [entry["weight"] for entry in semantic_config["classes"]], dtype=torch.float32),
                persistent=False)
        self.depth_net = None
        self.depth_residual = None
        self.depth_left_features = cfg.get("depth_left_features", False)
        self.depth_use_disparity_prob = cfg.get("depth_use_disparity_prob", True)
        self.depth_cost_channels = cost_channels
        if metric_depth:
            cin = cost_channels + candidates * self.depth_use_disparity_prob
            self.depth_net = nn.Sequential(
                nn.Conv2d(cin, 32, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
                nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
                nn.Conv2d(32, DEPTH_BINS + 1, 1))
            if self.depth_left_features:
                # 保留原 96 路的初始权重。额外左图通道从零开始，仍可学习。
                with torch.random.fork_rng(devices=[]), torch.no_grad():
                    original = self.depth_net[0]
                    expanded = nn.Conv2d(cin + match_channels, 32, 1, bias=False)
                    expanded.weight.zero_()
                    expanded.weight[:, :cin].copy_(original.weight)
                    self.depth_net[0] = expanded
            # 原分布保留，新增的两层空间卷积只负责拟合深度 logits 的修正量。
            width = cfg.get("depth_residual", 0)
            if width:
                self.depth_residual = nn.Sequential(
                    nn.Conv2d(self.depth_net[0].in_channels, width, 1, bias=False),
                    nn.BatchNorm2d(width), nn.ReLU(),
                    nn.Conv2d(width, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU(),
                    nn.Conv2d(width, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU(),
                    nn.Conv2d(width, DEPTH_BINS + 1, 1))
                nn.init.zeros_(self.depth_residual[-1].weight)
                nn.init.zeros_(self.depth_residual[-1].bias)
        self.register_buffer("weights", torch.tensor(cfg["class_weights"], dtype=torch.float32))
        self.cfg = cfg
        self.bf = camera["K_rectified"][0][0] * camera["baseline_m"]
        prior_weight = cfg.get("disparity_prior_weight", 0.)
        if direct and prior_weight:
            raise ValueError("对照实验应单独启用双路投影或视差先验")
        self.disparity_prior = (
            DisparityPrior(self.bf, candidates, prior_weight)
            if self.depth_net is not None and prior_weight else None
        )
        self.frozen = cfg["freeze_epochs"] > 0
        self.train()

    def load_occ_initialization(self, checkpoint):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        weights = state["model"]
        if self.cfg.get("depth_ablation_same_start"):
            # 两组保留原有代价通道权重，概率通道从零开始学习。
            key = "depth_net.0.weight"
            if self.depth_use_disparity_prob:
                weights[key][:, self.depth_cost_channels:].zero_()
            else:
                weights[key] = weights[key][:, :self.depth_cost_channels].contiguous()
        if self.cfg.get("geometry_evidence") or self.disparity_pool is not None:
            # 新通道从零开始，初始化的占用预测与对照组相同。
            key = "head.fuse.0.weight"
            base = weights[key]
            expanded = base.new_zeros(self.head.fuse[0].weight.shape)
            expanded[:, :base.shape[1]] = base
            weights[key] = expanded
        # 继续微调已有单头或双头时，保留学到的分类层，不能再次分配子类权重。
        from_occ = ("head.semantic.weight" not in weights and
                    weights["head.classifier.weight"].shape[0] == 3 * self.head.heights)
        if from_occ and (self.head.single_head or self.cfg.get("head_ab_same_start")):
            # 把原障碍概率等分到三个子类，两组初始的表面 logits 也保持相同。
            for key in ("weight", "bias"):
                name = "head.classifier." + key
                base = weights[name].unflatten(0, (3, self.head.heights))
                expanded = base[[0, 1, 2, 2, 2]]
                if key == "bias":
                    expanded[2:] -= math.log(3)
                if self.head.single_head:
                    weights[name] = expanded.flatten(0, 1)
                else:
                    weights["head.semantic." + key] = expanded[1:].flatten(0, 1)
        elif self.head.semantic is not None:
            # 从已训练的 OCC 初始化共享层，只有新分类头使用随机初始值。
            for name, value in self.head.semantic.state_dict().items():
                weights.setdefault("head.semantic." + name, value)
        # 只补新建的旁路参数，原模型的其余维度仍由严格加载检查。
        if self.head.middle is not None:
            weights.setdefault("head.middle.weight", self.head.middle.weight.detach())
        if self.depth_residual is not None:
            for key, value in self.depth_residual.state_dict().items():
                weights.setdefault("depth_residual." + key, value)
        self.load_state_dict(weights)
        return state["epoch"]

    def train(self, mode=True):
        # 防止验证后调用 train() 意外更新冻结部分的 BN 统计。
        super().train(mode)
        self.stereo.requires_grad_(not self.frozen)
        if self.frozen:
            self.stereo.eval()
        return self

    def begin_epoch(self, epoch):
        self.frozen = epoch <= self.cfg["freeze_epochs"]
        self.train()

    def optimizer(self):
        # 从开始就注册两个参数组，阶段切换时无需重建优化器。
        occ = list(self.context.parameters()) + list(self.head.parameters())
        if self.depth_net is not None:
            occ.extend(self.depth_net.parameters())
        if self.depth_residual is not None:
            occ.extend(self.depth_residual.parameters())
        return torch.optim.AdamW([
            dict(params=occ, lr=self.cfg["occ_lr"], name="occ"),
            dict(params=self.stereo.parameters(), lr=0., name="stereo"),
        ], weight_decay=self.cfg["weight_decay"])

    def update_lr(self, optimizer, step, steps_per_epoch):
        # step 为从 0 开始的全局更新次数。解冻时只给双目分支重新预热。
        cfg = self.cfg
        start = cfg["freeze_epochs"] * steps_per_epoch
        end = cfg["epochs"] * steps_per_epoch
        warm = max(1, cfg["warmup_steps"])
        progress = max(0, step - start) / max(1, end - start - 1)
        floor = cfg["min_lr_ratio"]
        decay = floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2
        rates = {"occ": cfg["occ_lr"] * min(1., (step + 1) / warm), "stereo": 0.}
        if step >= start:
            rates["occ"] = cfg["joint_occ_lr"] * decay
            rates["stereo"] = cfg["joint_stereo_lr"] * decay * min(1., (step - start + 1) / warm)
        for group in optimizer.param_groups:
            group["lr"] = rates[group["name"]]

    def forward(self, left, right, mirror_bev=None):
        if self.depth_net is not None:
            output = self.stereo(left, right, return_cost_features=True,
                                 return_right_features=self.sfa is not None)
            logits, disp, _, fl, cost = output[:5]
            parts = [cost]
            if self.depth_use_disparity_prob or self.disparity_prior is not None:
                disparity_probability = logits.softmax(1)
            if self.depth_use_disparity_prob:
                parts.append(disparity_probability.to(cost.dtype))
            if self.depth_left_features:
                parts.append(fl.to(cost.dtype))
            inputs = torch.cat(parts, dim=1) if len(parts) > 1 else cost
            metric = self.depth_net(inputs)
            if self.depth_residual is not None:
                metric = metric + self.depth_residual(inputs)
            context = self.context(fl)
            right_context = self.context(output[5]) if self.sfa is not None else None
            if self.disparity_prior is not None:
                fused = self.disparity_prior(metric, disparity_probability)
                return self.classify(self.pool(context, fused), mirror_bev, logits, disp, fused, metric)
            bev = self.pool(context, metric, right_context)
            if self.disparity_pool is not None:
                # 两路共享左图特征，用各自的分布投影到同一体素网格。
                bev = torch.cat((bev, self.disparity_pool(context, logits)), dim=1)
            return self.classify(bev, mirror_bev, logits, disp, metric)
        logits, disp, _, fl = self.stereo(left, right, return_matching=True)
        return self.classify(self.pool(self.context(fl), logits), mirror_bev, logits, disp)

    def classify(self, bev, mirror_bev, *stereo_outputs):
        if mirror_bev is not None:
            bev = torch.where(mirror_bev[:, None, None, None], bev.flip(-1), bev)
        output = self.head(bev)
        if self.head.has_semantic:
            occupancy, semantic = output
            return occupancy, *stereo_outputs, semantic
        return output, *stereo_outputs

    def loss(self, output, target, depth_z=None, trusted=None, stereo_rows=None, semantic=None):
        # 仅对有效类别加权。三类 Lovasz 按批次中实际出现的类别求平均。
        occ, logits, disp = output[:3]
        ce = weighted_ce(occ, target, self.weights, 255)[0]
        overlap = lovasz(occ, target)
        total = ce + self.cfg["lovasz_weight"] * overlap
        aux = total.new_zeros(())
        if not self.frozen:
            # 使用全视野可信左目轴向深度，左右匹配越界和视差超范围由原损失屏蔽。
            valid = trusted.bool() & torch.isfinite(depth_z) & (depth_z > 0)
            if stereo_rows is not None:
                valid = valid & stereo_rows[:, :, None]
            gt = self.bf / depth_z.float().masked_fill(~valid, float("nan"))
            aux = disparity_loss(logits, disp, gt, self.cfg)[0]
            total = total + self.cfg["stereo_weight"] * aux
        parts = dict(wce=ce.detach(), lovasz=overlap.detach(), stereo=aux.detach())
        if self.depth_net is not None:
            depth_logits = output[-2] if self.head.has_semantic else output[-1]
            depth = metric_depth_loss(depth_logits, depth_z, trusted)
            total = total + self.cfg["depth_weight"] * depth
            parts["depth"] = depth.detach()
            if self.cfg.get("boundary_weight", 0):
                boundary = range_boundary_loss(depth_logits, depth_z, trusted)
                total = total + self.cfg["boundary_weight"] * boundary
                parts["boundary"] = boundary.detach()
        if self.cfg.get("floor_column_weight", 0):
            column = floor_column_loss(occ, target)
            total = total + self.cfg["floor_column_weight"] * column
            parts["floor_column"] = column.detach()
        if self.head.has_semantic:
            if self.head.single_head:
                # 地面由三类 OCC 监督。仅在已标注的障碍上计算条件分类，255 仍参与已知占用监督。
                known = (target == 2) & (semantic > 0) & (semantic != 255)
                subtype = (semantic - 1).masked_fill(~known, 255)
                semantic_loss = weighted_ce(output[-1][:, 1:], subtype, self.semantic_weights[1:], 255)[0]
            else:
                semantic_loss = weighted_ce(output[-1], semantic, self.semantic_weights, 255)[0]
            total = total + self.cfg["semantic"]["loss_weight"] * semantic_loss
            parts["semantic"] = semantic_loss.detach()
        return total, parts


# 先去除未知区域，避免排序时把未知体素计作背景；全空掩码返回可反传的零。
def lovasz(logits, target):
    valid = target != 255
    labels = target[valid]
    prob = logits.float().movedim(1, -1)[valid].softmax(-1)
    losses, present = [], []
    for k in range(prob.shape[1]):
        fg = (labels == k).float()
        errors, order = (prob[:, k] - fg).abs().sort(descending=True)
        ordered = fg[order]
        count = fg.sum()
        intersection = count - ordered.cumsum(0)
        union = count + (1 - ordered).cumsum(0)
        curve = 1 - intersection / union.clamp_min(1)
        grad = torch.cat((curve[:1], curve[1:] - curve[:-1]))
        losses.append((errors * grad).sum())
        present.append(count > 0)
    mask = torch.stack(present)
    return (torch.stack(losses) * mask).sum() / mask.sum().clamp_min(1)
