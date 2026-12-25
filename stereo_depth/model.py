"""双目像素视差模型。所有候选值均以输入图像素表示。"""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import (MobileNet_V2_Weights, ResNet34_Weights,
                                mobilenet_v2, resnet34)


# 普通二维卷积块，BN 可以在部署时融合。
def conv(a, b, k=3):
    return nn.Sequential(nn.Conv2d(a, b, k, padding=k//2, bias=False),
                         nn.BatchNorm2d(b), nn.ReLU(inplace=True))


# 解码时对齐跳连尺寸，360 行输入无需补齐。
def resize(x, target):
    return F.interpolate(x, size=target.shape[-2:], mode="bilinear", align_corners=False)


# LightStereo 式倒残差块。线性投影后仅在形状一致时加恒等跳连。
class CostInvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expansion):
        super().__init__()
        hidden = in_channels * expansion
        self.expand = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden), nn.ReLU6(inplace=True))
        self.spatial = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, stride=stride, padding=1, groups=hidden, bias=False),
            nn.BatchNorm2d(hidden), nn.ReLU6(inplace=True))
        self.project = nn.Sequential(
            nn.Conv2d(hidden, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels))
        self.residual = stride == 1 and in_channels == out_channels

    def forward(self, x):
        y = self.project(self.spatial(self.expand(x)))
        return x + y if self.residual else y


# 左图多尺度条形卷积生成逐位置、逐通道系数，直接乘到代价特征上。
class MSCA(nn.Module):
    def __init__(self, image_channels, cost_channels):
        super().__init__()
        self.project = nn.Conv2d(image_channels, cost_channels, 1)
        self.branches = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(cost_channels, cost_channels, (1, k), padding=(0, k//2), groups=cost_channels),
                nn.Conv2d(cost_channels, cost_channels, (k, 1), padding=(k//2, 0), groups=cost_channels),
            ) for k in (7, 11, 21)
        )
        self.mix = nn.Conv2d(cost_channels, cost_channels, 1)

    def forward(self, cost, left):
        context = self.project(left)
        attention = context
        for branch in self.branches:
            attention = attention + branch(context)
        attention = self.mix(attention)
        # 代价 U-Net 在右侧和底部补齐，左图系数保持原网格对齐。
        attention = F.pad(attention, (0, cost.shape[-1] - left.shape[-1],
                                      0, cost.shape[-2] - left.shape[-2]))
        return cost * attention


# 为每个 4×4 子像素预测九个邻居的权重，固定卷积负责提取邻居。
class SpatialUpsampling(nn.Module):
    def __init__(self, matching_channels):
        super().__init__()
        self.mask = nn.Sequential(conv(matching_channels + 32, 32),
                                  nn.Conv2d(32, 9 * 16, 1))
        nn.init.zeros_(self.mask[-1].weight)
        nn.init.zeros_(self.mask[-1].bias)
        self.register_buffer("neighbors", torch.eye(9).reshape(9, 1, 3, 3), persistent=False)

        # 初始权重接近当前网格的双线性插值，并给每个邻居保留可学习的权重。
        offset = torch.arange(4, dtype=torch.float32) / 4
        axis = torch.stack((torch.zeros_like(offset), 1 - offset, offset))
        prior = (axis[:, None, :, None] * axis[None, :, None, :]).reshape(1, 9, 4, 4, 1, 1)
        self.register_buffer("prior", prior.clamp_min(0.001).log(), persistent=False)

    def forward(self, disparity, matching, left, size):
        batch, _, height, width = disparity.shape
        mask = self.mask(torch.cat((matching, left), dim=1)).reshape(batch, 9, 4, 4, height, width)
        # 在 FP32 中加权。边界复制延续原视差场的边缘坐标约定。
        with torch.autocast(disparity.device.type, enabled=False):
            weights = (mask.float() + self.prior).softmax(1)
            neighbors = F.conv2d(F.pad(disparity, (1, 1, 1, 1), mode="replicate"), self.neighbors)
            full = (weights * neighbors[:, :, None, None]).sum(1)
        full = full.permute(0, 3, 1, 4, 2).reshape(batch, 4 * height, 4 * width)
        return full[:, :size[0], :size[1]]


# 在 1/4 网格共享一个 ConvGRU。每轮根据当前分布更新全部候选的 logits。
class LogitRefinement(nn.Module):
    def __init__(self, bins, hidden, iterations, matching_channels=32):
        super().__init__()
        self.iterations = iterations
        self.context = nn.Conv2d(matching_channels + 32, hidden, 3, padding=1)
        self.disparity = conv(bins + 1, 16, 1)
        self.gates = nn.Conv2d(2 * hidden + 16, 2 * hidden, 3, padding=1)
        self.candidate = nn.Conv2d(2 * hidden + 16, hidden, 3, padding=1)
        self.delta = nn.Conv2d(hidden, bins, 1)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, logits, matching, left, valid, disparities):
        context = self.context(torch.cat((matching, left), 1)).tanh()
        hidden = context
        outputs = [logits]
        for _ in range(self.iterations):
            probability = logits.softmax(1)
            mean = (probability * disparities).sum(1, keepdim=True)
            motion = self.disparity(torch.cat((probability, mean / (4 * (logits.shape[1] - 1))), 1))
            inputs = torch.cat((context, motion), 1)
            reset, update = self.gates(torch.cat((hidden, inputs), 1)).sigmoid().chunk(2, 1)
            proposal = self.candidate(torch.cat((reset * hidden, inputs), 1)).tanh()
            hidden = torch.lerp(hidden, proposal, update)
            logits = (logits + self.delta(hidden).float()).masked_fill(~valid, -1e9)
            outputs.append(logits)
        return outputs


# MobileNetV2 取四尺度，ResNet34 对照取前三个阶段。两者都输出 32×90×160 匹配特征。
class Stereo(nn.Module):
    def __init__(self, cfg, pretrained=False, zipdepth_pretrained=False):
        super().__init__()
        self.backbone = cfg.get("backbone", "mobilenet_v2")
        if self.backbone == "resnet34":
            weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
            base = resnet34(weights=weights)
            self.encoder = nn.ModuleDict({
                "stem": nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool),
                "layer1": base.layer1,
                "layer2": base.layer2,
                "layer3": base.layer3,
            })
            self.top = nn.Identity()
            self.skip16 = conv(256, 128, 1)
            self.skip8, self.skip4 = conv(128, 64, 1), conv(64, 32, 1)
            context_channels = (32, 128, 256)
        else:
            weights = MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None
            self.encoder = mobilenet_v2(weights=weights).features[:17]
            self.top, self.skip16 = conv(160, 128, 1), conv(96, 128, 1)
            self.skip8, self.skip4 = conv(32, 64, 1), conv(24, 32, 1)
            context_channels = (32, 32, 96)
        self.decode8 = nn.Sequential(conv(192, 64), conv(64, 64))
        self.decode4 = nn.Sequential(conv(96, 32), conv(32, 32))
        self.groups, self.bins = cfg["groups"], cfg["candidates"]
        self.group_abs_diff = cfg.get("group_abs_diff", False)
        score_channels = self.groups * self.bins
        # 原版在入口拼接左图特征，MSCA 在三个编码尺度分别调制代价特征。
        fine, middle, coarse = cfg.get("cost_channels", (32, 48, 64))
        use_msca = cfg.get("msca", False)
        self.msca_fused_context = use_msca and cfg.get("msca_fused_context", False)
        if self.msca_fused_context:
            context_channels = (32, 64, 128)
        stem_channels = score_channels * (1 + self.group_abs_diff) + (0 if use_msca else 32)
        expansion = cfg.get("cost_inverted_expansion")
        if expansion is not None:
            # 旧版标量只控制两个下采样阶段，保持小模型的参数名和入口倍率。
            ratios = (1, expansion, expansion) if isinstance(expansion, int) else expansion
            blocks = cfg.get("cost_blocks", [1, 2, 2])
            if len(blocks) != 3 or len(ratios) != 3 or min(*blocks, *ratios) < 1:
                raise ValueError("代价聚合需要三个尺度的正整数块数和扩展倍率")

            # 每级首块计入总块数，后续块保持通道和空间尺寸。
            def stage(index, cin, cout, stride):
                ratio = ratios[index]
                # 入口以 128 通道相关体为输入，可单独设置首块倍率。
                first_ratio = cfg.get("cost_stem_expansion", ratio) if index == 0 else ratio
                first = CostInvertedResidual(cin, cout, stride, first_ratio)
                if index == 0 and blocks[index] == 1:
                    return first
                return nn.Sequential(first, *(
                    CostInvertedResidual(cout, cout, 1, ratio)
                    for _ in range(blocks[index] - 1)))

            self.stem = stage(0, stem_channels, fine, 1)
            self.down1 = stage(1, fine, middle, 2)
            self.down2 = stage(2, middle, coarse, 2)
        else:
            self.stem = conv(stem_channels, fine, 1)
            self.down1 = nn.Sequential(nn.Conv2d(fine, middle, 2, 2), nn.ReLU(), conv(middle, middle))
            self.down2 = nn.Sequential(nn.Conv2d(middle, coarse, 2, 2), nn.ReLU(), conv(coarse, coarse))
        self.up1, self.up0 = conv(coarse + middle, middle), conv(middle + fine, fine)
        self.head = nn.Conv2d(fine, self.bins, 1)
        self.upsampler = SpatialUpsampling(fine) if cfg.get("spatial_upsampling") else None
        gru = cfg.get("logit_gru")
        self.refiner = LogitRefinement(self.bins, gru["hidden"], gru["iterations"], fine) if gru else None
        self.msca = nn.ModuleList(MSCA(image, cost) for image, cost in
                                  zip(context_channels, (fine, middle, coarse))) if use_msca else None
        self.zipdepth_scale = cfg.get("zipdepth_scale")
        self.zipdepth_prior = None
        if self.zipdepth_scale is not None:
            if not self.msca_fused_context or self.zipdepth_scale not in (8, 16):
                raise ValueError("ZipDepth requires fused MSCA guidance at scale 8 or 16")
            from zipdepth_prior import ZipDepthPrior

            weights = cfg["zipdepth_weights"] if zipdepth_pretrained else None
            self.zipdepth_prior = ZipDepthPrior(self.zipdepth_scale, weights)

    # MSCA 可取各尺度的解码融合特征。旧配置仍可加载编码器引导版的权重。
    def features(self, images, return_context=False):
        if self.backbone == "resnet34":
            stem = self.encoder["stem"](images)
            s4 = self.encoder["layer1"](stem)
            s8 = self.encoder["layer2"](s4)
            s16 = self.encoder["layer3"](s8)
            fused16 = self.skip16(s16)
        else:
            skips = []
            for i, layer in enumerate(self.encoder):
                images = layer(images)
                if i in (3, 6, 13, 16):
                    skips.append(images)
            s4, s8, s16, top = skips
            fused16 = resize(self.top(top), s16) + self.skip16(s16)
        fused8 = self.decode8(torch.cat((resize(fused16, s8), self.skip8(s8)), 1))
        matching = self.decode4(torch.cat((resize(fused8, s4), self.skip4(s4)), 1))
        if return_context:
            if self.msca_fused_context:
                return matching, fused8, fused16
            return matching, s8, s16
        return matching

    # 左图坐标为基准，相关体 [B,G,D,H,W] 的通道顺序为 g*D+k。
    def forward(self, left, right, return_matching=False, return_stages=False, refine=True,
                return_cost_features=False, return_right_features=False):
        images = torch.cat((left, right))
        if self.msca is None:
            pair_features = self.features(images)
        else:
            pair_features, context8, context16 = self.features(images, return_context=True)
            left8, left16 = context8[:left.shape[0]], context16[:left.shape[0]]
            if self.zipdepth_scale == 8:
                left8 = self.zipdepth_prior(left, left8)
            elif self.zipdepth_scale == 16:
                left16 = self.zipdepth_prior(left, left16)
        fl, fr = pair_features.chunk(2)
        b, c, h, w = fl.shape
        shape = (b, self.groups, c//self.groups, h, w)
        raw_left = fl.float().reshape(shape)
        raw_right = fr.float().reshape(shape)
        l = F.normalize(raw_left, dim=2)
        r = F.normalize(raw_right, dim=2)
        correlations = []
        differences = []
        for k in range(self.bins):
            corr = (l[..., k:] * r[..., :w-k]).sum(2)
            correlations.append(F.pad(corr, (k, 0)))
            if self.group_abs_diff:
                # 原始幅值差保留归一化相关丢掉的幅度信息，每组八通道取均值。
                diff = (raw_left[..., k:] - raw_right[..., :w-k]).abs().mean(2)
                differences.append(F.pad(diff, (k, 0)))
        cost = torch.stack(correlations, 2).flatten(1, 2).to(fl.dtype)
        parts = (cost, fl) if self.msca is None else (cost,)
        if self.group_abs_diff:
            diff_cost = torch.stack(differences, 2).flatten(1, 2).to(fl.dtype)
            parts = (*parts, diff_cost)
        x = torch.cat(parts, 1) if len(parts) > 1 else cost
        # 640×360 输入补齐后的代价网格：[B,64,92,160] → [B,96,46,80] → [B,128,23,40]。
        a = self.stem(F.pad(x, (0, (-w)%4, 0, (-h)%4)))
        if self.msca is not None:
            a = self.msca[0](a, fl)
        m = self.down1(a)
        if self.msca is not None:
            m = self.msca[1](m, left8)
        d = self.down2(m)
        if self.msca is not None:
            d = self.msca[2](d, left16)
        m = self.up1(torch.cat((F.interpolate(d, scale_factor=2), m), 1))
        a = self.up0(torch.cat((F.interpolate(m, scale_factor=2), a), 1))
        matching = a[..., :h, :w]
        logits = self.head(a)[..., :h, :w].float()
        k = torch.arange(self.bins, device=left.device)[None, :, None, None]
        valid = torch.arange(w, device=left.device) >= k
        logits = logits.masked_fill(~valid, -1e9)
        stages = self.refiner(logits, matching, fl, valid, 4*k) if refine and self.refiner is not None else [logits]
        size = left.shape[-2:]

        def upsample(disparity):
            if self.upsampler is not None:
                return self.upsampler(disparity, matching, fl, size)
            return full_resolution(disparity, size)

        if return_stages:
            return tuple(
                (scores, upsample((scores.softmax(1) * (4*k)).sum(1, keepdim=True)))
                for scores in stages
            )
        logits = stages[-1]
        disp = (logits.softmax(1) * (4*k)).sum(1, keepdim=True)
        if return_cost_features:
            if return_right_features:
                return logits, upsample(disp), disp, fl, matching, fr
            return logits, upsample(disp), disp, fl, matching
        if return_matching:
            return logits, upsample(disp), disp, fl
        return logits, upsample(disp)


# 网格节点位于 0,4,8,…，先复制末端再插值并裁去外延区域。
def full_resolution(disp, size):
    h, w = disp.shape[-2:]
    padded = F.pad(disp, (0, 1, 0, 1), mode="replicate")
    full = F.interpolate(padded, size=(4*h+1, 4*w+1), mode="bilinear", align_corners=True)
    return full[:, 0, :size[0], :size[1]]


# 连续回归与相邻桶软标签交叉熵共享同一预测头。
def losses(logits, disp, gt, cfg):
    n = logits.shape[1]
    u = torch.arange(gt.shape[-1], device=gt.device)
    finite = torch.isfinite(gt) & (gt >= 0)
    valid = finite & (gt <= (n-1)*4) & (gt <= u)
    safe = torch.where(valid, gt, 0.)
    reg = F.smooth_l1_loss(disp, safe, beta=cfg["beta_px"], reduction="none")
    reg = (reg*valid).sum()/valid.sum().clamp_min(1)
    grid = safe[:, ::4, ::4]/4
    lo = grid.long()
    hi = (lo+1).clamp_max(n-1)
    frac = grid-lo
    mask = valid[:, ::4, ::4] & ((hi <= u[::4]//4) | (frac == 0))
    logp = logits.log_softmax(1)
    ce = -(1-frac)*logp.gather(1, lo[:, None])[:, 0] - frac*logp.gather(1, hi[:, None])[:, 0]
    ce = (ce*mask).sum()/mask.sum().clamp_min(1)
    return cfg["reg_weight"]*reg + cfg["ce_weight"]*ce, reg, ce, valid
