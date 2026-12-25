"""B 方案的三级 BEV 编码器，输入按 [通道, 高度] 折叠，平面轴序为前向、左向。"""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.resnet import BasicBlock


# BEV Fuse 和多尺度融合共用的二维卷积。
def _conv(cin, cout, kernel):
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


# 每级两个 ResNet-18 BasicBlock，降采样仅在第二、三级首块执行。
def _stage(cin, cout, stride):
    shortcut = None
    if stride != 1 or cin != cout:
        shortcut = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False),
                                 nn.BatchNorm2d(cout))
    return nn.Sequential(BasicBlock(cin, cout, stride, shortcut), BasicBlock(cout, cout))


class BEVResNet18Head(nn.Module):
    def __init__(self, lift_channels=16, heights=32, classes=3,
                 channels=(64, 128, 256), neck_channels=64, semantic_classes=0,
                 single_head=False, middle_skip=False):
        super().__init__()
        self.single_head = single_head
        self.has_semantic = semantic_classes > 0
        self.heights = heights
        self.classes = 1 + semantic_classes if single_head else classes
        c1, c2, c3 = channels
        # 保留 3 cm 原始网格，省去图像分类网络入口的下采样和池化。
        self.fuse = _conv(lift_channels * heights, c1, 1)
        self.layer1 = _stage(c1, c1, 1)
        self.layer2 = _stage(c1, c2, 2)
        self.layer3 = _stage(c2, c3, 2)
        # 参照 FPN_LSS 融合首尾两级，先压缩通道再用空间卷积细化。
        self.neck = nn.Sequential(_conv(c1 + c3, neck_channels, 1),
                                  _conv(neck_channels, neck_channels, 3))
        # 可选的 6 cm 尺度旁路，先投影再上采样。零初始化时首尾两级融合完全不变。
        self.middle = nn.Conv2d(c2, neck_channels, 1, bias=False) if middle_skip else None
        if self.middle is not None:
            nn.init.zeros_(self.middle.weight)
        self.classifier = nn.Conv2d(neck_channels, self.classes * heights, 1)
        self.semantic = (nn.Conv2d(neck_channels, semantic_classes * heights, 1)
                         if semantic_classes and not single_head else None)

    def forward(self, bev):
        # [B,512,64,80] → [B,64,64,80] → [B,128,32,40] → [B,256,16,20]
        fine = self.layer1(self.fuse(bev))
        middle = self.layer2(fine)
        coarse = self.layer3(middle)
        context = F.interpolate(coarse, size=fine.shape[-2:], mode="bilinear",
                                align_corners=False)
        concat = torch.cat((fine, context), dim=1)
        if self.middle is None:
            feature = self.neck(concat)
        else:
            skip = F.interpolate(self.middle(middle), size=fine.shape[-2:], mode="bilinear",
                                 align_corners=False)
            feature = self.neck[1](self.neck[0](concat) + skip)
        # 通道编号为 class * heights + z。单头直接输出空闲、地面和三类障碍。
        occupancy = self.classifier(feature).unflatten(1, (self.classes, self.heights))
        if self.single_head:
            # 在概率空间将障碍子类相加，保留现有三类 OCC 接口。语义只是同一张量的切片。
            surface = occupancy[:, 1:]
            obstacle = torch.logsumexp(occupancy[:, 2:].float(), dim=1, keepdim=True)
            return torch.cat((occupancy[:, :2].float(), obstacle), dim=1), surface
        if self.semantic is None:
            return occupancy
        return occupancy, self.semantic(feature).unflatten(1, (-1, self.heights))
