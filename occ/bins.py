"""62 个米制深度桶，加近距与超范围类别；区间左闭右开。"""
import torch
from torch import nn


# 所有监督与投影共用同一份边界，避免网络和标签分桶不一致。
class DepthBins(nn.Module):
    def __init__(self, config):
        super().__init__()
        segments = config["depth"]["segments"]
        edges = []
        for i, (start, end, count) in enumerate(segments):
            if i and start != segments[i - 1][1]:
                raise ValueError("深度分段必须连续")
            edges.append(torch.linspace(start, end, count + 1)[:-1])
        edges = torch.cat((*edges, torch.tensor([segments[-1][1]])))
        self.register_buffer("edges", edges)
        self.register_buffer("centers", (edges[:-1] + edges[1:]) / 2)
        self.num_classes = len(edges) + 1
        self.ignore_index = config["depth"]["ignore_index"]

    # Z [B,H,W]；有限、正值且可信的像素才进入监督，天空/无返回不会当远处。
    def encode(self, z, trusted):
        target = torch.bucketize(z.contiguous(), self.edges, right=True)
        valid = trusted.bool() & torch.isfinite(z) & (z > 0)
        return target.masked_fill(~valid, self.ignore_index)

    # 保存明确的类别区间，方便检查 YAML 修改后的输出维度。
    def table(self):
        edges = self.edges.detach().cpu().tolist()
        rows = [{"class": 0, "range_m": [0, edges[0]], "meaning": "near"}]
        rows.extend({"class": i + 1, "range_m": [a, b], "meaning": "metric"}
                    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])))
        rows.append({"class": self.num_classes - 1, "range_m": [edges[-1], None], "meaning": "far"})
        return rows
