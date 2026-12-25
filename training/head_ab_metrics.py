"""单头和双头共用的端到端语义指标与固定召回率验证。"""
import torch


_CLASSES = ("floor", "fixed_structure", "furniture_equipment", "loose_items")
_BINS = 4096
_AREA = 0.03 ** 2


class HeadABMetrics:
    def __init__(self, device, semantic=True):
        # 混淆矩阵第 0 行和列表示空闲，后四类为已知表面。
        self.confusion = torch.zeros(25, dtype=torch.long, device=device) if semantic else None
        # 分别累计近端、远端、BEV 的正负样本和空帧的 BEV 分数。
        self.hist = torch.zeros((7, _BINS + 1), dtype=torch.long, device=device)
        self.empty_frames = torch.zeros((), dtype=torch.long, device=device)
        self.frames = 0

    @torch.no_grad()
    def update(self, occ_logits, sem_logits, gt, sem_gt):
        # 两组均先判占用，仅当判作障碍时再区分三个子类。
        if self.confusion is not None:
            occ = occ_logits.argmax(1)
            pred = torch.where(occ == 2, sem_logits[:, 1:].argmax(1) + 2, occ)
            target = torch.where(gt == 0, 0, sem_gt.long() + 1)
            known = (gt != 255) & (target < 5)
            index = target.masked_fill(~known, 0) * 5 + pred
            self.confusion.scatter_add_(0, index.flatten(), known.long().flatten())

        # 沿用 score_occ_geometry 的分数量化，验证过程中无需回传整批预测。
        logits = occ_logits.float()
        margin = logits[:, 2] - torch.maximum(logits[:, 0], logits[:, 1])
        score = (margin.sigmoid() * _BINS).long()
        valid, positive = gt != 255, gt == 2
        bev_score = score.masked_fill(~valid, 0).amax(1)
        bev_positive = positive.any(1)
        # 从第 50 格开始为 1.5 m 及以远。每组正负样本用一次固定长度散射统计。
        for rows, values, pos, mask in (
            (self.hist[:2], score[:, :, :50], positive[:, :, :50], valid[:, :, :50]),
            (self.hist[2:4], score[:, :, 50:], positive[:, :, 50:], valid[:, :, 50:]),
            (self.hist[4:6], bev_score, bev_positive, valid.any(1)),
        ):
            indices = values + (~pos).long() * (_BINS + 1)
            rows.view(-1).scatter_add_(0, indices.flatten(), mask.long().flatten())
        empty = ~bev_positive.flatten(1).any(1)
        self.empty_frames += empty.sum()
        self.frames += len(gt)
        self.hist[6].scatter_add_(0, bev_score.flatten(), empty.long()[:, None, None]
                                  .expand_as(bev_score).flatten())

    def compute(self, threshold_index=None):
        # 空闲不参与四类均值，但误报到表面或误判为空闲都计入对应类别的并集。
        result = {}
        if self.confusion is not None:
            matrix = self.confusion.view(5, 5).double().cpu()
            tp = matrix.diag()[1:]
            union = matrix.sum(0)[1:] + matrix.sum(1)[1:] - tp
            iou = tp / union.clamp_min(1)
            result = {f"joint_semantic_iou/{k}": float(v) for k, v in zip(_CLASSES, iou)}
            result["joint_semantic_miou"] = float(iou.sum() / (union > 0).sum().clamp_min(1))

        # 全验证集选最接近 85% 障碍召回率的单个阈值，远端和 BEV 共用该阈值。
        hist = self.hist.flip(1).cumsum(1).flip(1).cpu()
        hist[:2] += hist[2:4]
        positive, far_positive, bev_positive = hist[::2, 0].tolist()[:3]
        recall = hist[0, 1:].double() / max(1, positive)
        # 在独立测试集上固定使用验证集阈值。
        threshold = threshold_index or (recall - 0.85).abs().argmin().item() + 1
        tp, fp, far_tp, far_fp, bev_tp, bev_fp, empty_fp = hist[:, threshold].tolist()
        empty = self.empty_frames.item()
        result.update(
            matched85_threshold=threshold / _BINS,
            matched85_recall=tp / max(1, positive),
            matched85_precision=tp / max(1, tp + fp),
            matched85_obstacle_iou=tp / max(1, positive + fp),
            matched85_far_iou=far_tp / max(1, far_positive + far_fp),
            matched85_bev_iou=bev_tp / max(1, bev_positive + bev_fp),
            matched85_fp_area=bev_fp * _AREA / max(1, self.frames),
            matched85_empty_fp_area=empty_fp * _AREA / max(1, empty),
            matched85_empty_frames=empty,
        )
        return result
