from torch.utils.data import DataLoader
from occ.data_b import Pairs
import torch
def loader(cfg, paths, train, depth, semantic=False):
    return DataLoader(Pairs(cfg["data"], paths, depth, semantic=semantic), batch_size=cfg["batch"],
                      shuffle=train, drop_last=train, num_workers=cfg["workers"] if train else 5,
                      pin_memory=True, persistent_workers=True, prefetch_factor=cfg["prefetch"])


def batches(source):
    stream = torch.cuda.Stream()
    current = torch.cuda.current_stream()
    previous = None
    for raw in source:
        if previous is not None:
            current.wait_stream(stream)
        with torch.cuda.stream(stream):
            pending = tuple(x.cuda(non_blocking=True) for x in raw)
            for x in pending:
                x.record_stream(current)
        if previous is not None:
            yield previous
        previous = pending
    current.wait_stream(stream)
    yield previous


# 俯视图只显示左眼可监督的网格。灰色未知、蓝绿色地面、橙色障碍。
def save(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


