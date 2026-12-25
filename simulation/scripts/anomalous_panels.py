"""已核实存在异常渲染的 GRScenes 板材。"""

import re

import numpy as np


PANEL_PATTERN = re.compile(r'/model_([a-f0-9]{32})(?:_\d+)?/')
MINIMUM_PANEL_FRACTION = .005
PANEL_ASSETS = frozenset({
    '5d02d364d91f19603675438bccab0758', '6328e1c5be9fa93316cc5328ebb77a19',
    'f8e858d20946b5049bdd5fd89fd88891', 'a4a84a97d35a057d71fe8527ae1400cf',
    'c4cc8eb68d963a9cc90eb33d586483bd', '33e09d18d6cda323006ac9bf751b0b93',
    'deaf427cb265ae86a4e48824e28c752b', 'aa646202c48f6e7ffcf53ba952cb7d88',
    'd48258b53951c59f40b42da2efda70a6', '92de8b3558f3ffdee2d76d4f5c13a445',
    '3cefe45f8e828ff0951101e6494cd148', 'c1613718f454ceeac81f7bfa0b0fc623',
    '725bf9e9ef5f68afaca346cce768198e',
})


def is_anomalous_panel(path):
    if not isinstance(path, str) or 'PlankModel' not in path:
        return False
    asset = PANEL_PATTERN.search(path)
    return asset is not None and asset[1] in PANEL_ASSETS


# 实例映射也包含未入镜网格，只统计实际出现在这一眼里的板材像素。
def panel_fraction(instance_ids, labels):
    seen, counts = np.unique(instance_ids, return_counts=True)
    pixels = sum(int(count) for ident, count in zip(seen, counts)
                 if is_anomalous_panel(labels.get(str(ident))))
    return pixels / instance_ids.size
