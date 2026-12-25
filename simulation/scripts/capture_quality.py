"""结合 RGB 与几何深度识别黑色场景空洞，保留真实黑色物体和阴影。"""
import json
from pathlib import Path
import re

import numpy as np
from scipy import ndimage

from grscenes_semantic_occ import named_category


ARCHITECTURE = re.compile(r'(^|[^a-z])(wall[a-z]*|closingwall|door[a-z]*|window[a-z]*|skirting|baseboard)(?=[^a-z]|$)', re.I)
FOREGROUND = {'chair', 'chairs', 'armchair', 'stool', 'table', 'desk', 'sofa', 'sofa_chair',
              'couch', 'bed', 'cabinet', 'bookshelf', 'shelf', 'rack', 'pallet', 'counter',
              'plant', 'plantpot', 'box', 'carton', 'bag', 'basket', 'trash', 'trashcan',
              'bottle', 'book', 'toy', 'washingmachine', 'refrigerator', 'toilet', 'sink'}
CABINET_FRAMING_CLASSES = {'cabinet', 'wall', 'walls', 'door'}


# 按连通面积判定，避免将抗锯齿边缘上的零星无返回误判为场景缺失。
def largest_component(mask):
    labels, count = ndimage.label(mask)
    if not count:
        return 0
    return int(np.bincount(labels.ravel())[1:].max())


# 颜色和深度联合检查，不把电视屏幕、黑色家具或有深度的阴影当成背景空洞。
def inspect_eye(rgb, depth, config):
    dark = np.max(rgb[..., :3], axis=2) <= config['black_max_rgb']
    no_geometry = ~np.isfinite(depth) | (depth <= 0)
    void = dark & no_geometry
    pixels = dark.size
    void_component = largest_component(void)
    dark_component = largest_component(dark)
    limit = max(config['minimum_void_component_pixels'],
                int(np.ceil(config['minimum_void_component_fraction'] * pixels)))
    reasons = []
    if void_component >= limit:
        reasons.append('black_background_without_geometry')
    if float(dark.mean()) > config['maximum_black_fraction']:
        reasons.append('nearly_entire_image_black')
    # 室内场景检查额外拒收画面下部的几何缺口，亮天空也不能绕过黑背景检查。
    lower_void=no_geometry.copy()
    lower_void[:round(depth.shape[0]*.55)]=False
    lower_component=largest_component(lower_void)
    if config.get('reject_lower_geometry_void',False) and lower_component>=limit:
        reasons.append('lower_image_geometry_void_regardless_of_colour')
    minimum_luma = config.get('minimum_median_luma')
    if minimum_luma is not None and np.median(rgb[..., :3] @ np.array([.2126, .7152, .0722])) < minimum_luma:
        reasons.append('dark_rgb')
    return {'reject': bool(reasons), 'reasons': reasons, 'black_fraction': float(dark.mean()),
            'black_void_fraction': float(void.mean()), 'largest_void_pixels': void_component,
            'largest_dark_fraction': dark_component / pixels,
            'lower_geometry_void_component_pixels':lower_component,
            'review_dark_geometry': dark_component / pixels >= config['review_dark_component_fraction']}


# 采集和离线清理共用同一套阈值，任意一眼异常就拒绝整个双目组。
def inspect_pair(colors, depths, config):
    eyes = {eye: inspect_eye(rgb, depth, config) for eye, rgb, depth in zip(
        ['left', 'right'], colors, depths)}
    return {'reject': any(value['reject'] for value in eyes.values()), 'eyes': eyes}


# 中央视野正对墙门且前方没有足够的物品时，渲染后直接拒收。
def inspect_wall_framing(instances, depths, quality):
    for instance, depth, eye in zip(instances, depths, quality['eyes'].values()):
        ids = instance['data']
        labels = instance['info']['idToLabels']
        seen, inverse = np.unique(ids, return_inverse=True)
        kind = np.zeros(len(seen), dtype=np.uint8)
        for i, ident in enumerate(seen):
            path = labels.get(str(ident))
            if not isinstance(path, str):
                continue
            category, _ = named_category(path, FOREGROUND, True)
            if category in FOREGROUND or path.startswith('/World/Scene/Edits/'):
                kind[i] = 2
            elif category in ('wall', 'door', 'window') or ARCHITECTURE.search(path):
                kind[i] = 1
        image_kind = kind[inverse].reshape(ids.shape)
        in_range = (depth > .01) & (depth <= 3.)
        wall = (image_kind == 1) & in_range
        foreground = (image_kind == 2) & in_range
        h, w = ids.shape
        center = np.s_[h // 4:3 * h // 4, w // 3:2 * w // 3]
        wall_fraction = float(wall.mean())
        central_wall = float(wall[center].mean())
        if ((wall_fraction >= .55 and foreground.mean() < .03)
                or (wall_fraction >= .30 and central_wall >= .55 and foreground[center].mean() < .04)):
            eye.update(reject=True, wall_fraction=wall_fraction, central_wall_fraction=central_wall)
            eye['reasons'].append('wall_or_door_framing')
            quality['reject'] = True


# 按资产合并柜体的各个门板，并将已核实的装饰板纳入墙面构图检查。
def cabinet_framing_fractions(instance, depth, flat, wall_like_assets):
    labels = instance['info']['idToLabels']
    categories = {'cabinet': [], 'wall': [], 'door': []}
    for ident, path in labels.items():
        category, asset = named_category(path, CABINET_FRAMING_CLASSES, True)
        if category == 'walls' or asset in wall_like_assets:
            category = 'wall'
        if category in categories:
            categories[category].append(int(ident))
    ids = instance['data']
    cabinet = float((flat & (depth > .01) & (depth <= 1.30) & np.isin(ids, categories['cabinet'])).mean())
    wall = float((flat & (depth > .01) & (depth <= 2.) & np.isin(
        ids, categories['wall'] + categories['door'])).mean())
    return cabinet, wall


def stereo_texture_settings(quality_config, scene_family):
    return {**quality_config['stereo_texture'],
            **quality_config.get('scene_stereo_texture', {}).get(scene_family, {})}


# 纯色拒收同时检查横向纹理和颜色覆盖；多种低纹理表面仍可提供场景结构。
def inspect_stereo_texture(colors, quality, config, depths=None, surfaces=None, instances=None):
    for index, (rgb, eye) in enumerate(zip(colors, quality['eyes'].values())):
        height, width = rgb.shape[:2]
        window = max(3, round(config['window_pixels_at_640'] * width / 640) | 1)
        gray = rgb[..., :3].astype(np.float32) @ np.array([.2126, .7152, .0722], dtype=np.float32)
        dx = np.abs(ndimage.sobel(gray, axis=1)) / 8.
        flat = ndimage.uniform_filter(dx, size=window) < config['minimum_horizontal_gradient']
        center = flat[height // 4:height - height // 4, width // 4:width - width // 4]
        largest = largest_component(flat) / flat.size
        center_fraction = float(center.mean())
        eye.update(low_texture_component_fraction=largest, low_texture_center_fraction=center_fraction)
        # 连成大片的无纹理墙即使有家具遮挡一部分，也不能靠少量边缘通过。
        if instances is not None and 'maximum_flat_wall_component_fraction' in config:
            instance = instances[index]
            wall_assets = config.get('wall_like_assets', ())
            low_texture_floor_assets = config.get('low_texture_floor_assets', ())
            wall_ids = []
            floor_ids = []
            architecture_ids, object_ids = [], []
            avoid_architecture = config.get('avoid_architecture_framing')
            aliases = CABINET_FRAMING_CLASSES | FOREGROUND | {'window'} if avoid_architecture else CABINET_FRAMING_CLASSES
            for ident, path in instance['info']['idToLabels'].items():
                category, asset = named_category(path, aliases, True)
                if category in ('wall', 'walls') or asset in wall_assets:
                    wall_ids.append(int(ident))
                elif asset in low_texture_floor_assets:
                    floor_ids.append(int(ident))
                elif avoid_architecture and category in FOREGROUND:
                    object_ids.append(int(ident))
                elif avoid_architecture and category in ('door', 'window'):
                    architecture_ids.append(int(ident))
            depth = depths[index]
            nearby = (depth > .01) & (depth <= config['wall_texture_distance_m'])
            ids = instance['data']
            wall = flat & nearby & np.isin(ids, wall_ids)
            if low_texture_floor_assets:
                # 这块浅色地面有轻微纹理和反光，直接检查表面掩码内的横向纹理。
                floor_fraction = float((flat & np.isin(ids, floor_ids)).mean())
                eye['marked_low_texture_floor_fraction'] = floor_fraction
                if floor_fraction >= config['maximum_low_texture_floor_fraction']:
                    eye['reasons'].append('dominant_marked_low_texture_floor')
                    eye['reject'] = quality['reject'] = True
            if avoid_architecture:
                # 按实际构图验收，墙门有纹理时也不能成为主体。
                roi = np.s_[height // 4:3 * height // 4, width // 4:3 * width // 4]
                architecture = np.isin(ids, wall_ids + architecture_ids) & nearby
                center_architecture = float(architecture[roi].mean())
                center_objects = float((np.isin(ids[roi], object_ids) & nearby[roi]).mean())
                eye.update(center_architecture_fraction=center_architecture, center_object_fraction=center_objects)
                if architecture.mean() >= .48 or (center_architecture >= .35 and center_objects < .10):
                    eye['reasons'].append('wall_or_door_dominates_scene')
                    eye['reject'] = quality['reject'] = True
            wall_component = largest_component(wall) / flat.size
            wall_fraction = float(wall.mean())
            eye.update(flat_wall_component_fraction=wall_component, flat_wall_fraction=wall_fraction)
            if (wall_component >= config['maximum_flat_wall_component_fraction']
                    or wall_fraction >= config['maximum_flat_wall_fraction']):
                eye['reasons'].append('large_contiguous_textureless_wall')
                eye['reject'] = quality['reject'] = True
            # 同时检查非墙类别的大片低纹理，允许带清楚结构的小块低纹理区域。
            if (largest >= config['maximum_flat_scene_component_fraction']
                    and center_fraction >= config['maximum_flat_scene_center_fraction']
                    and (flat & nearby).mean() >= config['minimum_flat_scene_depth_fraction']):
                eye['reasons'].append('large_contiguous_textureless_region')
                eye['reject'] = quality['reject'] = True
        median_color = np.median(rgb[::4, ::4, :3], axis=(0, 1)).astype(np.float32)
        color_distance = np.max(np.abs(rgb[..., :3] - median_color), axis=2)
        uniform_fraction = float((flat & (color_distance <= config['uniform_color_tolerance'])).mean())
        eye['uniform_low_texture_fraction'] = uniform_fraction
        # 亮到丢失纹理的区域单独检查，避免少量深色边缘让整图颜色检查漏掉。
        bright = rgb[..., :3].min(axis=2) >= config['bright_min_rgb']
        bright_flat = float((bright & flat).mean())
        eye['bright_low_texture_fraction'] = bright_flat
        if bright_flat >= config['maximum_bright_flat_fraction']:
            eye['reasons'].append('dominant_bright_low_stereo_texture')
            eye['reject'] = quality['reject'] = True
        if instances is not None and config.get('check_cabinet_framing'):
            cabinet, wall = cabinet_framing_fractions(
                instances[index], depths[index], flat, config.get('wall_like_assets', ()))
            eye.update(near_flat_cabinet_fraction=cabinet, near_flat_wall_fraction=wall)
            if (cabinet >= config.get('maximum_flat_cabinet_fraction', .64)
                    or (cabinet >= .30 and wall >= .18 and cabinet + wall >= .55)):
                eye['reasons'].append('dominant_flat_cabinet_or_wall')
                eye['reject'] = quality['reject'] = True
            max_wall = config.get('maximum_flat_wall_fraction')
            if max_wall is not None and wall >= max_wall:
                eye['reasons'].append('dominant_flat_wall_like_surface')
                eye['reject'] = quality['reject'] = True
        if (uniform_fraction >= config['minimum_uniform_color_fraction']
                and largest >= config['maximum_flat_component_fraction']
                and center_fraction >= config['maximum_flat_center_fraction']):
            eye['reasons'].append('dominant_low_stereo_texture')
            eye['reject'] = True
            quality['reject'] = True
        if depths is not None and 'close_surface_m' in config:
            depth = depths[index]
            floor = surfaces[index] == 1
            close = (depth > .01) & (depth < config['close_surface_m']) & ~floor
            flat_close = float((close & flat).mean())
            textured_floor = float((floor & ~flat).mean())
            textured_fraction = float((~flat).mean())
            eye.update(close_flat_fraction=flat_close, textured_floor_fraction=textured_floor,
                       textured_fraction=textured_fraction)
            # 柜门等近处平面可以低于纯色阈值，但占满视野时仍缺少双目匹配线索。
            near = (depth > .01) & (depth <= config['dominant_surface_distance_m']) & ~floor
            near_flat = float((near & flat).mean())
            eye['dominant_near_flat_fraction'] = near_flat
            if near_flat >= config['maximum_dominant_near_flat_fraction']:
                eye['reasons'].append('dominant_near_flat_surface')
                eye['reject'] = quality['reject'] = True
            if (flat_close >= config['maximum_close_flat_fraction']
                    and textured_floor < config['minimum_textured_floor_fraction']
                    and textured_fraction < config['minimum_textured_fraction']):
                eye['reasons'].append('close_flat_surface_limited_context')
                eye['reject'] = True
                quality['reject'] = True


def load_quality_config():
    path = Path(__file__).resolve().parents[1] / 'config/capture_quality.json'
    return json.loads(path.read_text(encoding='utf-8'))
