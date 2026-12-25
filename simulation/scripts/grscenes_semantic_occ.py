"""从 GRScenes 的实例与可信双目深度生成可见表面语义 OCC。"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np

from geometry import camera_extrinsics, depth_endpoints, fov_masks, make_labels

ROOT = Path(__file__).resolve().parents[1]
EYES = ('left', 'right')
ASSET = re.compile(r'/([A-Za-z0-9_]+)/model_([a-f0-9]{32})(?:_[0-9]+)?/', re.IGNORECASE)
LEGACY_PREFIX = re.compile(r'^(?:sm_|obj_)', re.IGNORECASE)
LEGACY_SUFFIX = re.compile(r'[_-]?\d.*$')


# 旧场景与新增道具只使用明确命名的实例，未知名称保留几何监督。
def named_category(path, aliases, allow_legacy):
    if not isinstance(path, str):
        return None, None
    match = ASSET.search(path)
    if match:
        category, asset = (part.lower() for part in match.groups())
        return ('door' if category.startswith('door_') else category), asset
    if allow_legacy:
        for part in reversed(path.split('/')[4:]):
            # 先按资产原名匹配，保留 WallA_6M 这类名称自带的尺寸。
            name = LEGACY_PREFIX.sub('', part.lower()).rstrip('_')
            if name in aliases:
                return name, None
            name = LEGACY_SUFFIX.sub('', name).rstrip('_')
            if name in aliases:
                return name, None
    return None, None


# 按源场景核对明确的零部件和资产 ID，只补未识别的实例。
def semantic_instance_rules(config, source_scene):
    paths = tuple(
        (class_id, re.compile(r'^/World/Scene/Environment/(?:' + pattern + r')(?:/|$)', re.IGNORECASE))
        for class_id, pattern in config.get('verified_semantic_instances', {}).get(source_scene, ())
    )
    assets = config.get('verified_semantic_assets', {}).get(source_scene, {})
    return paths, assets


def verified_instance_class(path, asset, rules, ignore):
    paths, assets = rules
    if asset in assets:
        return assets[asset]
    if isinstance(path, str):
        return next((class_id for class_id, pattern in paths if pattern.match(path)), ignore)
    return ignore


def convert(sample, source_scene, config, *, left_origin=False, mappings=None):
    # 从左右图实例路径恢复类别，保留无法可靠判定的像素为 255。
    meta = json.loads((sample / 'metadata.json').read_text())
    if mappings is None:
        mappings = json.loads((sample / 'annotation_mappings.json').read_text())
    intrinsics = np.asarray(meta['K_rectified'])
    transforms = (camera_extrinsics(meta['baseline_m'], left_origin=True) if left_origin
                  else np.asarray(meta['T_bev_from_optical']))
    ignore = config['ignore_index']
    names = {item['name']: item['id'] for item in config['classes']}
    aliases = {alias: item['id'] for item in config['classes'] for alias in item['source']}
    free_id = config.get('free_id')
    flat_carpets = config['verified_flat_carpets'].get(source_scene, {})
    legacy_carpet_planes = config.get('verified_legacy_carpet_planes', {}).get(source_scene, {})
    instance_rules = semantic_instance_rules(config, source_scene)
    result, depths, coarse = {}, [], []
    corrected = {}
    grid = meta['grid']
    with np.load(sample / 'depth.npz') as depth, np.load(sample / 'annotations.npz') as annotations:
        for eye_index, eye in enumerate(EYES):
            trusted = depth[eye + '_geometry_trusted']
            if left_origin:
                trusted &= depth[eye + '_depth_status'] == 1
            z = np.where(trusted, depth[eye + '_z_m'], np.nan)
            coarse_eye = depth[eye + '_surface_class'].copy()
            instance = annotations[eye + '_instance_id']
            labels = mappings[eye]['instance']['idToLabels']
            ids, inverse = np.unique(instance, return_inverse=True)
            class_lut = np.full(len(ids), ignore, np.uint8)
            flat_lut = np.full(len(class_lut), np.nan)
            tolerance_lut = np.zeros(len(class_lut))
            for index, ident in enumerate(ids):
                path = labels.get(str(ident))
                category, asset = named_category(path, aliases, free_id is not None)
                class_lut[index] = aliases.get(category, ignore)
                if class_lut[index] == ignore:
                    class_lut[index] = verified_instance_class(path, asset, instance_rules, ignore)
                if asset in flat_carpets:
                    class_lut[index] = names['carpet']
                    flat_lut[index] = flat_carpets[asset]
                    tolerance_lut[index] = config['flat_plane_tolerance_m']
                elif isinstance(path, str) and path in legacy_carpet_planes:
                    class_lut[index] = names['carpet']
                    flat_lut[index], tolerance_lut[index] = legacy_carpet_planes[path]
            semantic = class_lut[inverse].reshape(instance.shape)
            heights = flat_lut[inverse].reshape(instance.shape)
            valid = np.isfinite(z) & (z > .01)
            # 只修正已核验实例的平铺部分，起翘面照原几何类别保留。
            if np.isfinite(heights[valid]).any():
                world_points, _ = depth_endpoints(z, intrinsics, np.asarray(meta['T_world_from_optical'][eye_index]))
                on_plane = np.zeros(z.shape, bool)
                tolerance = tolerance_lut[inverse].reshape(instance.shape)
                on_plane[valid] = np.abs(world_points[:, 2] - heights[valid]) <= tolerance[valid]
                corrected[eye] = int((on_plane & (coarse_eye == 2)).sum())
                coarse_eye[on_plane] = 1
            floor_fallback = ((semantic != names['carpet']) if free_id is None else (semantic == ignore))
            semantic[(coarse_eye == 1) & floor_fallback] = names['floor']
            semantic[(coarse_eye != 1) & (semantic == names['floor'])] = ignore
            semantic[~valid] = ignore
            result[eye + '_semantic_class'] = semantic
            if free_id is not None:
                result[eye + '_carpet'] = semantic == names['carpet']
                result[eye + '_carpet_known'] = semantic != ignore
            depths.append(z)
            coarse.append(coarse_eye)

    # 左眼版从原始左右深度重投影。中点版沿用已归档的射线标签。
    if left_origin:
        occupancy, surface, evidence = make_labels(depths, coarse, intrinsics, transforms, grid)
        visible = fov_masks(intrinsics, transforms, grid, meta['image_size'])
        world_from_optical = np.asarray(meta['T_world_from_optical'])
        world_from_bev = world_from_optical[0] @ np.linalg.inv(transforms[0])
        if not np.allclose(world_from_bev[None] @ transforms, world_from_optical, rtol=0, atol=1e-8):
            raise ValueError(f'Inconsistent rectified camera poses for {sample.name}')
        result.update(occupancy=occupancy, evidence=evidence, fov_left=visible[0], fov_right=visible[1],
                      origin=np.asarray('rectified_left_camera'), T_bev_from_optical=transforms,
                      T_world_from_bev=world_from_bev, grid_minimum_m=np.asarray(grid['minimum_m']),
                      voxel_m=np.asarray(grid['voxel_m']))
    else:
        with np.load(sample / 'labels.npz') as labels:
            occupancy = labels['occupancy']
            surface = labels['surface_class']
            evidence = labels['evidence']
        if any(corrected.values()):
            new_occupancy, surface, new_evidence = make_labels(depths, coarse, intrinsics, transforms, grid)
            if not np.array_equal(occupancy, new_occupancy) or not np.array_equal(evidence, new_evidence):
                raise ValueError(f'Original ray geometry differs for {sample.name}')

    shape = tuple(grid['shape'])
    votes = np.zeros((max(names.values()) + 1, np.prod(shape)), np.int32)
    for eye, z, coarse_eye, transform in zip(EYES, depths, coarse, transforms):
        points, categories = depth_endpoints(z, intrinsics, transform, result[eye + '_semantic_class'])
        coarse_hits = coarse_eye[np.isfinite(z) & (z > .01)]
        cells = np.floor((points - grid['minimum_m']) / grid['voxel_m']).astype(np.int64)
        inside = ((cells >= 0) & (cells < shape)).all(axis=1) & (categories != ignore)
        coords = tuple(cells[inside].T)
        compatible = (surface[coords] == coarse_hits[inside]) & (occupancy[coords] == 1)
        flat = np.ravel_multi_index(coords, shape)[compatible]
        np.add.at(votes, (categories[inside][compatible], flat), 1)

    winner = votes.argmax(axis=0).astype(np.uint8)
    best = votes.max(axis=0)
    winner[(best == 0) | ((votes == best).sum(axis=0) != 1)] = ignore
    semantic_voxels = winner.reshape(shape)
    if free_id is not None:
        semantic_voxels[occupancy == 0] = free_id
        result.update(carpet=semantic_voxels == names['carpet'],
                      carpet_known=(occupancy == 1) & (semantic_voxels != ignore))
    result.update(semantic_class=semantic_voxels, surface_class=surface)
    return result, corrected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sample', type=Path)
    parser.add_argument('--source-scene')
    parser.add_argument('--audit-index', type=Path)
    parser.add_argument('--web-root', type=Path, default=ROOT / 'scene_library')
    parser.add_argument('--config', type=Path, default=ROOT / 'config/grscenes_semantic_occ.json')
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf8'))
    if args.sample:
        if not args.source_scene:
            parser.error('--sample requires --source-scene')
        rows = [(args.source_scene, args.sample)]
    elif args.audit_index:
        rows = []
        for entry in json.loads(args.audit_index.read_text()).values():
            report = json.loads((args.web_root / entry['report']).read_text())
            directories = report['raw_output']
            if isinstance(directories, str):
                directories = [directories]
            for view in report['views']:
                folder = next(Path(directory) / view['id'] for directory in directories
                              if (Path(directory) / view['id'] / 'integrity.json').exists())
                rows.append((entry['source'], folder))
    else:
        parser.error('Provide --sample or --audit-index')

    counts, coverage, corrected = Counter(), Counter(), Counter()
    for scene, sample in rows:
        result, change = convert(sample, scene, config)
        target = args.output / scene / sample.name
        target.mkdir(parents=True, exist_ok=True)
        with (target / 'semantic_occ.tmp').open('wb') as stream:
            np.savez_compressed(stream, **result)
        (target / 'semantic_occ.tmp').replace(target / 'semantic_occ.npz')
        classified = result['semantic_class'] != config['ignore_index']
        values, amounts = np.unique(result['semantic_class'][classified], return_counts=True)
        counts.update(dict(zip(map(int, values), map(int, amounts))))
        coverage.update(map(int, values))
        corrected.update(change)
    report = {'samples': len(rows), 'scenes': len({scene for scene, _ in rows}), 'classes': config['classes'],
              'voxel_counts': dict(counts), 'samples_with_class': dict(coverage), 'corrected_rug_pixels': dict(corrected)}
    (args.output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps({key: report[key] for key in ('samples', 'scenes', 'voxel_counts', 'corrected_rug_pixels')}), flush=True)


if __name__ == '__main__':
    main()
