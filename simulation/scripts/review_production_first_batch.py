"""复查首批归档的双目几何、可见体素和画面质量。"""

import argparse
from collections import Counter
from contextlib import nullcontext
import json
from pathlib import Path

import numpy as np
from PIL import Image

from archive_utils import verify_integrity
from capture_quality import inspect_pair, inspect_stereo_texture, load_quality_config, stereo_texture_settings


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/production_v1'
EYES = ('left', 'right')


# 只比较右眼应该看得到的点，排除右眼近处几何遮挡和欠采样边缘。
def stereo_agreement(left, right, intrinsic, baseline):
    rows, columns = np.mgrid[2:left.shape[0] - 2:6, 2:left.shape[1] - 2:6]
    depth = left[rows, columns]
    valid = np.isfinite(depth) & (depth > .1) & (depth < 10.)
    rows, columns, depth = rows[valid], columns[valid], depth[valid]
    projected = np.rint(columns - intrinsic[0, 0] * baseline / depth).astype(int)
    inside = (projected >= 1) & (projected < right.shape[1] - 1)
    rows, projected, depth = rows[inside], projected[inside], depth[inside]
    profile = right[rows[:, None], projected[:, None] + np.array([-1, 0, 1])]
    tolerance = .015 + .025 * depth[:, None]
    eligible = np.isfinite(profile).all(axis=1) & (profile > 0).all(axis=1)
    close = np.any(np.abs(profile - depth[:, None]) <= tolerance, axis=1)
    occluded = np.all(profile < depth[:, None] - tolerance, axis=1)
    comparable = eligible & ~occluded
    count = int(comparable.sum())
    return count, float(close[comparable].mean()) if count else None


# 检查训练标签保留原始深度，语义未知和几何未知各自使用对应掩码。
# 只排除两眼都缺物品且至少一眼由墙、门或窗主导的画面。
def composition_reject(semantics, depths, settings):
    walls, objects = [], []
    for visible, depth in zip(semantics, depths):
        in_range = depth <= settings['architecture_distance_m']
        walls.append((np.isin(visible, [3, 4, 5]) & in_range).mean())
        objects.append((np.isin(visible, [7, 8, 9, 10]) & in_range).mean())
    return (max(walls) >= settings['architecture_max_fraction']
            and max(objects) < settings['minimum_object_fraction'])


def inspect_sample(sample, quality, expected_calibration, *, composition=None):
    verify_integrity(sample)
    metadata = json.loads((sample / 'metadata.json').read_text(encoding='utf-8'))
    width, height = metadata['image_size']
    intrinsic = np.asarray(metadata['K_rectified'])
    pair_transform = np.asarray(metadata['T_bev_from_optical'])
    baseline = metadata['baseline_m']
    separation = pair_transform[0, :3, 3] - pair_transform[1, :3, 3]
    grid = metadata['grid']
    if ((width, height) != (640, 360) or baseline <= 0 or intrinsic[0, 0] <= 0
            or not np.allclose(pair_transform[0, :3, :3], pair_transform[1, :3, :3])
            or not np.allclose(separation, [0., baseline, 0.])
            or metadata['calibration_source_sha256'] != expected_calibration
            or not metadata['timestamp']['synchronized_eyes']
            or metadata['depth_clipped_to_model_range']
            or tuple(grid['shape']) != (100, 100, 32)
            or not np.isclose(grid['voxel_m'], .03)):
        raise ValueError('calibration_or_grid')
    image = [np.asarray(Image.open(sample / f'{eye}.png').convert('RGB')) for eye in EYES]
    # 单独保留左眼 BEV 的样本在同一个文件中提供几何与语义。
    midpoint = sample / 'labels.npz'
    geometry_path = midpoint if midpoint.is_file() else sample / 'bev_left_origin.npz'
    semantic_path = sample / 'semantic_occ.npz' if midpoint.is_file() else geometry_path
    with np.load(sample / 'depth.npz') as raw, np.load(geometry_path) as coarse, (
            nullcontext(coarse) if semantic_path == geometry_path else np.load(semantic_path)) as semantic:
        depths = [raw[f'{eye}_z_m'] for eye in EYES]
        if any(depth.shape != (height, width) or depth.dtype != np.float32 for depth in depths):
            raise ValueError('depth_format')
        geometry = [np.where(raw[f'{eye}_geometry_trusted'], depth, np.nan)
                    for eye, depth in zip(EYES, depths)]
        occupancy, evidence = coarse['occupancy'], coarse['evidence']
        surface, classes = semantic['surface_class'], semantic['semantic_class']
        if (occupancy.shape != tuple(grid['shape'])
                or not np.array_equal(occupancy == 255, evidence == 0)
                or not np.array_equal(occupancy == 0, classes == 0)
                or np.any((occupancy == 255) & (classes != 255))
                or np.any((occupancy == 1) & ~np.isin(surface, [1, 2, 255]))
                or not np.array_equal(semantic['carpet'], classes == 2)
                or np.any(semantic['carpet'] & ~semantic['carpet_known'])):
            raise ValueError('occupancy_or_semantic_masks')
        with (np.load(sample / 'appearance_depth.npz') if metadata['geometric_annotation_pass']
              else nullcontext(raw)) as appearance:
            appearance_depth = [appearance[f'{eye}_z_m'] for eye in EYES]
            colors = inspect_pair(image, appearance_depth, quality)
        if quality.get('stereo_texture') and not colors['reject']:
            texture = stereo_texture_settings(quality, metadata['collection'].get('scene_family'))
            surfaces = [raw[f'{eye}_surface_class'] for eye in EYES]
            instances = None
            if texture.get('check_cabinet_framing') or 'maximum_flat_wall_component_fraction' in texture:
                mappings = json.loads((sample / 'annotation_mappings.json').read_text(encoding='utf-8'))
                with np.load(sample / 'annotations.npz') as annotations:
                    instances = [{'data': annotations[f'{eye}_instance_id'], 'info': mappings[eye]['instance']}
                                 for eye in EYES]
            inspect_stereo_texture(image, colors, texture, appearance_depth, surfaces, instances)
        counts = np.bincount(classes[(occupancy == 1) & (classes != 255)], minlength=11).tolist()
        image_classes = semantic['left_semantic_class']
        pose = metadata['collection']['pose']
        comparable, agreement = stereo_agreement(*geometry, intrinsic, baseline)
        wall_mask = image_classes == 3
        wall_luma = image[0][wall_mask].mean(axis=-1)
        flat_wall = bool(wall_mask.mean() > .82 and np.percentile(wall_luma, 95) -
                         np.percentile(wall_luma, 5) < 14.)
        near_architecture_dominant = bool(composition and composition_reject(
            [semantic[f'{eye}_semantic_class'] for eye in EYES], geometry, composition))
        return {
            'id': sample.name, 'quality_reject': colors['reject'],
            'dark_patch': any(result['review_dark_geometry'] for result in colors['eyes'].values()),
            'largest_dark_fraction': max(result['largest_dark_fraction'] for result in colors['eyes'].values()),
            'flat_wall_review': flat_wall, 'observed_voxels': int((occupancy != 255).sum()),
            'obstacle_voxels': int((surface == 2).sum()),
            'carpet_voxels': int((classes == 2).sum()),
            'floor_fraction': float(np.isin(image_classes, [1, 2]).mean()),
            'classes': counts, 'height': pose.get('height_above_support_m'),
            'position': pose['position_m'], 'yaw': pose['yaw_deg'],
            'comparable_stereo_pixels': comparable, 'stereo_agreement': agreement,
            'near_architecture_dominant': near_architecture_dominant,
        }


# 汇报每个场景的机器检查结果，低纹理和有效区域不足留有具体样本可复核。
def review_scene(folder, quality, expected_calibration, include_extra=False):
    accepted = json.loads((folder / 'accepted.json').read_text(encoding='utf-8'))
    failures, flagged, metrics = [], [], []
    candidates = accepted['samples'] + (accepted['extra'] if include_extra else [])
    for row in candidates:
        sample = folder / row['sample']
        if (folder / '.deleted_samples' / sample.name).is_dir():
            continue
        try:
            result = inspect_sample(sample, quality, expected_calibration)
        except (OSError, KeyError, ValueError) as exc:
            failures.append({'id': sample.name, 'reason': str(exc)})
            continue
        flags = []
        agreement = result['stereo_agreement']
        if result['quality_reject'] or (result['comparable_stereo_pixels'] >= 128 and agreement < .70):
            failures.append({'id': sample.name, 'reason': 'rgb_or_stereo_geometry', 'agreement': agreement})
        if result['observed_voxels'] < 3200:
            flags.append('little_visible_geometry')
        if result['flat_wall_review']:
            flags.append('near_uniform_wall')
        if result['dark_patch']:
            flags.append('large_dark_patch')
        if result['largest_dark_fraction'] >= .25:
            flags.append('deep_black_region')
        if result['floor_fraction'] > .70 and result['obstacle_voxels'] < 150:
            flags.append('possible_open_floor')
        if flags:
            flagged.append({'id': sample.name, 'flags': flags})
        metrics.append(result)
    return {
        'indexed': len(candidates), 'failures': failures, 'flagged': flagged,
        'metrics': metrics, 'flags': dict(Counter(flag for row in flagged for flag in row['flags'])),
    }


# 采集和验收复用同一份亮度配置和标定指纹。
def audit_settings():
    quality = load_quality_config()
    quality.update(reject_lower_geometry_void=True, minimum_median_luma=40)
    config = json.loads((ROOT / 'config/capture.json').read_text(encoding='utf-8'))
    calibration = json.loads((ROOT / 'config' / config['calibration']).read_text(encoding='utf-8'))
    return quality, calibration['source_sha256']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene')
    args = parser.parse_args()
    quality, calibration = audit_settings()
    scenes = {}
    for path in sorted((OUT / 'first_batch').glob('*/accepted.json')):
        if args.scene and path.parent.name != args.scene:
            continue
        scenes[path.parent.name] = review_scene(path.parent, quality, calibration)
        report = scenes[path.parent.name]
        print(path.parent.name, report['indexed'], len(report['failures']), report['flags'], flush=True)
    status = json.loads((OUT / 'status.json').read_text(encoding='utf-8'))
    report = {
        'first_batch_phase': status['phase'],
        'accepted_after_checks': sum(row['indexed'] - len(row['failures']) for row in scenes.values()),
        'reviewed_scenes': len(scenes), 'scenes': scenes,
    }
    destination = OUT / ('first_batch_quality.json' if not args.scene else f'quality_{args.scene}.json')
    temporary = destination.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(destination)


if __name__ == '__main__':
    main()
