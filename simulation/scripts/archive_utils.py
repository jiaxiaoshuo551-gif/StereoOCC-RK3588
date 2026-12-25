"""Model-independent dataset archive helpers; no Isaac Sim imports."""
import hashlib
import json
from pathlib import Path
import numpy as np


def jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def depth_status(depth, clip):
    """0 invalid/nonpositive/NaN; 1 finite in clip; 2 finite outside clip; 3 +inf.

    +inf is an ambiguous renderer no-return, not proof of free space.
    No network depth range or discretization is applied here.
    """
    status = np.zeros(depth.shape, dtype=np.uint8)
    finite = np.isfinite(depth) & (depth > 0)
    status[finite] = 2
    status[finite & (depth >= clip[0]) & (depth < clip[1])] = 1
    status[np.isposinf(depth)] = 3
    return status


def surface_classes(raw):
    data=np.asarray(raw['data']).squeeze()
    out=np.full(data.shape,255,dtype=np.uint8)
    for ident, labels in raw.get('info',{}).get('idToLabels',{}).items():
        categories={v.strip() for v in labels.get('class','').split(',')}
        # Native scene labels and our inherited root class can both be present.
        if 'floor' in categories:out[data==int(ident)]=1
        elif 'obstacle' in categories:out[data==int(ident)]=2
    return out


def save_raw_depth(path, depths, classes, clip, geometry_trusted=None, material_risk=None):
    arrays = {}
    for eye, name in enumerate(['left', 'right']):
        arrays[name+'_z_m'] = np.asarray(depths[eye], dtype=np.float32)
        arrays[name+'_depth_status'] = depth_status(arrays[name+'_z_m'], clip)
        arrays[name+'_surface_class'] = np.asarray(classes[eye], dtype=np.uint8)
        if geometry_trusted is not None:arrays[name+'_geometry_trusted']=np.asarray(geometry_trusted[eye],dtype=bool)
        if material_risk is not None:arrays[name+'_material_risk']=np.asarray(material_risk[eye],dtype=np.uint8)
    np.savez_compressed(path, **arrays)


def depth_bins(depth, edges):
    """Training derivative: 0 near, 1..D interior bins, D+1 far, -1 invalid.

    The archive itself never stores a fixed quantization. Finite metric depths
    remain available for linear/log/inverse-depth/disparity bins and regression.
    """
    edges = np.asarray(edges, dtype=np.float64)
    if edges.ndim != 1 or len(edges) < 2 or not np.all(np.isfinite(edges)) or not np.all(np.diff(edges) > 0):
        raise ValueError('Depth edges must be finite, strictly increasing')
    labels = np.searchsorted(edges, depth, side='right').astype(np.int32)
    labels[~np.isfinite(depth) | (depth <= 0)] = -1
    return labels


def write_integrity(folder, names):
    folder = Path(folder)
    records = {name: {'bytes': (folder/name).stat().st_size, 'sha256': file_hash(folder/name)}
               for name in names}
    (folder/'integrity.json').write_text(json.dumps(records, indent=2))


def verify_integrity(folder):
    folder = Path(folder)
    for name, record in json.loads((folder/'integrity.json').read_text()).items():
        path = folder/name
        if path.stat().st_size != record['bytes'] or file_hash(path) != record['sha256']:
            raise ValueError('Corrupted file: '+str(path))
