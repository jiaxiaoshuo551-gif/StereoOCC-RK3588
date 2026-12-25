"""Isaac Sim 4.5 headless calibrated stereo capture. No external scene assets required."""
import argparse
import json
import math
import os
import hashlib
import importlib.metadata
from pathlib import Path
import time
import faulthandler
import copy
from concurrent.futures import ThreadPoolExecutor
faulthandler.enable()
faulthandler.dump_traceback_later(180,repeat=True)

parser = argparse.ArgumentParser()
parser.add_argument('--config', default=str(Path(__file__).resolve().parents[1]/'config/capture.json'))
parser.add_argument('--output', required=True)
parser.add_argument('--frames', type=int, default=8)
parser.add_argument('--width', type=int, choices=[640, 960, 1280], default=None)
parser.add_argument('--seed', type=int, default=None)
parser.add_argument('--scene-id', type=int, default=0)
parser.add_argument('--poses-per-scene', type=int, default=32)
parser.add_argument('--calibration-check', action='store_true')
parser.add_argument('--profile', choices=['baseline', 'clutter', 'outdoor'], default='baseline')
parser.add_argument('--renderer', choices=['RayTracedLighting','PathTracing'], default='RayTracedLighting')
parser.add_argument('--samples-per-pixel',type=int,default=256,
                    help='Total path-tracing samples per pixel for each captured frame')
parser.add_argument('--pathtracing-spp-per-frame',type=int,default=32,
                    help='Samples per rendering subframe; Replicator accumulates to the total')
parser.add_argument('--denoiser',action=argparse.BooleanOptionalAction,default=True,
                    help='Use the RTX OptiX path-tracing denoiser; requires driver weights')
parser.add_argument('--max-bounces',type=int,default=8)
parser.add_argument('--scene-snapshot-format',choices=['usda','usdc'],default='usda',help='Binary USDC reduces snapshot serialization cost for dense external scenes')
parser.add_argument('--environment-usd',type=Path,
                    help='Local scene with Z-up and metre units; use its native assets/materials/lights')
parser.add_argument('--scene-edits',type=Path,
                    help='JSON recipe for explicit geometry additions to a native scene')
parser.add_argument('--camera-position',type=float,nargs=3,
                    help='Explicit rig world position in metres, used for asset review')
parser.add_argument('--camera-yaw',type=float,default=0.)
parser.add_argument('--camera-pitch-down',type=float,default=5.)
parser.add_argument('--camera-roll',type=float,default=0.)
parser.add_argument('--pose-manifest',type=Path,help='Explicit static poses and lighting states for one fixed layout')
parser.add_argument('--pose-ids',type=int,nargs='+',help='Capture only these original manifest pose indices for initial audit')
parser.add_argument('--resume',action='store_true',help='Resume verified samples from the same pose manifest')
parser.add_argument('--recheck-rejected',action='store_true',help='Render previously rejected poses again when resuming')
parser.add_argument('--reuse-environment',action='store_true',help='Keep one external USD loaded across prop layouts')
parser.add_argument('--preview-every', type=int, default=32,
                    help='Save preview/PLY only every N poses, 0 disables them')
parser.add_argument('--save-rejected-previews',action='store_true',help='Save rejected RGB/depth under a separate review directory; never a dataset sample')
parser.add_argument('--max-saved-samples',type=int,help='Stop after this many accepted stereo pairs; unused candidate poses remain in the manifest')
parser.add_argument('--reject-lower-void',action='store_true',help='Indoor audit: reject lower-image geometry holes even when the background is bright')
parser.add_argument('--minimum-median-luma', type=float, help='Reject pairs when either eye is below this RGB median luma')
args = parser.parse_args()
pose_plan=None
if args.pose_manifest:
    # Sampling updates may replace only unstarted manifests. Reserve and read
    # this unit under the same lock used by the resampler, before Kit starts.
    import fcntl
    with args.pose_manifest.with_suffix('.lock').open('a') as plan_lock:
        fcntl.flock(plan_lock,fcntl.LOCK_EX)
        pose_plan=json.loads(args.pose_manifest.read_text())
        reservation=Path(args.output)/'plan_in_use.json';reservation.parent.mkdir(parents=True,exist_ok=True)
        digest=hashlib.sha256(args.pose_manifest.read_bytes()).hexdigest()
        if reservation.exists() and json.loads(reservation.read_text())['sha256']!=digest:
            raise ValueError('Reserved pose plan has changed')
        reservation.write_text(json.dumps({'sha256':digest}))
if pose_plan:
    args.frames=len(pose_plan['poses']);args.poses_per_scene=args.frames
if args.frames < 1 or args.poses_per_scene < 1:
    parser.error('frames and poses-per-scene must be positive')
if min(args.samples_per_pixel,args.pathtracing_spp_per_frame,args.max_bounces)<1:
    parser.error('Sampling and bounce counts must be positive')
if args.renderer=='PathTracing' and args.samples_per_pixel % min(args.pathtracing_spp_per_frame,args.samples_per_pixel):
    parser.error('Total path-tracing samples must be divisible by samples per rendering subframe')
config_path = Path(args.config).resolve()
config = json.loads(config_path.read_text())
calibration = json.loads((config_path.parent/config['calibration']).read_text())
size = config['render_size'] if args.width is None else [args.width, args.width*9//16]
output = Path(args.output).resolve()
output.mkdir(parents=True, exist_ok=True)
if not args.resume and ((output/'manifest.jsonl').exists() or (output/'run.json').exists()):
    parser.error('Use a fresh output directory; existing captures will not be overwritten')
rejection_path = output / 'rejected_poses.json'
rejections = json.loads(rejection_path.read_text()) if args.resume and rejection_path.exists() else []
rejected_ids = {record['sample_id'] for record in rejections}

from isaacsim import SimulationApp
app = SimulationApp({'headless': True, 'renderer': args.renderer, 'anti_aliasing': 0,
                     'denoiser':args.denoiser if args.renderer=='PathTracing' else False,
                     'samples_per_pixel_per_frame':min(args.pathtracing_spp_per_frame,args.samples_per_pixel),
                     'max_bounces':args.max_bounces,
                     'width': size[0], 'height': size[1], 'multi_gpu': False,
                     'extra_args': ['--allow-root', '--/app/asyncRendering=false',
                                    '--/app/settings/persistent=false', '--/audio/enabled=false']})
faulthandler.cancel_dump_traceback_later()

import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom, UsdLux, UsdShade, Sdf, Gf, Vt, UsdUtils
import omni.usd
import omni.replicator.core as rep
import carb.settings
from isaacsim.core.utils.semantics import add_update_semantics
from scipy.spatial.transform import Rotation
from geometry import scaled_intrinsics, camera_extrinsics, make_labels, fov_masks
from preview import create_preview, write_ply
from archive_utils import jsonable, file_hash, save_raw_depth, write_integrity, surface_classes, verify_integrity
from hard_scenes import add_challenges
from capture_quality import (inspect_pair, inspect_stereo_texture, inspect_wall_framing, load_quality_config,
                             stereo_texture_settings)
from capture_regions import excluded_view
from anomalous_panels import MINIMUM_PANEL_FRACTION, panel_fraction
from lighting_roles import light_role

stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
k = scaled_intrinsics(calibration, size)
baseline = config['camera']['baseline_m']
transforms = camera_extrinsics(baseline)
seed = config['seed'] if args.seed is None else args.seed
output_manifest = output/'manifest.jsonl'
scene_folder = output/'scenes'
scene_folder.mkdir(exist_ok=True)
provenance = output/'provenance'
provenance.mkdir(exist_ok=True)
for source in Path(__file__).parent.glob('*.py'):
    (provenance/source.name).write_bytes(source.read_bytes())
(provenance/'capture_config.json').write_text(json.dumps(config, indent=2))
(provenance/'calibration.json').write_text(json.dumps(calibration, indent=2))
run = {'schema_version': 2, 'arguments': vars(args), 'actual_image_size': size,
       'isaacsim': importlib.metadata.version('isaacsim'),
       'numpy': np.__version__, 'renderer': args.renderer, 'samples_per_pixel':args.samples_per_pixel,
       'anti_aliasing': 0, 'denoiser':args.denoiser if args.renderer=='PathTracing' else False,
       'clip_range_m': [.01, 100.], 'depth_quantization': None,
       'depth_status_codes': {'invalid': 0, 'finite_in_clip': 1, 'finite_outside_clip': 2, 'positive_infinity_ambiguous': 3},
       'coordinate_system': 'metres; column transforms; optical right/down/forward; rig forward/left/up',
       'capture_mode': 'independent static poses, not a timed motion sequence',
       'scripts_sha256': {p.name: file_hash(p) for p in provenance.glob('*.py')}}
if pose_plan:
    run['pose_manifest']=pose_plan
    run['pose_manifest_sha256']=file_hash(args.pose_manifest)
    old=output/'run.json'
    if args.resume and old.exists():
        previous=json.loads(old.read_text())
        if previous.get('pose_manifest_sha256')!=run['pose_manifest_sha256']:raise ValueError('Resume plan differs from existing capture')
(output/'run.json').write_text(json.dumps(jsonable(run), indent=2))
geometry_overrides = []


def configure_renderer():
    settings=carb.settings.get_settings()
    if args.renderer=='PathTracing':
        settings.set_int('/rtx/pathtracing/spp',min(args.pathtracing_spp_per_frame,args.samples_per_pixel))
        settings.set_int('/rtx/pathtracing/totalSpp',args.samples_per_pixel)
        settings.set_int('/rtx/pathtracing/clampSpp',args.samples_per_pixel)
        settings.set_int('/rtx/pathtracing/maxBounces',args.max_bounces)
        settings.set_bool('/rtx/pathtracing/optixDenoiser/enabled',args.denoiser)
    return renderer_settings()


def renderer_settings():
    settings=carb.settings.get_settings()
    return {key:settings.get(key) for key in ['/rtx/rendermode',
        '/rtx/pathtracing/spp','/rtx/pathtracing/totalSpp','/rtx/pathtracing/clampSpp',
        '/rtx/pathtracing/maxBounces','/rtx/pathtracing/optixDenoiser/enabled']}


run['denoiser']=args.denoiser if args.renderer=='PathTracing' else False
run['max_bounces']=args.max_bounces
run['render_settings_configured']=configure_renderer()
(output/'run.json').write_text(json.dumps(jsonable(run),indent=2))


def material(path, color, roughness=.6, texture=None):
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path+'/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[float(v) for v in color]))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(float(roughness))
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    if texture is not None:
        reader = UsdShade.Shader.Define(stage, path+'/UV')
        reader.CreateIdAttr('UsdPrimvarReader_float2')
        reader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
        sampler = UsdShade.Shader.Define(stage, path+'/Texture')
        sampler.CreateIdAttr('UsdUVTexture')
        sampler.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(texture)))
        sampler.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
        sampler.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set('repeat')
        sampler.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set('repeat')
        sampler.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), 'result')
        sampler.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
        shader.GetInput('diffuseColor').ConnectToSource(sampler.ConnectableAPI(), 'rgb')
    return mat


def box(path, center, dimensions, mat, category='obstacle'):
    geom = UsdGeom.Cube.Define(stage, path)
    geom.CreateSizeAttr(1.)
    geom.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in center]))
    geom.AddScaleOp().Set(Gf.Vec3f(*[float(v) for v in dimensions]))
    UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(mat)
    add_update_semantics(geom.GetPrim(), category)
    return geom


def textured_floor(scene_rng, scene_id):
    folder = output/'scene_assets'
    folder.mkdir(exist_ok=True)
    yy, xx = np.indices((512, 512))
    tone = scene_rng.uniform(.35, .8, 3)
    tile = ((xx//128+yy//128) % 2)[..., None]*scene_rng.uniform(.025, .12)
    grout = ((xx % 128 < 2) | (yy % 128 < 2))[..., None]
    noise = scene_rng.normal(0, .022, (512, 512, 1))
    grain = np.sin(xx*.5+np.sin(yy*.03)*3)[..., None]*.015
    texture = np.clip(tone+tile+noise+grain-grout*.15, 0, 1)
    texture_path = folder/f'floor_{scene_id:05d}.png'
    Image.fromarray((texture*255).astype(np.uint8)).save(texture_path)
    mat = material('/World/Scene/Materials/Floor', tone, scene_rng.uniform(.35, .9), texture_path)
    floor = UsdGeom.Mesh.Define(stage, '/World/Scene/Floor')
    floor.CreatePointsAttr([(-2,-4,0), (6,-4,0), (6,4,0), (-2,4,0)])
    floor.CreateFaceVertexCountsAttr([4])
    floor.CreateFaceVertexIndicesAttr([0,1,2,3])
    floor.CreateSubdivisionSchemeAttr('none')
    uv = UsdGeom.PrimvarsAPI(floor).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    uv.Set(Vt.Vec2fArray([(0,0),(8,0),(8,8),(0,8)]))
    UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(mat)
    add_update_semantics(floor.GetPrim(), 'floor')


def make_scene(scene_id):
    if stage.GetPrimAtPath('/World/Scene'):
        stage.RemovePrim('/World/Scene')
    UsdGeom.Xform.Define(stage, '/World/Scene')
    rng = np.random.default_rng(seed+scene_id*100003)
    scene_meta = {'scene_id': scene_id, 'seed': seed+scene_id*100003, 'objects': []}
    if args.environment_usd is not None and not args.calibration_check:
        path=args.environment_usd.resolve()
        if not path.exists():raise FileNotFoundError(path)
        source_stage=Usd.Stage.Open(str(path),load=Usd.Stage.LoadNone)
        gaussian_prims=[str(prim.GetPath()) for prim in source_stage.Traverse()
            if prim.GetTypeName() in {'ParticleField','ParticleField3DGaussianSplat'}
            or (prim.GetAttribute('omni:nurec:isNuRecVolume') and prim.GetAttribute('omni:nurec:isNuRecVolume').Get())]
        if gaussian_prims:
            print('GAUSSIAN_GT_REJECTED '+json.dumps({'source':str(path),'prims':gaussian_prims[:3]}),flush=True)
            raise ValueError('Gaussian scene is not approved as first-surface occupancy ground truth. '
                'Use a separately validated mesh/label source; RGB preview alone is insufficient. Prims: '+str(gaussian_prims[:3]))
        if UsdGeom.GetStageUpAxis(source_stage)!='Z' or not np.isclose(UsdGeom.GetStageMetersPerUnit(source_stage),1.):
            raise ValueError('External environment must first be converted to Z-up and metre units')
        root=UsdGeom.Xform.Define(stage,'/World/Scene/Environment').GetPrim()
        root.GetReferences().AddReference(str(path))
        add_update_semantics(root,'obstacle')
        floor_count=0
        for prim in Usd.PrimRange(root):
            if not prim.IsA(UsdGeom.Mesh):continue
            # 外部资产有空Mesh层级容器，不给无表面的容器写入可继承几何类别。
            points=UsdGeom.Mesh(prim).GetPointsAttr().Get()
            if points is None or len(points)==0:continue
            # 新验收场景可登记逐网格语义，避免floor_rim/天花等名称误判；旧资产保留原规则。
            explicit_class=prim.GetAttribute('stereo:surfaceClass').Get() if prim.HasAttribute('stereo:surfaceClass') else None
            category=explicit_class or ('floor' if any(t in str(prim.GetPath()).lower() for t in ['floor','ground']) else 'obstacle')
            semantic_data=prim.GetAttribute('semantic:Semantics:params:semanticData')
            if not semantic_data or semantic_data.Get()!=category:add_update_semantics(prim,category)
            floor_count+=int(category=='floor')
        scene_meta.update({'profile':'external_usd','source_usd':str(path),'source_usd_sha256':file_hash(path),
                           'floor_semantic_rule':'explicit stereo:surfaceClass per mesh when authored; otherwise mesh path contains floor or ground, requires per-asset review',
                           'floor_meshes_tagged':floor_count})
        if args.scene_edits:
            from scene_edits import add_scene_edits
            scene_meta['edits']=add_scene_edits(stage,args.scene_edits,material,add_update_semantics)
        return scene_meta
    if args.calibration_check:
        wallmat = material('/World/Scene/Materials/Check', (.65,.65,.65))
        # Front face exactly 2 m along rig forward. No floor, so every pixel sees the plane.
        box('/World/Scene/CheckWall', (2.05,0,0), (.1,12,12), wallmat)
        return scene_meta
    textured_floor(rng, scene_id)
    wallmat = material('/World/Scene/Materials/Wall', rng.uniform(.55,.85,3))
    box('/World/Scene/BackWall', (4.5,0,1.5), (.1,8,3), wallmat)
    box('/World/Scene/LeftWall', (2,3.2,1.5), (6,.1,3), wallmat)
    box('/World/Scene/RightWall', (2,-3.2,1.5), (6,.1,3), wallmat)
    # A guaranteed central box, a low obstacle and a table. Additional objects vary by scene.
    items = [((1.2,-.20,.18),(.34,.32,.36),'box'),
             ((.65,.30,.035),(.16,.12,.07),'low_obstacle')]
    for _ in range(5):
        height = rng.uniform(.035,.7)
        dims = (rng.uniform(.04,.35),rng.uniform(.04,.35),height)
        center = (rng.uniform(1.65,3.5),rng.uniform(-1.4,1.4),height/2)
        items.append((center,dims,'random_box'))
    for i,(center,dims,name) in enumerate(items):
        mat = material(f'/World/Scene/Materials/Obj{i}',rng.uniform(.1,.85,3),rng.uniform(.3,.95))
        box(f'/World/Scene/Obj{i}',center,dims,mat)
        # Most objects must also cover weak-texture conditions.
        for stripe in range(3 if rng.random() < .3 else 0):
            stripmat = material(f'/World/Scene/Materials/Stripe{i}_{stripe}',rng.uniform(.1,.9,3))
            stripcenter = (center[0]-dims[0]/2-.001,
                           center[1]+(stripe-1)*dims[1]/4,center[2])
            box(f'/World/Scene/Stripe{i}_{stripe}',stripcenter,
                (.001,dims[1]/12,dims[2]*.7),stripmat)
        scene_meta['objects'].append({'kind':name,'center_world_m':center,'size_m':dims})
    tablemat = material('/World/Scene/Materials/Table',(.30,.18,.09))
    box('/World/Scene/TableTop',(2.15,.65,.65),(.8,.7,.06),tablemat)
    for i,x in enumerate([1.83,2.47]):
        for j,y in enumerate([.38,.92]):
            box(f'/World/Scene/Leg{i}_{j}',(x,y,.31),(.045,.045,.62),tablemat)
    for i,y in enumerate([-.85,1.15]):
        mat = material(f'/World/Scene/Materials/Pole{i}',(.15,.15,.17))
        box(f'/World/Scene/Pole{i}',(1.5+i*.6,y,.22),(.025,.025,.44),mat)
    dome = UsdLux.DomeLight.Define(stage, '/World/Scene/Dome')
    dome.CreateIntensityAttr(float(rng.uniform(150,450)))
    light = UsdLux.RectLight.Define(stage, '/World/Scene/Light')
    light.CreateIntensityAttr(float(rng.uniform(800,2200)))
    light.CreateWidthAttr(3.)
    light.CreateHeightAttr(3.)
    light.AddTranslateOp().Set(Gf.Vec3d(1,0,2.8))
    scene_meta['challenge_objects'] = []
    if args.profile != 'baseline':
        scene_meta['challenge_objects'], overrides = add_challenges(
            stage, rng, args.profile, material, box, add_update_semantics)
        geometry_overrides.extend(overrides)
    scene_meta['profile'] = args.profile
    return scene_meta


def make_camera(path):
    cam = UsdGeom.Camera.Define(stage, path)
    focal = 24.
    cam.CreateFocalLengthAttr(focal)
    cam.CreateHorizontalApertureAttr(float(focal*size[0]/k[0,0]))
    cam.CreateVerticalApertureAttr(float(focal*size[1]/k[1,1]))
    cam.CreateHorizontalApertureOffsetAttr(float((size[0]/2-(k[0,2]+.5))*focal/k[0,0]))
    cam.CreateVerticalApertureOffsetAttr(float(((k[1,2]+.5)-size[1]/2)*focal/k[1,1]))
    cam.CreateClippingRangeAttr(Gf.Vec2f(.01,100.))
    cam.CreateFocusDistanceAttr(1.)
    cam.CreateFStopAttr(0.)
    op = cam.AddTransformOp()
    return cam, op


cameras = [make_camera('/World/CameraLeft'),make_camera('/World/CameraRight')]
products = [rep.create.render_product(cam.GetPath().pathString, tuple(size)) for cam,_ in cameras]
annotators = []
for product in products:
    group = {}
    for name in ['rgb','distance_to_image_plane','distance_to_camera','semantic_segmentation','instance_id_segmentation']:
        kwargs = {'init_params':{'colorize':False}} if 'segmentation' in name else {}
        ann = rep.AnnotatorRegistry.get_annotator(name, **kwargs)
        ann.attach(product)
        group[name] = ann
    annotators.append(group)
fov = fov_masks(k, transforms, config['grid'], size)


def pose_cameras(transform_world_bev):
    # USD camera local axes: right, up, backward.
    optical_from_usd = np.diag([1.,-1.,-1.])
    for eye,(_,op) in enumerate(cameras):
        t = transform_world_bev @ transforms[eye]
        m = np.eye(4)
        m[:3,:3] = t[:3,:3] @ optical_from_usd
        m[:3,3] = t[:3,3]
        # USD uses row-vector matrix convention.
        op.Set(Gf.Matrix4d(m.T.tolist()))


def semantic_array(raw):
    return surface_classes(raw)


def material_risk_for_prim(path):
    prim=stage.GetPrimAtPath(path)
    if not prim:return 16
    risk=0
    hint=prim.GetAttribute('stereo:transparentRisk')
    if hint and hint.Get():risk|=1
    material=UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    if not material:return risk
    if 'mirror' in str(material.GetPath()).lower():risk|=2
    for node in Usd.PrimRange(material.GetPrim()):
        mdl=node.GetAttribute('info:mdl:sourceAsset')
        if mdl and mdl.Get() and 'glass' in str(mdl.Get()).lower():risk|=1
        # GRScenes 的 MDL 材质使用 Opacity，USD Preview Surface 使用 opacity。
        for name in ('inputs:opacity', 'inputs:Opacity'):
            opacity = node.GetAttribute(name)
            value = opacity.Get() if opacity else None
            if value is not None and float(value) < .999:
                risk |= 1
        metallic=node.GetAttribute('inputs:metallic')
        if metallic and metallic.Get() is not None and float(metallic.Get())>.8:risk|=4
    return risk


# 用像素中实际出现的实例 ID 查材质风险，再把结果映射回整张图。
def material_masks(instances, depths, cache):
    risks, trusted = [], []
    for instance, depth in zip(instances, depths):
        pixels = instance['data']
        labels = instance['info'].get('idToLabels', {})
        visible_ids, inverse = np.unique(pixels.reshape(-1), return_inverse=True)
        flags = np.full(len(visible_ids), 16, dtype=np.uint8)
        for index, identifier in enumerate(visible_ids):
            path = labels.get(str(identifier))
            if not isinstance(path, str) or not path.startswith('/World/Scene/'):
                continue
            if path not in cache:
                cache[path] = material_risk_for_prim(path)
            flags[index] = cache[path]
        mask = flags[inverse].reshape(pixels.shape)
        risks.append(mask)
        trusted.append((mask == 0) & np.isfinite(depth) & (depth > 0) & (depth < 100))
    return risks, trusted


def validate_camera(depth, distance):
    v,u = np.indices(depth.shape)
    expected_ratio = np.sqrt(1+((u-k[0,2])/k[0,0])**2+((v-k[1,2])/k[1,1])**2)
    valid = np.isfinite(depth)&np.isfinite(distance)&(depth>0)
    error = np.abs(distance[valid]/depth[valid]-expected_ratio[valid])
    # Recover effective intrinsics from measured ray lengths, independent of our projection code.
    stride = np.zeros(depth.shape,dtype=bool)
    stride[::4,::4] = True
    fit_mask = valid & stride
    un = (u[fit_mask]-(depth.shape[1]-1)/2)/depth.shape[1]
    vn = (v[fit_mask]-(depth.shape[0]-1)/2)/depth.shape[0]
    design = np.column_stack((un**2,vn**2,un,vn,np.ones(len(un))))
    value = (distance[fit_mask].astype(np.float64)/depth[fit_mask])**2-1
    coeff = np.linalg.lstsq(design,value,rcond=None)[0]
    fitted = [depth.shape[1]/np.sqrt(coeff[0]),depth.shape[0]/np.sqrt(coeff[1]),
              (depth.shape[1]-1)/2-coeff[2]/(2*coeff[0])*depth.shape[1],
              (depth.shape[0]-1)/2-coeff[3]/(2*coeff[1])*depth.shape[0]]
    expected = [k[0,0],k[1,1],k[0,2],k[1,2]]
    report = {'plane_depth_median_m':float(np.median(depth[valid])),
              'plane_depth_max_error_m':float(np.max(np.abs(depth[valid]-2.))),
              'ray_to_axial_ratio_p99_error':float(np.quantile(error,.99)),
              'valid_fraction':float(valid.mean()),
              'fitted_fx_fy_cx_cy':list(map(float,fitted)),
              'expected_fx_fy_cx_cy':list(map(float,expected)),
              'max_intrinsic_error_px':float(np.max(np.abs(np.array(fitted)-expected)))}
    assert report['valid_fraction']>.99, report
    assert report['plane_depth_max_error_m']<.003, report
    assert report['ray_to_axial_ratio_p99_error']<.003, report
    assert report['max_intrinsic_error_px']<.2, report
    return report



# CPU 标签和归档在单独线程执行，下一组双目渲染可与上一组后处理重叠。
def finalize_sample(payload):
    (colors, depths, classes, segmentation, instances, risks, trusted, appearance_depths,
     geometry_pass, scene_id, pose_id, t_world_bev, explicit, scene_meta,
     actual_render_settings, tic, timings, quality, scene_filename, label_workers) = payload
    label_start = time.perf_counter()
    label_depths=[np.where(mask,d,np.nan) for mask,d in zip(trusted,depths)] if trusted is not None else depths
    labels,semantic,evidence = make_labels(label_depths,classes,k,transforms,config['grid'], workers=label_workers)
    timings['labels_s'] = time.perf_counter() - label_start
    archive_start = time.perf_counter()
    sample_id = f's{scene_id:05d}_p{pose_id:05d}'
    sample = output/sample_id
    sample.mkdir(exist_ok=False)
    for eye,name in enumerate(['left','right']):
        Image.fromarray(colors[eye]).save(sample/f'{name}.png')
    np.savez_compressed(sample/'labels.npz',occupancy=labels,surface_class=semantic,
        evidence=evidence,fov_left=fov[0],fov_right=fov[1])
    save_raw_depth(sample/'depth.npz', depths, classes, [.01, 100.],trusted,risks)
    if geometry_pass:
        np.savez_compressed(sample/'appearance_depth.npz',
            left_z_m=appearance_depths[0].astype(np.float32), right_z_m=appearance_depths[1].astype(np.float32))
    annotation_arrays = {}
    mappings = {}
    for eye, name in enumerate(['left','right']):
        annotation_arrays[name+'_semantic_id'] = segmentation[eye]['data'].astype(np.uint32)
        annotation_arrays[name+'_instance_id'] = instances[eye]['data'].astype(np.uint32)
        mappings[name] = {'semantic': segmentation[eye]['info'], 'instance': instances[eye]['info']}
    np.savez_compressed(sample/'annotations.npz', **annotation_arrays)
    (sample/'annotation_mappings.json').write_text(json.dumps(mappings, indent=2))
    metadata = {'schema_version':2,'sample_id':sample_id,'scene_id':scene_id,'pose_id':pose_id,
        'seed':seed,'image_size':size,'K_rectified':k.tolist(),
        'baseline_m':baseline,'T_bev_from_optical':transforms.tolist(),
        'T_world_from_bev':t_world_bev.tolist(),'grid':config['grid'],
        'T_world_from_optical':(t_world_bev[None] @ transforms).tolist(),
        'scene_file':'../scenes/' + scene_filename,
        'scene_sha256':scene_meta['scene_sha256'],
        'clip_range_m':[.01,100.], 'depth_clipped_to_model_range':False,
        'geometric_annotation_pass':geometry_pass,
        'geometry_depth_is_sensor_measurement':False,
        'render_settings_after_capture':actual_render_settings,
        'timestamp':{'simulation_time_s':0.,
                     'synchronized_eyes':True,'temporal_sequence':False},
        'depth_definition':'camera optical-axis Z, metres',
        'label_definition':'visible surface endpoints; ray-carved free; remaining unknown',
        'occupancy_values':{'free':0,'occupied':1,'unknown':255},
        'surface_class_values':{'free':0,'floor':1,'obstacle':2,'unknown':255},
        'evidence_bits':{'left_free':1,'left_surface':2,'right_free':4,'right_surface':8},
        'calibration_source_sha256':calibration['source_sha256'],
        'counts':{'occupied':int((labels==1).sum()),'free':int((labels==0).sum()),
                  'unknown':int((labels==255).sum()),'floor':int(((labels==1)&(semantic==1)).sum()),
                  'obstacle':int(((labels==1)&(semantic==2)).sum())},
        'scene':scene_meta, 'quality':quality,
        'comparison': explicit.get('comparison') if explicit else None}
    if pose_plan:
        collection_plan = explicit.get('_collection', pose_plan)
        metadata['collection']={key:collection_plan.get(key) for key in ['batch_id','scene_family','layout_id','stratum','split','added_object_count','view_sampling_policy']}
        metadata['collection']['pose']=explicit
        metadata['collection']['lighting_replay']='Snapshot uses pose 0 lighting; other states replay by recorded light multipliers on the same base scene.'
        metadata['material_risk_bits']={'transparent_or_masked':1,'mirror':2,'metallic_conservative':4,'unmapped':16}
        metadata['geometry_trusted_definition']='Finite mapped opaque non-metallic geometry; conservative eligibility mask, not an absolute accuracy certificate. Raw depth remains unchanged.'
        metadata['untrusted_depth_fraction']=[float((~m).mean()) for m in trusted]
    # Empty/background poses are legitimate training data; do not require an obstacle in every frame.
    assert not np.any((labels==1)&(semantic==0)), 'Occupied surface without a class'
    (sample/'metadata.json').write_text(json.dumps(metadata,indent=2))
    names = ['left.png','right.png','depth.npz','labels.npz','metadata.json',
             'annotations.npz','annotation_mappings.json']
    if geometry_pass: names.append('appearance_depth.npz')
    write_integrity(sample,names)
    if args.preview_every > 0 and pose_id % args.preview_every == 0:
        create_preview(colors,depths,labels,semantic,config['grid'],sample/'preview.png')
        write_ply(labels,semantic,config['grid'],sample/'occupied.ply')
    timings['archive_s'] = time.perf_counter() - archive_start
    record={'timings':timings,'comparison':explicit.get('comparison') if explicit else None,
            'completed_unix_s':time.time(),'sample_id':sample_id,'scene_id':scene_id,'path':sample_id,
            'seconds':round(time.perf_counter()-tic,3),**metadata['counts']}
    with output_manifest.open('a') as stream:stream.write(json.dumps(record)+'\n')
    print('SAMPLE '+json.dumps(record),flush=True)

writer = ThreadPoolExecutor(max_workers=1)
pending_write = None

try:
    previous_scene = None
    base_scene_meta = None
    previous_profile = None
    snapshots_ready = set()
    default_scene_edits = args.scene_edits
    source_lights=[]
    risk_cache={}
    saved_samples=0
    for frame in range(args.frames):
        if args.pose_ids is not None and frame not in args.pose_ids:continue
        tic = time.perf_counter()
        timings = {}
        explicit=pose_plan['poses'][frame] if pose_plan else None
        # 同一点位的试验只改变渲染/流水线配置，几何、光照、物体布局完全相同。
        profile = explicit.get('comparison', {}).get('profile') if explicit else None
        if profile and profile != previous_profile:
            # SPP切换不依赖CPU写线程；只有串行对照边界才排空，随机SPP仍保持流水线。
            serial_boundary = not profile['async_write'] or (previous_profile and profile['async_write'] != previous_profile['async_write'])
            if pending_write is not None and serial_boundary:
                pending_write.result()
            args.samples_per_pixel = profile['spp']
            args.max_bounces = profile['bounces']
            args.denoiser = profile['denoiser']
            args.pathtracing_spp_per_frame = min(32, profile['spp'] // 2)
            config['label_workers'] = profile['label_workers']
            config['async_write'] = profile['async_write']
            previous_profile = profile
        scene_id = explicit.get('_scene_id', args.scene_id+frame//args.poses_per_scene) if explicit else args.scene_id+frame//args.poses_per_scene
        pose_id = explicit.get('_pose_index', frame%args.poses_per_scene) if explicit else frame%args.poses_per_scene
        sample_id = f's{scene_id:05d}_p{pose_id:05d}'
        existing = output / sample_id
        if (output / '.deleted_samples' / sample_id).is_dir():
            continue
        # 续用旧机位清单时也避开新标记的位置和朝向，直接跳过渲染。
        quality_config = load_quality_config()
        collection = (explicit or {}).get('_collection', pose_plan or {})
        batch_id = collection.get('batch_id', '')
        if batch_id.startswith('production_') and explicit:
            views = quality_config.get('excluded_pose_views', {}).get(collection.get('scene_family'), [])
            if excluded_view(explicit['position_m'], explicit['yaw_deg'], views):
                print('POSE_EXCLUDED '+sample_id, flush=True)
                continue
        # 固定机位续采时校验已保存文件，并跳过已拒收机位。
        if args.resume and (existing/'integrity.json').exists():
            verify_integrity(existing)
            print('SAMPLE_RESUMED '+sample_id,flush=True)
            saved_samples += 1
            if args.max_saved_samples and saved_samples >= args.max_saved_samples:
                break
            continue
        if args.resume and sample_id in rejected_ids and not args.recheck_rejected:
            continue
        # 切换布局前排空写线程，避免场景相关数据与下一布局交叉。
        if scene_id != previous_scene and pending_write is not None:
            pending_write.result()
        scene_rng = np.random.default_rng(seed+scene_id*100003+pose_id*97)
        if scene_id != previous_scene:
            edits = explicit.get('_scene_edits') if explicit else None
            args.scene_edits = Path(edits) if edits else default_scene_edits
            risk_cache.clear()
            geometry_overrides.clear()
            if args.reuse_environment and args.environment_usd:
                from scene_edits import add_scene_edits
                if base_scene_meta is None:
                    recipe = args.scene_edits
                    args.scene_edits = None
                    base_scene_meta = make_scene(scene_id)
                    args.scene_edits = recipe
                else:
                    # 恢复源灯光再重新读取默认值，避免把上一机位的倍率累乘进新布局。
                    for _, intensity, original, color, original_color, _ in source_lights:
                        intensity.Set(original)
                        if color and original_color is not None:
                            color.Set(original_color)
                    stage.RemovePrim('/World/Scene/Edits')
                scene_meta = {**base_scene_meta, 'scene_id': scene_id}
                if args.scene_edits:
                    scene_meta['edits'] = add_scene_edits(stage, args.scene_edits, material, add_update_semantics)
            else:
                scene_meta = make_scene(scene_id)
            previous_scene = scene_id
            for _ in range(10): app.update()
            source_lights=[]
            for prim in stage.Traverse():
                if str(prim.GetPath()).startswith('/World/Scene/') and prim.HasAPI(UsdLux.LightAPI):
                    attr=prim.GetAttribute('inputs:intensity')
                    if attr and attr.Get() is not None:
                        color=prim.GetAttribute('inputs:color')
                        role_attr=prim.GetAttribute('stereo:lightRole')
                        role=light_role(prim.GetTypeName(),str(prim.GetPath()),role_attr.Get() if role_attr else None)
                        source_lights.append((str(prim.GetPath()),attr,float(attr.Get()),color,color.Get() if color else None,role))
        t_world_bev = np.eye(4)
        if not args.calibration_check:
            # Pose changes are frozen while rendering both eyes and all annotators.
            height = scene_rng.uniform(*config['camera']['height_range_m'])
            pitch = scene_rng.uniform(*config['camera']['pitch_down_range_deg'])
            roll = scene_rng.uniform(*config['camera']['roll_range_deg'])
            yaw = scene_rng.uniform(-15,15)
            t_world_bev[:3,:3] = Rotation.from_euler('ZYX',[yaw,pitch,roll],degrees=True).as_matrix()
            t_world_bev[:3,3] = [scene_rng.uniform(-.08,.08),scene_rng.uniform(-.18,.18),height]
            if args.camera_position is not None:
                t_world_bev[:3,:3]=Rotation.from_euler('ZYX',[args.camera_yaw,args.camera_pitch_down,args.camera_roll],degrees=True).as_matrix()
                t_world_bev[:3,3]=args.camera_position
            if explicit:
                t_world_bev[:3,:3]=Rotation.from_euler('ZYX',[explicit['yaw_deg'],explicit['pitch_down_deg'],explicit.get('roll_deg',0)],degrees=True).as_matrix()
                t_world_bev[:3,3]=explicit['position_m']
        lighting=explicit.get('lighting',{}) if explicit else {}
        for path,intensity,original,color,original_color,role in source_lights:
            environment=role=='environment'
            intensity.Set(original*float(lighting.get('environment_gain' if environment else 'interior_gain',1.)))
            if color and original_color is not None:
                gain=lighting.get('environment_color_gain' if environment else 'interior_color_gain',[1,1,1])
                color.Set(Gf.Vec3f(*[float(original_color[i])*gain[i] for i in range(3)]))
        pose_cameras(t_world_bev)
        if scene_id not in snapshots_ready:
            revision = '_r' + scene_meta['source_usd_sha256'][:8] if args.environment_usd else ''
            scene_path = scene_folder/f's{scene_id:05d}{revision}.{args.scene_snapshot_format}'
            if not (args.resume and scene_path.exists()):
                if pose_plan and pose_plan.get('referenced_scene_snapshots'):
                    # 各布局只保存灯光和道具等修改，复用同一份场景资产。
                    snapshot_layer = Sdf.Layer.CreateAnonymous()
                    snapshot_layer.TransferContent(stage.GetRootLayer())
                else:
                    snapshot_layer = stage.Flatten()
            else:snapshot_layer=None
            def relative_asset(asset):
                if asset.startswith(str(output/'scene_assets')+'/'):
                    return '../scene_assets/'+Path(asset).name
                if os.path.isabs(asset) and Path(asset).exists():
                    return os.path.relpath(asset,scene_folder).replace('\\','/')
                return asset
            if snapshot_layer is not None:
                UsdUtils.ModifyAssetPaths(snapshot_layer,relative_asset)
                # 高密度场景可直接保存二进制快照，避免巨型ASCII字符串占用内存。
                if args.scene_snapshot_format=='usdc':snapshot_layer.Export(str(scene_path))
                else:
                    snapshot = snapshot_layer.ExportToString()
                    snapshot = snapshot.replace(str(output/'scene_assets')+'/', '../scene_assets/')
                    scene_path.write_text(snapshot)
            scene_meta['scene_sha256'] = file_hash(scene_path)
            scene_meta['asset_hashes'] = {str(p.relative_to(output)):file_hash(p)
                for p in (output/'scene_assets').glob(f'*{scene_id:05d}*')}
            (scene_folder/f's{scene_id:05d}.json').write_text(json.dumps(jsonable(scene_meta), indent=2))
            snapshots_ready.add(scene_id)
        if existing.exists():
            raise RuntimeError('Incomplete sample directory requires explicit recovery: '+str(existing))
        configure_renderer()
        render_start = time.perf_counter()
        rep.orchestrator.step(rt_subframes=config['rt_subframes'], delta_time=0., pause_timeline=True)
        timings['render_s'] = time.perf_counter() - render_start
        read_start = time.perf_counter()
        actual_render_settings=renderer_settings()
        colors=[]; depths=[]; classes=[]; distances=[]
        segmentation=[]; instances=[]
        for group in annotators:
            colors.append(np.array(group['rgb'].get_data())[...,:3])
            depths.append(np.asarray(group['distance_to_image_plane'].get_data()).squeeze().copy())
            distances.append(np.asarray(group['distance_to_camera'].get_data()).squeeze().copy())
            raw_sem = group['semantic_segmentation'].get_data()
            classes.append(semantic_array(raw_sem))
            segmentation.append({'data': np.array(raw_sem['data']).squeeze(), 'info': jsonable(raw_sem['info'])})
            raw_instance = group['instance_id_segmentation'].get_data()
            instances.append({'data': np.array(raw_instance['data']).squeeze(), 'info': jsonable(raw_instance['info'])})
        if args.calibration_check:
            report = [validate_camera(depths[i],distances[i]) for i in range(2)]
            (output/'calibration_check.json').write_text(json.dumps(report,indent=2))
            print('CALIBRATION_CHECK '+json.dumps(report),flush=True)
            Image.fromarray(colors[0]).save(output/'plane_left.png')
            continue
        timings['readback_s'] = time.perf_counter() - read_start
        appearance_depths = [d.copy() for d in depths]
        if args.reject_lower_void:quality_config['reject_lower_geometry_void']=True
        if args.minimum_median_luma is not None:
            quality_config['minimum_median_luma'] = args.minimum_median_luma
        quality = inspect_pair(colors, appearance_depths, quality_config)
        if batch_id.startswith('production_') and not quality['reject']:
            texture = stereo_texture_settings(quality_config, collection.get('scene_family'))
            inspect_stereo_texture(colors, quality, texture, appearance_depths, classes, instances)
        # 规划射线没有覆盖的板材仍用实际左右图的实例像素检查，拒收后不写入数据集。
        if batch_id.startswith('production_') and not quality['reject']:
            for eye, instance in zip(('left', 'right'), instances):
                fraction = panel_fraction(instance['data'], instance['info']['idToLabels'])
                if fraction >= MINIMUM_PANEL_FRACTION:
                    result = quality['eyes'][eye]
                    result['anomalous_panel_fraction'] = fraction
                    result['reasons'].append('anomalous_door_or_cabinet_panel')
                    result['reject'] = quality['reject'] = True
        if batch_id.startswith('production_') and not quality['reject']:
            inspect_wall_framing(instances, appearance_depths, quality)
        material_start = time.perf_counter()
        geometry_pass = bool(geometry_overrides)
        risks, trusted = None, None
        if pose_plan and not quality['reject']:
            risks, trusted = material_masks(instances, depths, risk_cache)
            if batch_id.startswith('production_'):
                for eye, mask in zip(('left', 'right'), risks):
                    fraction = float(((mask & 1) != 0).mean())
                    result = quality['eyes'][eye]
                    result['transparent_fraction'] = fraction
                    if fraction >= quality_config['transparent_reject_fraction']:
                        result['reasons'].append('prominent_transparent_surface')
                        result['reject'] = quality['reject'] = True
        if quality['reject']:
            # 场景整改可单独查看拒收证据，目录不含样本元数据，不进入训练样本清单。
            if args.save_rejected_previews:
                review=output/'review_rejected'/sample_id;review.mkdir(parents=True,exist_ok=True)
                for eye,rgb in zip(['left','right'],colors):Image.fromarray(rgb).save(review/(eye+'.png'))
                np.savez_compressed(review/'appearance_depth.npz',left=appearance_depths[0],right=appearance_depths[1])
                (review/'quality.json').write_text(json.dumps(quality,indent=2))
            # 只保存拒收原因，不写入异常 RGB/深度；调度器更换该机位后继续。
            rejections.append({'frame_index': frame, 'scene_id': scene_id, 'pose_id': pose_id,
                               'sample_id': sample_id, 'quality': quality})
            temporary = rejection_path.with_suffix('.tmp')
            temporary.write_text(json.dumps(rejections, indent=2))
            temporary.replace(rejection_path)
            print('QUALITY_REJECTED '+sample_id+' '+json.dumps(quality),flush=True)
            # 同一Kit进程继续审查其余机位，收集完所有拒收点后一次性更换，避免逐点重启。
            continue
        if geometry_pass:
            # Record true first geometry hit separately from transparent appearance rendering.
            # Make transparent surfaces opaque only for the geometric annotation pass.
            for attr, value in geometry_overrides:
                attr.Set(1.)
            rep.orchestrator.step(rt_subframes=config['rt_subframes'], delta_time=0., pause_timeline=True)
            for eye, group in enumerate(annotators):
                depths[eye] = np.asarray(group['distance_to_image_plane'].get_data()).squeeze().copy()
                raw_sem = group['semantic_segmentation'].get_data()
                classes[eye] = semantic_array(raw_sem)
                segmentation[eye] = {'data': np.array(raw_sem['data']).squeeze(), 'info': jsonable(raw_sem['info'])}
                raw_instance = group['instance_id_segmentation'].get_data()
                instances[eye] = {'data': np.array(raw_instance['data']).squeeze(), 'info': jsonable(raw_instance['info'])}
            for attr, value in geometry_overrides:
                attr.Set(value)
            if pose_plan:
                risks, trusted = material_masks(instances, depths, risk_cache)
        timings['material_masks_s'] = time.perf_counter() - material_start
        payload = (colors, depths, classes, segmentation, instances, risks, trusted,
                   appearance_depths, geometry_pass, scene_id, pose_id, t_world_bev.copy(),
                   copy.deepcopy(explicit), copy.deepcopy(scene_meta), actual_render_settings,
                   tic, timings, quality, scene_path.name, config.get('label_workers', 1))
        # 有界流水线只允许一组待写，限制内存并及时暴露后台错误。
        if pending_write is not None:
            pending_write.result()
        if config.get('async_write', False):
            pending_write = writer.submit(finalize_sample, payload)
        else:
            finalize_sample(payload)
        saved_samples+=1
        if args.max_saved_samples and saved_samples>=args.max_saved_samples:break
    if pending_write is not None:
        pending_write.result()
    snapshot = stage.GetRootLayer().ExportToString()
    snapshot = snapshot.replace(str(output/'scene_assets')+'/', './scene_assets/')
    (output/'last_scene.usda').write_text(snapshot)
    print('CAPTURE_COMPLETE '+str(output),flush=True)
except Exception:
    # Kit shutdown can terminate Python before its default exception printer.
    # Keep the actual capture failure in the log before closing the app.
    import traceback
    traceback.print_exc()
    raise
finally:
    writer.shutdown(wait=True)
    app.close()
