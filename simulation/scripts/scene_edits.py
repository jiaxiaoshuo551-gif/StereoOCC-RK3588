"""Editable, source-tracked mesh additions to native scenes.

Static authoring for review: floor/support contact and bounding boxes are
recorded. This does not claim physics settling or universal collision-free
sampling. Curves/cloth are explicit geometry, not colored bounding boxes.
"""
import json
import hashlib
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom,UsdShade,Sdf,Gf,Vt

def add_scene_edits(stage,recipe_path,make_material,semantics):
    recipe_path=Path(recipe_path).resolve()
    recipe=json.loads(recipe_path.read_text())
    origin=np.array(recipe['anchor_world_m'],float)
    angle=np.deg2rad(recipe['forward_yaw_deg'])
    forward=np.array([np.cos(angle),np.sin(angle),0.])
    left=np.array([-np.sin(angle),np.cos(angle),0.])
    parent='/World/Scene/Edits'
    UsdGeom.Xform.Define(stage,parent)
    items=[]
    def point(local):return origin+float(local[0])*forward+float(local[1])*left+np.array([0,0,float(local[2])])
    def mark(prim,kind):
        semantics(prim,'obstacle')
        semantics(prim,kind,type_label='kind',suffix='Kind')
    bounds=UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_,UsdGeom.Tokens.render])
    for item in recipe['objects']:
        path=parent+'/'+item['name'];kind=item['kind']
        if kind=='asset':
            asset=(recipe_path.parent/item['asset']).resolve()
            source=Usd.Stage.Open(str(asset))
            assert source.GetDefaultPrim()
            assert UsdGeom.GetStageUpAxis(source)=='Z'
            assert np.isclose(UsdGeom.GetStageMetersPerUnit(source),1.)
            bound=bounds.ComputeWorldBound(source.GetDefaultPrim()).ComputeAlignedRange()
            low=np.array(bound.GetMin());high=np.array(bound.GetMax())
            pivot=np.array([(low[0]+high[0])/2,(low[1]+high[1])/2,low[2]])
            root=UsdGeom.Xform.Define(stage,path)
            root.AddTranslateOp().Set(Gf.Vec3d(*point(item['local_bottom_center_m'])))
            root.AddRotateZOp().Set(float(recipe['forward_yaw_deg']+item.get('yaw_deg',0.)))
            scale=float(item.get('uniform_scale',1.))
            assert .1<=scale<=2.,'Review physically implausible scale'
            root.AddScaleOp().Set(Gf.Vec3f(scale,scale,scale))
            root.AddTranslateOp(opSuffix='assetPivot').Set(Gf.Vec3d(*(-pivot)))
            asset_prim=UsdGeom.Xform.Define(stage,path+'/Asset').GetPrim()
            asset_prim.GetReferences().AddReference(str(asset))
            if item.get('material_override'):
                override=item['material_override']
                mat=make_material(path+'/OverrideMaterial',tuple(override['color']),float(override['roughness']))
                binding=UsdShade.MaterialBindingAPI.Apply(root.GetPrim())
                binding.Bind(mat,bindingStrength=UsdShade.Tokens.strongerThanDescendants)
            mark(root.GetPrim(),item.get('semantic_kind',asset.stem))
            items.append({'prim':path,'kind':item.get('semantic_kind',asset.stem),
                'asset':str(asset),'asset_sha256':hashlib.sha256(asset.read_bytes()).hexdigest(),
                'source_dimensions_m':(high-low).tolist(),'scale':scale,
                'bottom_center_world_m':point(item['local_bottom_center_m']).tolist(),
                'support':item.get('support','floor'),'contact_method':'static bbox-bottom anchoring; not physics settled'})
        elif kind=='cable':
            curve=UsdGeom.BasisCurves.Define(stage,path)
            points=[tuple(point(p)) for p in item['local_points_m']]
            curve.CreatePointsAttr(Vt.Vec3fArray(points))
            curve.CreateCurveVertexCountsAttr([len(points)])
            curve.CreateTypeAttr('cubic');curve.CreateBasisAttr('bspline');curve.CreateWrapAttr('nonperiodic')
            diameter=float(item['diameter_m'])
            curve.CreateWidthsAttr(Vt.FloatArray([diameter]));curve.SetWidthsInterpolation('constant')
            mat=make_material(path+'/Material',tuple(item.get('color',[.025,.025,.028])),float(item.get('roughness',.65)))
            UsdShade.MaterialBindingAPI.Apply(curve.GetPrim()).Bind(mat)
            mark(curve.GetPrim(),'floor_cable')
            items.append({'prim':path,'kind':'floor_cable','diameter_m':diameter,
                'contact_method':'centerline radius above floor; no dynamics','visible_geometry':'BasisCurves tube'})
        elif kind=='cloth':
            nx,ny=25,21;size=item['size_m'];center=item['local_center_m']
            cloth_yaw=np.deg2rad(item.get('yaw_deg',0.))
            vertices=[];uv=[];faces=[]
            for i in range(nx):
                for j in range(ny):
                    u=i/(nx-1);v=j/(ny-1)
                    height=(.004+.012*(1+np.sin(u*19+v*5))+.007*(1+np.sin(v*24-u*6)))*float(item.get('height_scale',1.))
                    df=(u-.5)*size[0];dl=(v-.5)*size[1]
                    local=[center[0]+df*np.cos(cloth_yaw)-dl*np.sin(cloth_yaw),center[1]+df*np.sin(cloth_yaw)+dl*np.cos(cloth_yaw),center[2]+height]
                    vertices.append(tuple(point(local)));uv.append((u,v))
            for i in range(nx-1):
                for j in range(ny-1):
                    a=i*ny+j;faces.extend([a,a+ny,a+1,a+1,a+ny,a+ny+1])
            mesh=UsdGeom.Mesh.Define(stage,path)
            mesh.CreatePointsAttr(Vt.Vec3fArray(vertices));mesh.CreateFaceVertexCountsAttr([3]*(len(faces)//3))
            mesh.CreateFaceVertexIndicesAttr(faces);mesh.CreateSubdivisionSchemeAttr('none');mesh.CreateDoubleSidedAttr(True)
            UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,UsdGeom.Tokens.vertex).Set(Vt.Vec2fArray(uv))
            mat=make_material(path+'/Material',tuple(item.get('color',[.18,.28,.38])),float(item.get('roughness',.95)))
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat);mark(mesh.GetPrim(),'wrinkled_cloth')
            items.append({'prim':path,'kind':'wrinkled_cloth','size_m':size,
                'visible_geometry':'open wrinkled mesh; not solid cloth volume','contact_method':'static authored surface; not physics settled'})
        else:raise ValueError('Unknown scene edit '+kind)
    bounds.Clear()
    for item in items:
        bound=bounds.ComputeWorldBound(stage.GetPrimAtPath(item['prim'])).ComputeAlignedRange()
        item['world_aabb_m']=[list(bound.GetMin()),list(bound.GetMax())]
    return {'recipe':str(recipe_path),'recipe_sha256':hashlib.sha256(recipe_path.read_bytes()).hexdigest(),
        'description':recipe.get('description',''),'placement_mode':'static review layout, not settled dynamics',
        'items':items}
