"""墙面PBR与客厅布光修订：同机位重新渲染，源资产及试采档案保持可追溯。"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'cache/asset_tools'))
from pxr import Usd,UsdGeom,UsdShade,UsdLux,Sdf,Gf,Vt


# 墙面贴图物理周期1m，不靠随意放大纹理制造双目匹配点。
def wall_material(stage,path,texture_root,tint):
    material=UsdShade.Material.Define(stage,path)
    shader=UsdShade.Shader.Define(stage,path+'/Surface');shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(0.)
    shader.CreateInput('ior',Sdf.ValueTypeNames.Float).Set(1.5)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    uv=UsdShade.Shader.Define(stage,path+'/UV');uv.CreateIdAttr('UsdPrimvarReader_float2')
    uv.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('wall_st')
    for name,file,space in [('Diffuse','diffuse.jpg','sRGB'),('Roughness','roughness.jpg','raw'),('Normal','normal.png','raw')]:
        texture=UsdShade.Shader.Define(stage,path+'/'+name);texture.CreateIdAttr('UsdUVTexture')
        texture.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(os.path.relpath(texture_root/file,ROOT/'assets/scene_library_v2')))
        texture.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set(space)
        texture.CreateInput('wrapS',Sdf.ValueTypeNames.Token).Set('repeat');texture.CreateInput('wrapT',Sdf.ValueTypeNames.Token).Set('repeat')
        texture.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(),'result')
        texture.CreateOutput('rgb',Sdf.ValueTypeNames.Float3);texture.CreateOutput('r',Sdf.ValueTypeNames.Float)
        if name=='Diffuse':
            texture.CreateInput('scale',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*tint,1))
            shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(),'rgb')
        elif name=='Roughness':
            texture.CreateInput('scale',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(.22,.22,.22,1))
            texture.CreateInput('bias',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(.62,.62,.62,0))
            shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).ConnectToSource(texture.ConnectableAPI(),'r')
        else:
            # 正确解码OpenGL法线；仅保留细微表面起伏，不改变米制深度。
            strength=.35
            texture.CreateInput('scale',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2*strength,2*strength,2,1))
            texture.CreateInput('bias',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-strength,-strength,-1,0))
            shader.CreateInput('normal',Sdf.ValueTypeNames.Normal3f).ConnectToSource(texture.ConnectableAPI(),'rgb')
    return material


# 使用网格实际坐标构造面角UV，墙面、天花和补墙均按米铺贴。
def metric_uv(mesh):
    points=np.asarray(mesh.GetPointsAttr().Get(),dtype=float)
    counts=mesh.GetFaceVertexCountsAttr().Get();indices=np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    transformed=np.array([UsdGeom.Xformable(mesh.GetPrim()).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).Transform(Gf.Vec3d(*p)) for p in points])
    result=[];offset=0
    for count in counts:
        face=transformed[indices[offset:offset+count]];offset+=count
        normal=np.cross(face[1]-face[0],face[2]-face[0]);axis=int(np.argmax(abs(normal)))
        axes=[1,2] if axis==0 else [0,2] if axis==1 else [0,1]
        uv=face[:,axes]
        result.extend(uv.tolist())
    primvar=UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('wall_st',Sdf.ValueTypeNames.TexCoord2fArray,UsdGeom.Tokens.faceVarying)
    primvar.Set(Vt.Vec2fArray(result))


# 增加可见灯具面板与对应面光源，避免用相机随动光或图像后期提亮。
def ceiling_panel(stage,name,position,intensity):
    parent='/Scene/LightingRevision/'+name
    material=UsdShade.Material.Define(stage,parent+'/Material')
    shader=UsdShade.Shader.Define(stage,parent+'/Material/Surface');shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.82,.82,.79))
    shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.55)
    shader.CreateInput('emissiveColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.5,1.44,1.35))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    panel=UsdGeom.Cube.Define(stage,parent+'/Fixture');panel.CreateSizeAttr(1)
    panel.AddTranslateOp().Set(Gf.Vec3d(*position));panel.AddScaleOp().Set(Gf.Vec3f(1.6,.55,.035))
    UsdShade.MaterialBindingAPI.Apply(panel.GetPrim()).Bind(material)
    lamp=UsdLux.RectLight.Define(stage,parent+'/Light');lamp.CreateWidthAttr(1.55);lamp.CreateHeightAttr(.5)
    lamp.CreateIntensityAttr(intensity);lamp.CreateColorAttr(Gf.Vec3f(1,.97,.92))
    lamp.AddTranslateOp().Set(Gf.Vec3d(position[0],position[1],position[2]-.025))
    lamp.GetPrim().CreateAttribute('stereo:lightRole',Sdf.ValueTypeNames.String).Set('interior')


# 逐场景修订并保持原4个机位，拒收空洞时仍展示失败状态，不换点隐藏。
def main():
    config=ROOT/'config/scene_pool_v2';statefile=config/'build_status.json'
    state=json.loads(statefile.read_text())
    textures=ROOT/'assets/material_library/white_plaster_02'
    assert all((textures/name).exists() for name in ['diffuse.jpg','roughness.jpg','normal.png'])
    for index,key in enumerate(['white','dining','modern']):
        entry=next(s for s in state['scenes'] if s['id']==key)
        previous=Path(entry['revision']);destination=ROOT/'assets/scene_library_v2'/(key+'_surface_v2.usda')
        assert not destination.exists(),'Use a new revision rather than overwrite'
        stage=Usd.Stage.CreateNew(str(destination));UsdGeom.SetStageUpAxis(stage,'Z');UsdGeom.SetStageMetersPerUnit(stage,1.)
        root=UsdGeom.Xform.Define(stage,'/Scene');root.GetPrim().GetReferences().AddReference(previous.name);stage.SetDefaultPrim(root.GetPrim())
        tint={'white':(.91,.90,.87),'dining':(.79,.75,.68),'modern':(.93,.92,.89)}[key]
        material=wall_material(stage,'/Scene/WallSurfaceRevision',textures,tint)
        modified=[]
        for prim in list(stage.Traverse()):
            if not prim.IsA(UsdGeom.Mesh):continue
            binding=UsdShade.MaterialBindingAPI(prim);old=binding.ComputeBoundMaterial()[0]
            # 仅替换真正的墙体/补墙，不按“白色”或Paint名称批量替换家具。
            is_wall=old and old.GetPath().name=='WallsBSDF'
            is_completion=prim.GetName()=='ClosingWall'
            if not (is_wall or is_completion):continue
            metric_uv(UsdGeom.Mesh(prim));binding.Bind(material)
            modified.append(str(prim.GetPath()))
        lighting=[]
        if key=='white':
            for y in [-2.1,-4.8,-7.1]:
                ceiling_panel(stage,'Ceiling'+str(len(lighting)),(.22,y,3.07),1800.)
                lighting.append({'type':'ceiling_panel','position':[.22,y,3.07],'intensity':1800.,'role':'interior'})
            for prim in stage.Traverse():
                if prim.HasAPI(UsdLux.LightAPI) and 'SourceArea' in prim.GetName():
                    a=prim.GetAttribute('inputs:intensity');a.Set(float(a.Get())*1.8)
        stage.GetRootLayer().Save()
        revision={'source':str(previous),'revision':str(destination),'geometry_changed':bool(lighting),
                  'material_source':json.loads((textures/'source.json').read_text()),
                  'changes':[{'kind':'wall_pbr','prim':p,'tile_m':[1,1],'normal_strength':.35,'roughness_range':[.62,.84]} for p in modified]+
                            [{'kind':'interior_ceiling_fixture','prim':'/Scene/LightingRevision','details':lighting}] if lighting else
                            [{'kind':'wall_pbr','prim':p,'tile_m':[1,1],'normal_strength':.35,'roughness_range':[.62,.84]} for p in modified],
                  'accepted':False}
        destination.with_suffix('.json').write_text(json.dumps(revision,ensure_ascii=False,indent=2))
        previous_output=entry['output'];entry['previous_output']=previous_output;entry['revision']=str(destination)
        output=ROOT/'data/scene_library_v2'/(key+'_surface_v2')
        entry.update(output=str(output),state='rendering',accepted=False)
        state['status']='refining_surfaces';statefile.write_text(json.dumps(state,ensure_ascii=False,indent=2))
        log=ROOT/'logs'/('surface_v2_'+key+'.log')
        command=['bash','run.sh','--environment-usd',str(destination),'--pose-manifest',str(config/(key+'_views.json')),
                 '--output',str(output),'--scene-id',str(81000+index),'--width','640','--renderer','PathTracing',
                 '--samples-per-pixel','256','--max-bounces','12','--denoiser','--preview-every','1']
        with log.open('w') as out:result=subprocess.run(command,cwd=ROOT,stdout=out,stderr=subprocess.STDOUT)
        count=len(list(output.glob('s*_p*/metadata.json')))
        entry.update(state='awaiting_review' if result.returncode==0 and count==4 else 'needs_work',samples=count,log=str(log))
        statefile.write_text(json.dumps(state,ensure_ascii=False,indent=2))
        print('SURFACE_REVISION',key,result.returncode,count,flush=True)
    state['status']='display_data_ready';statefile.write_text(json.dumps(state,ensure_ascii=False,indent=2))
    subprocess.run([sys.executable,'scripts/export_scene_library.py'],cwd=ROOT,check=True)


if __name__=='__main__':main()
