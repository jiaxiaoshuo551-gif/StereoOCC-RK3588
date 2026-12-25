"""每场景20组的轻量网页导出：双目、深度、俯视BEV；原始标签保留在采集目录。"""
import json
import math
from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
WEB=ROOT/'scene_library'


# 固定0.1–6m色标供场景间比较；完整深度不裁剪，无返回像素单独着灰。
def depth_rgb(depth):
    value=np.clip((depth-.1)/5.9,0,1)
    anchors=np.array([[38,38,115],[30,130,210],[40,200,160],[245,215,50],[200,45,35]],float)
    at=np.nan_to_num(value,nan=0,posinf=1,neginf=0)*4
    lo=np.minimum(at.astype(int),3);fraction=at-lo
    rgb=anchors[lo]*(1-fraction[...,None])+anchors[lo+1]*fraction[...,None]
    rgb[~np.isfinite(depth)|(depth<=0)]=[65,69,75]
    return rgb.astype(np.uint8)


# 两眼并排，机位和文件一一对应，不用不同机位拼接预览。
def pair_image(left,right,title,output,depth=False):
    left=Image.fromarray(left) if isinstance(left,np.ndarray) else Image.open(left).convert('RGB')
    right=Image.fromarray(right) if isinstance(right,np.ndarray) else Image.open(right).convert('RGB')
    width,height=left.size;canvas=Image.new('RGB',(width*2,height+28),(245,246,242));draw=ImageDraw.Draw(canvas)
    canvas.paste(left,(0,28));canvas.paste(right,(width,28))
    draw.text((10,7),'LEFT / '+title,fill='black');draw.text((width+10,7),'RIGHT / '+title,fill='black')
    canvas.save(output,quality=90)


# 相机BEV坐标：前向朝上、左侧朝左；沿高度投影，占用障碍优先于地面/空闲。
def bev_image(folder,meta,output):
    with np.load(folder/'labels.npz') as data:
        sem=data['surface_class'];occ=data['occupancy']
    obstacle=(sem==2).any(2);floor=(sem==1).any(2);free=(occ==0).any(2)
    colour=np.full((*obstacle.shape,3),[75,81,89],np.uint8)
    colour[free]=[232,235,229];colour[floor]=[85,158,203];colour[obstacle]=[235,132,53]
    # 数组为[X前,Y左,Z上]，图像两轴都倒序以令远处在上、左侧在左。
    grid=Image.fromarray(colour[::-1,::-1]).resize((500,500),Image.Resampling.NEAREST)
    canvas=Image.new('RGB',(600,580),(245,246,242));canvas.paste(grid,(50,38));draw=ImageDraw.Draw(canvas)
    draw.text((50,10),'TOP BEV / visible surfaces / 3m x 3m / 3cm',fill='black')
    minimum=np.array(meta['grid']['minimum_m']);shape=np.array(meta['grid']['shape']);size=float(meta['grid']['voxel_m'])
    extent=shape*size
    for forward in [0,1,2,3]:
        y=38+500*(1-(forward-minimum[0])/extent[0]);draw.line((50,y,550,y),fill=(165,172,169),width=1);draw.text((12,y-7),str(forward)+'m',fill='black')
    for lateral in [-1.5,-.5,.5,1.5]:
        x=50+500*(1-(lateral-minimum[1])/extent[1]);draw.line((x,38,x,538),fill=(165,172,169),width=1)
    draw.polygon([(294,535),(306,535),(300,523)],fill=(30,45,35));draw.text((50,547),'orange: obstacle   blue: floor   white: free   grey: unknown',fill='black')
    draw.text((50,563),'Camera frame; height band +/-0.48m; unknown is not free.',fill='black');canvas.save(output)


# 仅导出当前已保存样本；下载中/失败与20组完成分开登记。
def export_preview(state):
    baseline=json.loads((ROOT/'config/audit20_v1/source_catalog.json').read_text())
    entries=[]
    blockfile=ROOT/'config/audit20_v1/blocked_scenes.json'
    blocked=json.loads(blockfile.read_text()) if blockfile.exists() else {}
    for progress in state['scenes']:
        progress=dict(progress)
        if progress['id'] in blocked:progress.update(state='blocked_geometry',samples=0,error=blocked[progress['id']])
        entry=next(e for e in baseline['scenes'] if e['id']==progress['id']).copy()
        entry.pop('floor_variants',None);entry.pop('preferred_floor_variant',None)
        entry['views']=[];entry['quota']=[20,20];entry['capture_audit']=progress
        output=Path(progress['output']) if progress.get('output') else None
        if progress.get('state')=='blocked_geometry':output=None
        for index,path in enumerate(sorted(output.glob('s*_p*/metadata.json')) if output else []):
            folder=path.parent;meta=json.loads(path.read_text());dest=WEB/'assets/audit20_v1'/entry['id']
            # 重采版本即使sample_id相同也使用独立URL，避免复用已撤下批次的图像缓存。
            if output.name!=entry['id']:dest=dest/output.name
            dest=dest/folder.name;dest.mkdir(parents=True,exist_ok=True)
            images={key:str((dest/(key+ext)).relative_to(WEB)).replace('\\','/') for key,ext in [('stereo','.jpg'),('depth','.jpg'),('bev','.png')]}
            if not (dest/'stereo.jpg').exists():
                pair_image(folder/'left.png',folder/'right.png','RGB',dest/'stereo.jpg')
                with np.load(folder/'depth.npz') as depth:pair_image(depth_rgb(depth['left_z_m']),depth_rgb(depth['right_z_m']),'axial depth 0.1-6m',dest/'depth.jpg')
                bev_image(folder,meta,dest/'bev.png');shutil.copyfile(path,dest/'metadata.json')
            rgb=np.asarray(Image.open(folder/'left.png').convert('RGB'));lum=rgb@np.array([.2126,.7152,.0722]);dark=rgb.max(2)<30
            flags=[]
            if np.median(lum)<45:flags.append('整体偏暗，需检查照明')
            if dark[:round(len(dark)*.45)].mean()>.5:flags.append('上半部暗区较多，需检查')
            entry['views'].append({'id':folder.name,'label':f'机位 {index+1:02d}','images':images,
                'metadata':str((dest/'metadata.json').relative_to(WEB)).replace('\\','/'),'source_directory':str(folder),
                'pose':meta.get('collection',{}).get('pose',{}),'review_flags':flags,
                'metrics':{'median_luminance':round(float(np.median(lum)),1),'upper_dark_fraction':float(dark[:round(len(dark)*.45)].mean())}})
        entry['status']='needs_work' if progress.get('error') or progress.get('state') in ['needs_work','blocked_geometry'] else 'awaiting_review'
        entry['notes']=[f'本轮固定场景布局，目标20组不同低机位，当前完成{len(entry["views"])}组。','仅用于场景检查；双目、深度与俯视BEV来自同一组。']
        if progress.get('error'):entry['notes'].append(progress['error'])
        entry['issues']=list(dict.fromkeys(flag for v in entry['views'] for flag in v['review_flags']))
        if progress.get('rejected_count'):entry['issues'].append(f'{progress["rejected_count"]}个机位被质量检查拒收，记录保留。')
        entries.append(entry)
    catalog={**baseline,'preview_mode':'audit20','scenes':entries,'audit20_state':state['state']}
    temp=WEB/'catalog.tmp';temp.write_text(json.dumps(catalog,ensure_ascii=False,indent=2));temp.replace(WEB/'catalog.json')


if __name__=='__main__':export_preview(json.loads((ROOT/'config/audit20_v1/status.json').read_text()))
