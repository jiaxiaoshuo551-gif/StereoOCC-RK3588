"""Small image/point-cloud previews without a GUI or plotting dependency."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw


def depth_color(depth):
    good=np.isfinite(depth)&(depth>0)
    norm=np.clip(np.where(good,depth,4.)/4.,0,1)
    rgb=np.stack((255*(1-norm),180*(1-np.abs(norm*2-1)),255*norm),axis=-1).astype(np.uint8)
    rgb[~good]=0
    return Image.fromarray(rgb)


def voxel_view(labels, semantic, grid, show_floor, size=(640,360)):
    image=Image.new('RGB',size,(30,34,42))
    draw=ImageDraw.Draw(image)
    ids=np.argwhere((labels==1)&((semantic!=1) if not show_floor else True))
    if not len(ids):return image
    points=np.asarray(grid['minimum_m'])+(ids+.5)*grid['voxel_m']
    x,y,z=points.T
    # Oblique view from behind the rig, looking forward into the local volume.
    u=320-y*100+x*23
    v=325-x*63-z*125
    order=np.argsort(-x)
    for q in order:
        i,j,k=ids[q]
        color=(65,160,195) if semantic[i,j,k]==1 else (235,237,240)
        draw.rectangle((u[q]-1.3,v[q]-1.3,u[q]+1.3,v[q]+1.3),fill=color,outline=(100,108,118))
    return image


def create_preview(colors,depths,labels,semantic,grid,path):
    canvas=Image.new('RGB',(1280,1200),(20,24,30))
    draw=ImageDraw.Draw(canvas)
    panels=[Image.fromarray(colors[0]),Image.fromarray(colors[1]),
            depth_color(depths[0]),depth_color(depths[1]),
            voxel_view(labels,semantic,grid,True),voxel_view(labels,semantic,grid,False)]
    captions=['Left rectified RGB','Right rectified RGB',
              'Left axial depth (0-4 m)','Right axial depth (0-4 m)',
              'Observed occupancy: floor blue, obstacles white','Same labels, floor hidden']
    for n,(panel,caption) in enumerate(zip(panels,captions)):
        x=(n%2)*640;y=(n//2)*400
        canvas.paste(panel.resize((640,360)),(x,y+30))
        draw.text((x+10,y+9),caption,fill='white')
    canvas.save(path)


def write_ply(labels,semantic,grid,path):
    ids=np.argwhere(labels==1)
    points=np.asarray(grid['minimum_m'])+(ids+.5)*grid['voxel_m']
    floor=semantic[tuple(ids.T)]==1
    colors=np.where(floor[:,None],np.array([65,160,195]),np.array([235,237,240]))
    with Path(path).open('w') as stream:
        stream.write('ply\nformat ascii 1.0\nelement vertex '+str(len(points))+'\n')
        stream.write('property float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
        for p,c in zip(points,colors):
            stream.write(f'{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {c[0]} {c[1]} {c[2]}\n')
