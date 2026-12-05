"""Acquire the CC0 Innerscene BSC CAD assembly and align its actual deck.

glTF is Y-up with metres. Asset vertices include node matrices and nested TRS.
The station needs +Z up, a worktop at Z=0, front toward -Y and its width along
X. Determine that transform from the dominant horizontal worktop and the sash
or rear wall, and save the measurements alongside the converted USD.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import tempfile
import urllib.request

from wetlab_arena.assets.usd_builder import Surface, fmt, material_usd

ASSET_ID = "class-ii-biosafety-cabinet-1-8-m-on-stand-9c7cbd4e"
PAGE = "https://www.innerscene.com/tools/library/3d-parts/" + ASSET_ID
URL = "https://www.innerscene.com/api/library/" + ASSET_ID + "/download"
LICENSE = "https://creativecommons.org/publicdomain/zero/1.0/"
BUNDLED_GLB = Path(__file__).with_name("usd") / "class-ii-biosafety-cabinet-1-8-m-on-stand.glb"
CONVERSION_VERSION = 3


def _acquire(cache):
    provided = os.environ.get("WETLAB_ASPIRATION_CABINET_GLB")
    if provided:
        source = Path(provided).expanduser()
        if not source.is_file():
            raise FileNotFoundError(f"Cabinet override does not exist: {source}")
        return source
    if BUNDLED_GLB.is_file():
        return BUNDLED_GLB
    path = cache / (ASSET_ID + ".glb")
    if path.is_file():
        return path
    request = urllib.request.Request(URL, headers={"User-Agent":"robot-builder-bench/0.1 (asset acquisition)"})
    temp = None
    try:
        with urllib.request.urlopen(request, timeout=40) as response, tempfile.NamedTemporaryFile(dir=cache,delete=False) as f:
            temp = Path(f.name)
            f.write(response.read(16 * 2**20 + 1))
        data = temp.read_bytes()
        if data[:4] != b"glTF" or len(data) > 16 * 2**20:
            raise ValueError("The response was not the published cabinet GLB")
        temp.replace(path)
    except (OSError, ValueError) as error:
        raise RuntimeError(f"Could not acquire the CC0 cabinet. Download the GLB from {PAGE} and set "
                           "WETLAB_ASPIRATION_CABINET_GLB to that file, then retry.") from error
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return path


def _glb_meshes(path):
    import numpy as np
    data = path.read_bytes()
    if len(data) < 20 or struct.unpack_from("<4sII",data) != (b"glTF",2,len(data)):
        raise ValueError("Expected a glTF 2 binary file")
    offset, binary = 12, None
    while offset < len(data):
        size, kind = struct.unpack_from("<II",data,offset)
        if offset+8+size > len(data):
            raise ValueError("Incomplete GLB chunk")
        value = data[offset+8:offset+8+size]
        if kind == 0x4e4f534a:
            gltf = json.loads(value)
        elif kind == 0x004e4942:
            binary = value
        offset += size+8
    if binary is None:
        raise ValueError("Cabinet has no embedded mesh data")
    types = {5120:"i1",5121:"u1",5122:"<i2",5123:"<u2",5125:"<u4",5126:"<f4"}
    def array(index):
        a = gltf["accessors"][index]
        v = gltf["bufferViews"][a["bufferView"]]
        dtype = np.dtype(types[a["componentType"]])
        dim = {"SCALAR":1,"VEC2":2,"VEC3":3,"VEC4":4}[a["type"]]
        return np.ndarray((a["count"],dim),dtype=dtype,buffer=binary,
                          offset=v.get("byteOffset",0)+a.get("byteOffset",0),
                          strides=(v.get("byteStride",dim*dtype.itemsize),dtype.itemsize))

    def node_matrix(node):
        if "matrix" in node:
            return np.array(node["matrix"]).reshape(4,4).T
        m=np.eye(4)
        x,y,z,w=node.get("rotation",(0,0,0,1))
        m[:3,:3] = np.array([
            [1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
            [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
            [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]]) @ np.diag(node.get("scale",(1,1,1)))
        m[:3,3]=node.get("translation",(0,0,0))
        return m

    meshes=[]
    def walk(index, parent):
        node=gltf["nodes"][index]
        mat=parent @ node_matrix(node)
        if "mesh" in node:
            mesh=gltf["meshes"][node["mesh"]]
            for p in mesh["primitives"]:
                if p.get("mode",4) != 4:
                    continue
                if "KHR_draco_mesh_compression" in p.get("extensions",{}):
                    raise ValueError("This GLB has Draco-compressed geometry; export an uncompressed GLB from its viewer")
                xyz=array(p["attributes"]["POSITION"]) @ mat[:3,:3].T + mat[:3,3]
                # glTF default front +Z becomes -Y in our bench frame.
                xyz=xyz[:,[0,2,1]].copy()
                xyz[:,1]*=-1
                idx=(array(p["indices"]).ravel() if "indices" in p else np.arange(len(xyz))).reshape(-1,3)
                if np.linalg.det(mat[:3,:3])<0:
                    idx = idx[:,::-1]
                material=p.get("material",-1)
                name=node.get("name") or mesh.get("name") or "AssemblyPart"
                meshes.append((name,xyz,idx,material))
        for child in node.get("children",[]):
            walk(child,mat)
    for index in gltf["scenes"][gltf.get("scene",0)]["nodes"]:
        walk(index,np.eye(4))
    if not meshes:
        raise ValueError("No cabinet triangles found")
    return meshes,gltf.get("materials",[])


def _is_glass(mat):
    trans=mat.get("extensions",{}).get("KHR_materials_transmission",{})
    return ("glass" in mat.get("name","").lower() or trans.get("transmissionFactor",0)>.25 or
            mat.get("pbrMetallicRoughness",{}).get("baseColorFactor",[1,1,1,1])[3]<.65)


def _calibrate(meshes, materials):
    import numpy as np
    pts=np.vstack([xyz for _,xyz,_,_ in meshes])
    low,high=pts.min(axis=0),pts.max(axis=0)
    if high[1]-low[1]>high[0]-low[0]:
        for _,xyz,_,_ in meshes:
            xyz[:,[0,1]]=np.column_stack((xyz[:,1],-xyz[:,0]))
        pts=np.vstack([xyz for _,xyz,_,_ in meshes])
        low,high=pts.min(axis=0),pts.max(axis=0)
    size=high-low
    if not (1.7<size[0]<2.15 and .60<size[1]<1.15 and 1.95<size[2]<2.65):
        raise ValueError(f"Unexpected cabinet CAD bounds in metres: {size.tolist()}")
    planes = defaultdict(list)
    work_surface_planes = defaultdict(list)
    glass_y=[]
    for label,xyz,ids,mi in meshes:
        m=materials[mi] if mi>=0 else {}
        tris=xyz[ids]
        center=tris.mean(axis=1)
        normals=np.cross(tris[:,1]-tris[:,0],tris[:,2]-tris[:,0])
        # Exclude the stand's shelves below, lights and exhaust filters above.
        z=center[:,2]-low[2]
        flat=(z>.60)&(z<1.22)&(np.ptp(tris[:,:,2],axis=1)<.0004)&(normals[:,2]>1e-8)
        for t,n in zip(tris[flat],normals[flat]):
            height = round(t[:,2].mean(), 3)
            triangle = (t, n[2] * .5)
            planes[height].append(triangle)
            # This CAD has a larger exterior housing panel directly beneath
            # the stainless insert. Objects rest on the insert's upper face.
            if "work surface" in label.lower():
                work_surface_planes[height].append(triangle)
        if _is_glass(m) or "sash" in label.lower():
            glass_y.extend(center[:,1].tolist())
    if not planes:
        raise ValueError("No horizontal cabinet worktop found in the CAD")
    candidates = work_surface_planes or planes
    deck, triangles=max(candidates.items(),key=lambda entry:sum(area for _,area in entry[1]))
    area=sum(a for _,a in triangles)
    deck_points=np.vstack([t for t,_ in triangles])
    dmin,dmax=deck_points.min(axis=0),deck_points.max(axis=0)
    if area < .2 or dmax[0]-dmin[0]<1.0 or dmax[1]-dmin[1]<.25:
        raise ValueError(f"Ambiguous measured cabinet deck at {deck}m. Area is {area} square metres.")
    center=(dmin+dmax)*.5
    center[2]=deck
    if glass_y and abs(np.median(glass_y)-center[1])>.055:
        flip=np.median(glass_y)>center[1] # place the sash on the front (-Y)
        front_method="sash material or mesh"
    else:
        # Compare square metres of vertical back-facing panel above deck.
        side_areas=np.zeros(2)
        for _,xyz,ids,_ in meshes:
            tris=xyz[ids]
            c=tris.mean(axis=1)
            n=np.cross(tris[:,1]-tris[:,0],tris[:,2]-tris[:,0])
            panel=(c[:,2]>deck+.055)&(c[:,2]<deck+.47)&(abs(n[:,1])>.85*np.linalg.norm(n,axis=1))
            for i,mask in enumerate((c[:,1]<center[1]-.1,c[:,1]>center[1]+.1)):
                side_areas[i]+=abs(n[panel&mask,1]).sum()/2
        if max(side_areas)<.12 or abs(side_areas[0]-side_areas[1])<.05:
            raise ValueError("Unable to distinguish cabinet front from rear panel")
        flip=side_areas[0]>side_areas[1]
        front_method="vertical rear-panel area"
    for _,xyz,_,_ in meshes:
        xyz-=center
        if flip:
            xyz[:,:2]*=-1
    return dict(source_bounds_m=size.tolist(),deck_width_m=float(dmax[0]-dmin[0]),
                deck_depth_m=float(dmax[1]-dmin[1]),deck_area_m2=float(area),
                original_deck_above_floor_m=float(deck-low[2]),front_detected_from=front_method,
                rotated_180=bool(flip))


def _convert(source, path):
    meshes,materials=_glb_meshes(source)
    report=_calibrate(meshes,materials)
    looks=[]
    for i,m in enumerate([*materials,{}]):
        p=m.get("pbrMetallicRoughness",{})
        color=p.get("baseColorFactor",(.72,.73,.75,1))
        # The published sash explicitly uses glTF alpha blending. Treating
        # its two faces as a solid refractive volume obscures the workcell.
        glass=_is_glass(m) and m.get("alphaMode") != "BLEND"
        surface=Surface(f"Finish{i}",tuple(color[:3]),p.get("roughnessFactor",.45),
                        p.get("metallicFactor",0),color[3],
                        glass=glass,thin_walled=glass)
        looks.append(material_usd(surface,"/Cabinet/Looks"))
    with tempfile.NamedTemporaryFile(dir=path.parent,mode="w",suffix=".usda",delete=False) as f:
        tmp=Path(f.name)
        try:
            f.write('#usda 1.0\n(\n defaultPrim="Cabinet"\n upAxis="Z"\n metersPerUnit=1\n)\n')
            f.write(f'def Xform "Cabinet"\n{{\n custom string sourceURL="{PAGE}"\n')
            f.write(' def Scope "Looks"\n {'+"".join(looks)+'\n }\n')
            for i,(name,pts,tri,mi) in enumerate(meshes):
                name=re.sub(r"[^a-zA-Z0-9_]","_",name)[:100]
                f.write(f' def Mesh "Part_{i}_{name}" (prepend apiSchemas=["PhysicsCollisionAPI","PhysicsMeshCollisionAPI","MaterialBindingAPI"])\n {{\n')
                f.write('  uniform token subdivisionScheme="none"\n  uniform token physics:approximation="none"\n  uniform bool doubleSided=1\n')
                f.write('  point3f[] points=['+", ".join(fmt(p) for p in pts)+']\n')
                f.write('  int[] faceVertexCounts=['+",".join(["3"]*len(tri))+']\n')
                f.write('  int[] faceVertexIndices=['+",".join(str(int(x)) for x in tri.ravel())+']\n')
                f.write(f'  rel material:binding=</Cabinet/Looks/Finish{mi if mi>=0 else len(materials)}>\n }}\n')
            f.write('}\n')
            f.flush()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return report


def ensure_cabinet(cache=None):
    cache=Path(cache or Path.home()/".cache"/"wetlab_bench"/"aspiration").expanduser().resolve()
    cache.mkdir(parents=True,exist_ok=True)
    source=_acquire(cache)
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    output=cache/f"cabinet-{digest[:16]}-v{CONVERSION_VERSION}.usda"
    info=output.with_suffix(".json")
    if not output.is_file() or not info.is_file():
        report=_convert(source,output)
        report.update(source=PAGE,download=URL,author="Innerscene",license=LICENSE,sha256=digest)
        info.write_text(json.dumps(report,indent=2)+"\n")
    return output
