"""Small helpers for writing ``.usda`` text: meshes, RTX-ready materials, lights and cameras.

The labware generator and the room generator both write plain text so that neither needs ``pxr``.
Every material is authored twice on the same prim, as Isaac Sim's own assets are: an MDL shader
(``OmniPBR`` or ``OmniGlass``) that the RTX renderers use, and a ``UsdPreviewSurface`` network that
every other USD renderer falls back to.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

Vec3 = tuple[float, float, float]


def fmt(values) -> str:
    return "(" + ", ".join(f"{v:.6g}" for v in values) + ")"


def fmt_list(rows) -> str:
    return "[" + ", ".join(fmt(r) for r in rows) + "]"


# -- materials ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Surface:
    """A physically based surface. Texture paths are relative to the layer that uses them."""

    name: str
    colour: Vec3 = (0.8, 0.8, 0.8)
    roughness: float = 0.5
    metallic: float = 0.0
    opacity: float = 1.0
    ior: float = 1.5
    glass: bool = False  # refractive: OmniGlass under RTX
    thin_walled: bool = False
    emissive: Vec3 | None = None
    emissive_nits: float = 0.0
    albedo_map: str | None = None
    roughness_map: str | None = None
    normal_map: str | None = None


def _texture(path: str, shader: str, name: str, colour: bool, normal: bool = False) -> str:
    extra = ""
    if normal:
        extra = "\n                float4 inputs:scale = (2, 2, 2, 1)\n                float4 inputs:bias = (-1, -1, -1, 0)"
    return f"""
            def Shader "{name}"
            {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @{path}@
                token inputs:sourceColorSpace = "{'sRGB' if colour else 'raw'}"
                token inputs:wrapS = "repeat"
                token inputs:wrapT = "repeat"{extra}
                float2 inputs:st.connect = <{shader}/St.outputs:result>
                float outputs:r
                float3 outputs:rgb
            }}"""


def material_usd(surface: Surface, looks_path: str) -> str:
    """One Material prim with an MDL surface for RTX and a UsdPreviewSurface fallback."""
    s, path = surface, f"{looks_path}/{surface.name}"
    textured = any((s.albedo_map, s.roughness_map, s.normal_map))
    preview = [
        'uniform token info:id = "UsdPreviewSurface"',
        f"float inputs:metallic = {s.metallic:.4g}",
        f"float inputs:opacity = {s.opacity:.4g}",
        f"float inputs:ior = {s.ior:.4g}",
        "int inputs:useSpecularWorkflow = 0",
    ]
    preview.append(
        f"color3f inputs:diffuseColor.connect = <{path}/Albedo.outputs:rgb>" if s.albedo_map else f"color3f inputs:diffuseColor = {fmt(s.colour)}"
    )
    preview.append(
        f"float inputs:roughness.connect = <{path}/Roughness.outputs:r>" if s.roughness_map else f"float inputs:roughness = {s.roughness:.4g}"
    )
    if s.normal_map:
        preview.append(f"normal3f inputs:normal.connect = <{path}/Normal.outputs:rgb>")
    if s.emissive is not None:
        preview.append(f"color3f inputs:emissiveColor = {fmt(s.emissive)}")
    readers = ""
    if textured:
        readers += f"""
            def Shader "St"
            {{
                uniform token info:id = "UsdPrimvarReader_float2"
                string inputs:varname = "st"
                float2 outputs:result
            }}"""
        if s.albedo_map:
            readers += _texture(s.albedo_map, path, "Albedo", colour=True)
        if s.roughness_map:
            readers += _texture(s.roughness_map, path, "Roughness", colour=False)
        if s.normal_map:
            readers += _texture(s.normal_map, path, "Normal", colour=False, normal=True)

    if s.glass:
        mdl_name = "OmniGlass"
        mdl = [
            f"color3f inputs:glass_color = {fmt(s.colour)}",
            f"float inputs:glass_ior = {s.ior:.4g}",
            f"float inputs:frosting_roughness = {s.roughness:.4g}",
            f"bool inputs:thin_walled = {int(s.thin_walled)}",
        ]
    else:
        mdl_name = "OmniPBR"
        mdl = [
            f"color3f inputs:diffuse_color_constant = {fmt(s.colour)}",
            f"float inputs:reflection_roughness_constant = {s.roughness:.4g}",
            f"float inputs:metallic_constant = {s.metallic:.4g}",
        ]
        if s.albedo_map:
            mdl.append(f'asset inputs:diffuse_texture = @{s.albedo_map}@ (\n                    colorSpace = "sRGB"\n                )')
        if s.roughness_map:
            mdl.append(f'asset inputs:reflectionroughness_texture = @{s.roughness_map}@ (\n                    colorSpace = "raw"\n                )')
            mdl.append("float inputs:reflection_roughness_texture_influence = 1")
        if s.normal_map:
            mdl.append(f'asset inputs:normalmap_texture = @{s.normal_map}@ (\n                    colorSpace = "raw"\n                )')
        if s.opacity < 1.0:
            mdl += ["bool inputs:enable_opacity = 1", f"float inputs:opacity_constant = {s.opacity:.4g}"]
        if s.emissive is not None:
            mdl += [
                "bool inputs:enable_emission = 1",
                f"color3f inputs:emissive_color = {fmt(s.emissive)}",
                f"float inputs:emissive_intensity = {s.emissive_nits:.6g}",
            ]
    joiner = "\n                "
    return f"""
        def Material "{s.name}"
        {{
            token outputs:surface.connect = <{path}/Preview.outputs:surface>
            token outputs:mdl:surface.connect = <{path}/Mdl.outputs:out>

            def Shader "Mdl"
            {{
                uniform token info:implementationSource = "sourceAsset"
                uniform asset info:mdl:sourceAsset = @{mdl_name}.mdl@
                uniform token info:mdl:sourceAsset:subIdentifier = "{mdl_name}"
                {joiner.join(mdl)}
                token outputs:out
            }}

            def Shader "Preview"
            {{
                {joiner.join(preview)}
                token outputs:surface
            }}{readers}
        }}"""


# -- meshes ---------------------------------------------------------------------------------


@dataclass
class MeshData:
    points: list = field(default_factory=list)
    counts: list = field(default_factory=list)
    indices: list = field(default_factory=list)
    uvs: list | None = None  # one (u, v) per face corner
    normals: list | None = None  # one normal per face corner

    def extend(self, other: "MeshData") -> None:
        offset = len(self.points)
        self.points += other.points
        self.counts += other.counts
        self.indices += [i + offset for i in other.indices]
        if other.uvs is not None:
            self.uvs = (self.uvs or []) + other.uvs
        if other.normals is not None:
            self.normals = (self.normals or []) + other.normals


def box(low: Vec3, high: Vec3, chamfer: float = 0.0, uv_scale: float = 1.0, uv_origin: Vec3 = (0.0, 0.0, 0.0)) -> MeshData:
    """An axis-aligned box, optionally with chamfered edges, with texture coordinates in metres.

    Real furniture has no razor edges; a 1-2 mm chamfer is what catches the light along them.
    """
    centre = [(a + b) / 2 for a, b in zip(low, high)]
    c = min(chamfer, *(0.49 * (b - a) for a, b in zip(low, high)))
    data, index = MeshData(uvs=[]), {}
    for corner in range(8):
        sign = [(corner >> a) & 1 for a in range(3)]
        for axis in range(3) if c > 0 else (0,):
            p = [high[a] if sign[a] else low[a] for a in range(3)]
            if c > 0:
                for a in range(3):
                    if a != axis:
                        p[a] += -c if sign[a] else c
            index[(corner, axis)] = len(data.points)
            data.points.append(tuple(p))
    if c <= 0:
        for corner in range(8):
            index[(corner, 1)] = index[(corner, 2)] = index[(corner, 0)]

    def add(face: list[int]) -> None:
        pts = [data.points[i] for i in face]
        u = [pts[1][a] - pts[0][a] for a in range(3)]
        v = [pts[-1][a] - pts[0][a] for a in range(3)]
        normal = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
        mid = [sum(p[a] for p in pts) / len(pts) - centre[a] for a in range(3)]
        if sum(n * m for n, m in zip(normal, mid)) < 0:
            face, pts, normal = face[::-1], pts[::-1], [-n for n in normal]
        axis = max(range(3), key=lambda a: abs(normal[a]))
        ua, va = [a for a in range(3) if a != axis]
        data.counts.append(len(face))
        data.indices += face
        data.uvs += [((p[ua] - uv_origin[ua]) / uv_scale, (p[va] - uv_origin[va]) / uv_scale) for p in pts]

    for axis in range(3):
        a, b = [x for x in range(3) if x != axis]
        for side in (0, 1):
            ring = [(side << axis) | (i << a) | (j << b) for i, j in ((0, 0), (1, 0), (1, 1), (0, 1))]
            add([index[(corner, axis)] for corner in ring])
    if c > 0:
        for axis in range(3):  # the twelve edges, grouped by the axis they run along
            a, b = [x for x in range(3) if x != axis]
            for i in (0, 1):
                for j in (0, 1):
                    c0 = (i << a) | (j << b)
                    c1 = c0 | (1 << axis)
                    add([index[(c0, a)], index[(c1, a)], index[(c1, b)], index[(c0, b)]])
        for corner in range(8):
            add([index[(corner, 0)], index[(corner, 1)], index[(corner, 2)]])
    return data


def lathe(profile: list[tuple[float, float]], segments: int, smooth: bool = True) -> MeshData:
    """Revolve a closed ``(radius, z)`` polyline about +Z.

    With ``smooth`` each face corner carries the normal of its profile segment turned to the
    corner's angle, so the surface shades round about the axis and stays crisp at profile corners.
    """
    data = MeshData(normals=[] if smooth else None)
    ring_start = []
    for radius, z in profile:
        ring_start.append(len(data.points))
        if radius <= 1.0e-9:
            data.points.append((0.0, 0.0, z))
        else:
            data.points += [
                (radius * math.cos(2 * math.pi * k / segments), radius * math.sin(2 * math.pi * k / segments), z) for k in range(segments)
            ]
    for i in range(len(profile)):
        j = (i + 1) % len(profile)
        (r_i, z_i), (r_j, z_j) = profile[i], profile[j]
        on_axis_i, on_axis_j = r_i <= 1.0e-9, r_j <= 1.0e-9
        if on_axis_i and on_axis_j:
            continue
        # Outward normal of this profile segment for a profile that runs counter-clockwise in (r, z).
        length = math.hypot(r_j - r_i, z_j - z_i) or 1.0
        n_r, n_z = (z_j - z_i) / length, -(r_j - r_i) / length
        for k in range(segments):
            k_next = (k + 1) % segments
            a0, a1 = 2 * math.pi * k / segments, 2 * math.pi * k_next / segments
            if on_axis_i:
                face, angles = [ring_start[i], ring_start[j] + k_next, ring_start[j] + k], [(a0 + a1) / 2, a1, a0]
            elif on_axis_j:
                face, angles = [ring_start[i] + k, ring_start[i] + k_next, ring_start[j]], [a0, a1, (a0 + a1) / 2]
            else:
                face = [ring_start[i] + k, ring_start[i] + k_next, ring_start[j] + k_next, ring_start[j] + k]
                angles = [a0, a1, a1, a0]
            data.counts.append(len(face))
            data.indices += face
            if smooth:
                data.normals += [(n_r * math.cos(a), n_r * math.sin(a), n_z) for a in angles]
    return data


def round_profile(profile: list[tuple[float, float]], radii: float | list[float], steps: int = 4) -> list[tuple[float, float]]:
    """Fillet the corners of a closed ``(r, z)`` profile that are off the axis (one radius, or one per corner)."""
    out, n = [], len(profile)
    for i, (r, z) in enumerate(profile):
        (r0, z0), (r1, z1) = profile[i - 1], profile[(i + 1) % n]
        radius = radii[i] if isinstance(radii, (list, tuple)) else radii
        if r <= 1.0e-9 or radius <= 0:
            out.append((r, z))
            continue
        d0, d1 = math.hypot(r0 - r, z0 - z), math.hypot(r1 - r, z1 - z)
        cut = min(radius, 0.45 * d0, 0.45 * d1)
        if cut <= 1.0e-6:
            out.append((r, z))
            continue
        start = (r + (r0 - r) / d0 * cut, z + (z0 - z) / d0 * cut)
        end = (r + (r1 - r) / d1 * cut, z + (z1 - z) / d1 * cut)
        for s in range(steps + 1):  # quadratic Bezier through the corner
            t = s / steps
            out.append(
                (
                    (1 - t) ** 2 * start[0] + 2 * t * (1 - t) * r + t * t * end[0],
                    (1 - t) ** 2 * start[1] + 2 * t * (1 - t) * z + t * t * end[1],
                )
            )
    return out


def transformed(data: MeshData, translate: Vec3 = (0, 0, 0), yaw_deg: float = 0.0, axis: str = "Z") -> MeshData:
    """Lay a +Z-axis mesh along another axis, turn it about Z, and move it."""
    cos_y, sin_y = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))

    def turn(p):
        x, y, z = p
        if axis == "X":
            x, y, z = z, y, -x
        elif axis == "Y":
            x, y, z = x, z, -y
        return (x * cos_y - y * sin_y, x * sin_y + y * cos_y, z)

    out = MeshData(counts=list(data.counts), indices=list(data.indices), uvs=data.uvs)
    out.points = [tuple(a + b for a, b in zip(turn(p), translate)) for p in data.points]
    out.normals = [turn(n) for n in data.normals] if data.normals is not None else None
    return out


def mesh_usd(name: str, data: MeshData, material_path: str | None, indent: int = 4, extra: str = "") -> str:
    pad = " " * indent
    lines = [
        'uniform token subdivisionScheme = "none"',
        "uniform bool doubleSided = 1",
        f"point3f[] points = {fmt_list(data.points)}",
        f"int[] faceVertexCounts = {data.counts}",
        f"int[] faceVertexIndices = {data.indices}",
    ]
    if data.normals is not None:
        lines.append(f'normal3f[] primvars:normals = {fmt_list(data.normals)} (\n{pad}        interpolation = "faceVarying"\n{pad}    )')
    if data.uvs is not None:
        lines.append(f'texCoord2f[] primvars:st = {fmt_list(data.uvs)} (\n{pad}        interpolation = "faceVarying"\n{pad}    )')
    if material_path:
        lines.append(f"rel material:binding = <{material_path}>")
    body = f"\n{pad}    ".join(lines)
    return f"""
{pad}def Mesh "{name}" (
{pad}    prepend apiSchemas = ["MaterialBindingAPI"]
{pad})
{pad}{{
{pad}    {body}{extra}
{pad}}}"""


# -- cameras --------------------------------------------------------------------------------


def look_at_matrix(eye: Vec3, target: Vec3, up: Vec3 = (0.0, 0.0, 1.0)) -> list[list[float]]:
    """Row-major USD transform of a camera at ``eye`` looking at ``target`` (cameras look down -Z)."""

    def sub(a, b):
        return [x - y for x, y in zip(a, b)]

    def norm(a):
        length = math.sqrt(sum(x * x for x in a)) or 1.0
        return [x / length for x in a]

    def cross(a, b):
        return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]

    back = norm(sub(eye, target))
    right = norm(cross(up, back))
    true_up = cross(back, right)
    return [[*right, 0.0], [*true_up, 0.0], [*back, 0.0], [*eye, 1.0]]


def camera_usd(name: str, eye: Vec3, target: Vec3, focal_mm: float, f_stop: float = 0.0, indent: int = 4) -> str:
    pad = " " * indent
    matrix = look_at_matrix(eye, target)
    focus = math.dist(eye, target)
    rows = ", ".join("(" + ", ".join(f"{v:.8g}" for v in row) + ")" for row in matrix)
    return f"""
{pad}def Camera "{name}"
{pad}{{
{pad}    float focalLength = {focal_mm:.5g}
{pad}    float horizontalAperture = 36
{pad}    float verticalAperture = 20.25
{pad}    float fStop = {f_stop:.4g}
{pad}    float focusDistance = {focus:.5g}
{pad}    float2 clippingRange = (0.02, 100)
{pad}    matrix4d xformOp:transform = ( {rows} )
{pad}    uniform token[] xformOpOrder = ["xformOp:transform"]
{pad}}}"""
