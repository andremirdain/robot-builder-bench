"""What the kit's parts look like: detailed models, one per part type, drawn over the simple shapes
that collide and have mass.

A part type's model is a function registered with ``@model``::

    from robot_builder.cad import model
    from robot_builder.cad.mesh import box, cylinder

    @model("servo_s", "servo_m", "servo_l", "servo_xl")
    def servo(part_type: str, params: dict, build) -> dict:
        ...
        return {"case": [...meshes...], "horn": [...meshes...]}

It gets the part's type name, its parameters as written in the design, and the ``PartBuild`` the kit
made for exactly those parameters (``build.geoms``: the collision shapes with their sizes, positions
and groups; ``build.ports``; ``build.joints``). It returns, for each **group** of the part (the rigid
pieces a joint moves against each other, e.g. ``case`` and ``horn``), a list of meshes in the part's
own frame at the zero configuration: the same frame ``GeomSpec.pos`` and ``PortSpec.pos`` use.

Rules a model keeps, so that what is seen is what is simulated:

* It is modular: nothing reaches into a neighbouring part, and every port face stays where
  ``build.ports`` says, flat and free, so parts still meet exactly at their ports.
* It stays within about 2 mm of the collision shapes of its group (detail is carved into the
  envelope or sits just on it), and fills them: no part looks much smaller than what collides.
* It changes nothing but looks: masses, joints, limits, prices and collisions stay in ``kit.py``.

A part type without a model, or whose model raises, is drawn from its collision shapes with
bevelled edges (``fallback``). ``RBB_CAD=0`` in the environment turns all of this off.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
from typing import Callable

import numpy as np

from robot_builder.cad import mesh as _mesh
from robot_builder.cad.mesh import MATERIALS, PBR, Mesh, merge

MODELS: dict[str, Callable] = {}
KNOWS_FREE_PORTS: set = set()  # part types whose model takes a fourth argument, ``free``
# The material names of kit.py's collision shapes, as visual materials.
FROM_KIT = {"aluminium": "aluminium", "steel": "steel", "housing": "plastic_black", "rubber": "rubber", "pla": "pla", "tpu": "tpu", "sensor": "pcb", "wheel": "rubber", "glide": "plastic_white"}


def enabled() -> bool:
    return os.environ.get("RBB_CAD", "1") not in ("0", "false", "no")


def model(*part_types: str):
    def register(function: Callable) -> Callable:
        takes_free = "free" in inspect.signature(function).parameters
        for part_type in part_types:
            MODELS[part_type] = function
            (KNOWS_FREE_PORTS.add if takes_free else KNOWS_FREE_PORTS.discard)(part_type)
        return function

    return register


def shape(geom, chamfer: float | None = None, material: str | None = None) -> Mesh:
    """One collision shape of kit.py as a mesh with bevelled edges, where it is in the part frame."""
    material = material or FROM_KIT.get(geom.material, "aluminium")
    if geom.shape == "box":
        bevel = min(0.0015, 0.2 * min(geom.size)) if chamfer is None else chamfer
        solid = _mesh.box(geom.size, chamfer=bevel, material=material)
    elif geom.shape == "cylinder":
        bevel = min(0.001, 0.2 * min(geom.size)) if chamfer is None else chamfer
        solid = _mesh.cylinder(geom.size[0], geom.size[1], chamfer=bevel, material=material)
    elif geom.shape == "hull":
        from robot_builder.shapes import hull_faces

        corners = np.asarray(geom.points, dtype=float)
        vertices, faces = [], []
        for face in hull_faces(geom.points):  # flat faces with their own corners, so edges stay crisp
            start = len(vertices)
            vertices.extend(corners[list(face)])
            faces.extend((start, start + k, start + k + 1) for k in range(1, len(face) - 1))
        solid = Mesh(np.asarray(vertices, dtype=float), np.asarray(faces, dtype=int), material)
    else:
        solid = _mesh.sphere(geom.size[0], material=material)
    return solid.moved(geom.pos, geom.euler)


def fallback(build) -> dict:
    out: dict[str, list] = {}
    for geom in build.geoms:
        out.setdefault(geom.group, []).append(shape(geom))
    return out


def visuals(part_type: str, params: dict, build, free: tuple | None = None) -> dict:
    """group -> meshes (one per material) for one part. Never raises: a model that fails falls back.

    ``free`` names the ports of this part that nothing is attached to in the design (None when the
    part is looked at on its own: then every port counts as used). A model that takes a fourth
    argument ``free`` may finish those faces, e.g. cap the open end of a beam; it must still stay
    within its envelope and must never cover a port that is not in ``free``."""
    function = MODELS.get(part_type)
    made = None
    if function is not None:
        try:
            if part_type in KNOWS_FREE_PORTS:
                made = function(part_type, dict(params), build, free=tuple(free or ()))
            else:
                made = function(part_type, dict(params), build)
        except Exception as problem:  # noqa: BLE001 - a picture must never stop a simulation
            if os.environ.get("RBB_CAD_STRICT"):
                raise
            print(f"cad: the model of {part_type} failed ({type(problem).__name__}: {problem}); drawing its plain shapes")
    if made is None:
        made = fallback(build)
    out = {}
    for group in build.groups:
        meshes = [m for m in made.get(group, []) if m is not None]
        for m in meshes:
            if m.material not in MATERIALS:
                raise KeyError(f"cad: {part_type} uses an unknown material {m.material!r}")
        out[group] = merge(meshes)
    return out


def asset_name(part_type: str, params: dict, group: str, material: str, free: tuple = ()) -> str:
    key = json.dumps([part_type, params, group, material, list(free) if part_type in KNOWS_FREE_PORTS else []], sort_keys=True, default=str)
    return "cad_" + hashlib.sha1(key.encode()).hexdigest()[:12]


def mesh_xml(name: str, mesh: Mesh) -> str:
    vertices = " ".join(f"{v:.5f}" for v in np.asarray(mesh.vertices, dtype=float).ravel())
    faces = " ".join(str(int(i)) for i in np.asarray(mesh.faces, dtype=int).ravel())
    return f'    <mesh name="{name}" inertia="shell" vertex="{vertices}" face="{faces}"/>'


def materials_xml(used) -> list[str]:
    lines = []
    for name in sorted(used):
        rgba, specular, shininess, reflectance = MATERIALS[name]
        lines.append(f'    <material name="cad_{name}" rgba="{" ".join(f"{c:g}" for c in rgba)}" specular="{specular:g}" shininess="{shininess:g}" reflectance="{reflectance:g}"/>')
    return lines


def _load_models() -> None:
    """Every module beside this one registers the part types it models; one that fails to import
    leaves its parts with their plain shapes."""
    import importlib
    import pkgutil

    for found in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name):
        if found.name in ("mesh", "preview") or found.name.startswith("_"):
            continue
        try:
            importlib.import_module(f"robot_builder.cad.{found.name}")
        except Exception as problem:  # noqa: BLE001 - a picture must never stop a simulation
            print(f"cad: the models in {found.name}.py did not load ({type(problem).__name__}: {problem}); its parts are drawn plain")


_load_models()
