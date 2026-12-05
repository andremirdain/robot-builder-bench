"""The generated labware USD files, checked with plain OpenUSD (no simulator needed)."""

from __future__ import annotations

import pytest

pytest.importorskip("pxr")

from pxr import Usd, UsdPhysics, UsdShade  # noqa: E402

from wetlab_arena.assets.generate_usd import (  # noqa: E402
    NEWTON_CONTACT_DAMPING_N_S_M,
    NEWTON_CONTACT_STIFFNESS_N_M,
    generate,
    texture_reference,
)
from wetlab_arena.spec import WetlabSpec  # noqa: E402


@pytest.fixture(scope="module")
def stages(tmp_path_factory):
    paths = generate(out_dir=tmp_path_factory.mktemp("usd"))
    return {path.stem: Usd.Stage.Open(str(path)) for path in paths}


def colliders(stage):
    return [prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.CollisionAPI)]


def test_every_asset_has_colliders(stages):
    assert {"dish_base", "dish_lid", "lab_bench", "alcohol_lamp"} <= set(stages)
    for name, stage in stages.items():
        assert colliders(stage), f"{name} has no collider"


def test_every_collider_binds_the_contact_material_itself(stages):
    """Newton ignores a physics material that is only inherited from an ancestor prim."""
    for name, stage in stages.items():
        for prim in colliders(stage):
            assert prim.HasAPI(UsdShade.MaterialBindingAPI), f"{prim.GetPath()} lacks MaterialBindingAPI"
            targets = prim.GetRelationship("material:binding:physics").GetTargets()
            assert [str(t) for t in targets] == [f"/{stage.GetDefaultPrim().GetName()}/Looks/Contact"], name


def test_contact_materials_carry_friction_and_newton_stiffness(stages):
    spec = WetlabSpec()
    expected = {"dish_base": spec.dish.friction, "dish_lid": spec.dish.friction}
    for name, stage in stages.items():
        material = stage.GetPrimAtPath(f"/{stage.GetDefaultPrim().GetName()}/Looks/Contact")
        assert material.HasAPI(UsdPhysics.MaterialAPI)
        friction = material.GetAttribute("physics:staticFriction").Get()
        assert friction == pytest.approx(material.GetAttribute("physics:dynamicFriction").Get())
        if name in expected:
            assert friction == pytest.approx(expected[name])
        assert material.GetAttribute("newton:contactStiffness").Get() == pytest.approx(NEWTON_CONTACT_STIFFNESS_N_M)
        assert material.GetAttribute("newton:contactDamping").Get() == pytest.approx(NEWTON_CONTACT_DAMPING_N_S_M)


def test_dynamic_labware_declares_mass_and_static_furniture_does_not(stages):
    for name, stage in stages.items():
        root = stage.GetDefaultPrim()
        is_static = name in ("lab_bench", "alcohol_lamp")
        assert root.HasAPI(UsdPhysics.RigidBodyAPI) != is_static, name
        if not is_static:
            assert root.GetAttribute("physics:mass").Get() > 0.0


def test_weightless_variants_only_add_gravity_compensation(tmp_path):
    normal = {path.name: path.read_text() for path in generate(out_dir=tmp_path)}
    weightless = {path.name: path.read_text() for path in generate(out_dir=tmp_path, weightless=True)}
    assert set(normal) == set(weightless) and (tmp_path / "weightless").is_dir()
    for name, text in weightless.items():
        dynamic = "physics:mass" in normal[name]
        assert ("mjc:gravcomp = 1" in text) == dynamic, name
        # The variants are written one directory down, so their texture references climb one level more.
        text = text.replace(texture_reference(tmp_path / "weightless"), texture_reference(tmp_path))
        assert text.replace("    custom float mjc:gravcomp = 1\n", "") == normal[name]
