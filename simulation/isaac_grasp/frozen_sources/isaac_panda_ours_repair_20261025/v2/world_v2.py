"""FreeHandWorld with the v2 environment changes E3 (grip force) and E4 (observation colour).

Import after AppLauncher.  v1 free_hand_world.py is subclassed, never edited.
"""
from __future__ import annotations

import numpy as np

from common_v2 import FINGER_MAX_FORCE_N, OBJECT_NEUTRAL_RGB
from free_hand_world import FreeHandWorld

# OmniPBR.mdl default diffuse_color_constant, used only if the table material cannot be read.
OMNIPBR_DEFAULT_DIFFUSE = (0.2, 0.2, 0.2)


def table_visual_colour(stage, root="/World/envs/env_0/Table"):
    """Mean authored diffuse colour of the table asset's bound materials (E4).

    Reads OmniPBR ``diffuse_color_constant`` / UsdPreviewSurface ``diffuseColor`` /
    ``primvars:displayColor``.  Returns (rgb, receipt).
    """
    from pxr import Usd, UsdGeom, UsdShade
    found, seen = [], []
    prim0 = stage.GetPrimAtPath(root)
    if not prim0.IsValid():
        return OMNIPBR_DEFAULT_DIFFUSE, dict(source="fallback_no_table_prim")
    for prim in Usd.PrimRange(prim0, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Gprim):
            continue
        dc = UsdGeom.Gprim(prim).GetDisplayColorAttr().Get()
        material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        entry = dict(prim=str(prim.GetPath()), display_color=None if dc is None else [list(map(float, c)) for c in dc][:1],
                     material=str(material.GetPath()) if material else None)
        colour = None
        if material:
            for sp in Usd.PrimRange(material.GetPrim()):
                if not sp.IsA(UsdShade.Shader):
                    continue
                shader = UsdShade.Shader(sp)
                for name in ("diffuse_color_constant", "diffuseColor", "diffuse_tint"):
                    inp = shader.GetInput(name)
                    if inp and inp.Get() is not None:
                        colour = [float(x) for x in inp.Get()]
                        entry["shader_input"] = name
                        break
                tex = shader.GetInput("diffuse_texture")
                if tex and tex.Get() is not None:
                    entry["diffuse_texture"] = str(tex.Get())
                if colour is not None:
                    break
        if colour is None and dc is not None and len(dc):
            colour = [float(x) for x in dc[0]]
            entry["shader_input"] = "displayColor"
        entry["colour"] = colour
        seen.append(entry)
        if colour is not None:
            found.append(colour)
    if not found:
        return OMNIPBR_DEFAULT_DIFFUSE, dict(source="fallback_omnipbr_default", prims=seen[:20])
    rgb = tuple(float(x) for x in np.mean(np.asarray(found), axis=0))
    return rgb, dict(source="authored_material", n_gprims=len(seen), n_coloured=len(found), prims=seen[:20])


class FreeHandWorldV2(FreeHandWorld):
    """E3: finger drives limited to 35 N each.  E4: neutral object colour, table asset colour."""

    def _build_hand(self):
        super()._build_hand()
        self.finger_force_receipt = {}
        for drive in self.drive_attrs:
            joint = drive.GetPrim()
            attr = joint.GetAttribute("drive:linear:physics:maxForce")
            old = attr.Get()
            attr.Set(float(FINGER_MAX_FORCE_N))
            if not np.isclose(float(attr.Get()), FINGER_MAX_FORCE_N, atol=1e-9):
                raise RuntimeError("finger maxForce authoring failed")
            self.finger_force_receipt[str(joint.GetPath())] = dict(
                urdf_max_force_n=None if old is None else float(old), v2_max_force_n=float(attr.Get()),
                stiffness=float(joint.GetAttribute("drive:linear:physics:stiffness").Get()),
                damping=float(joint.GetAttribute("drive:linear:physics:damping").Get()))

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        import software_camera_panda as cam
        if getattr(self.camera, "_geometry", None) is not None:
            raise RuntimeError("depth camera geometry built before v2 colours were bound")
        stage = __import__("omni.usd", fromlist=["get_context"]).get_context().get_stage()
        table_rgb, receipt = table_visual_colour(stage)
        colours = {"o_" + name: tuple(OBJECT_NEUTRAL_RGB) for name in self.names}
        colours["Table"] = tuple(table_rgb)
        cam.bind_scene(self.scene, colours)
        self.colour_receipt = dict(object_rgb=list(OBJECT_NEUTRAL_RGB), table_rgb=list(table_rgb),
                                   table_source=receipt,
                                   rule="E4: no object asset has an object-specific colour; all objects one neutral colour")
