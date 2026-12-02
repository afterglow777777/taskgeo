"""Compare ported preprocessing with the actual frozen SI function, not a duplicate oracle."""

import os as _artifact_os
_ARTIFACT_ROOT = _artifact_os.path.abspath(_artifact_os.environ.get("TASKGEO_ISAAC_ARTIFACT_ROOT", "artifacts"))
from pathlib import Path
from types import SimpleNamespace
import ast
import json
import unittest
import numpy as np
from plane_input import remove_table_plane,PARAMS

ROOT=Path(f'{_ARTIFACT_ROOT}/isaac_panda_ours_repair_20261025')
tree=ast.parse((ROOT/'source_audit/siwrap_reference.py').read_text())
fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='remove_table_plane')
module=ast.Module(body=[fn],type_ignores=[]);ast.fix_missing_locations(module)
ns=dict(np=np,C=SimpleNamespace(OURS_TABLE_PLANE=PARAMS))
exec(compile(module,'frozen_siwrap_remove_table_plane','exec'),ns)
reference=ns['remove_table_plane']
sim=SimpleNamespace(lower=np.array([.02,.02,.055]))

class PlaneTests(unittest.TestCase):
    def same(self,points):
        a,meta=remove_table_plane(points)
        b,old=reference(sim,points)
        self.assertTrue(np.array_equal(a,b))
        self.assertEqual(meta['fit'],old['fit'])
        np.testing.assert_allclose(meta['plane'],old['plane'],atol=1e-12)
        return a,meta
    def test_recorded_scene_matches_frozen_pybullet_function(self):
        with np.load(ROOT/'shared/egad/packed/000/observation.npz') as z:p=z['points_world_m']-[.36,-.15,-.0655]
        p=p[(p[:,0]>=0)&(p[:,0]<=.3)&(p[:,1]>=0)&(p[:,1]<=.3)&(p[:,2]>=.04)&(p[:,2]<=.3)]
        a,m=self.same(p)
        self.assertGreater(len(a),0);self.assertLess(len(a),len(p))
    def test_table_is_removed_but_above_table_object_remains(self):
        x,y=np.meshgrid(np.linspace(0,.3,31),np.linspace(0,.3,31))
        table=np.column_stack([x.ravel(),y.ravel(),np.full(x.size,.0528)])
        obj=np.array([[.15,.15,.08],[.16,.15,.09],[.14,.15,.07]])
        a,_=self.same(np.concatenate([table,obj]))
        np.testing.assert_equal(a,obj)
    def test_nonhorizontal_fit_uses_original_fixed_z_fallback(self):
        y,z=np.meshgrid(np.linspace(0,.3,31),np.linspace(.04,.3,31))
        wall=np.column_stack([np.full(y.size,.15),y.ravel(),z.ravel()])
        a,m=self.same(wall)
        self.assertEqual(m['fit'],'fallback_fixed_z')
        self.assertTrue(np.all(a[:,2]>=.055))
    def test_invalid_points_fail_loudly(self):
        with self.assertRaises(ValueError):remove_table_plane(np.zeros((2,3)))
        with self.assertRaises(ValueError):remove_table_plane(np.full((3,3),np.nan))

if __name__=='__main__':unittest.main(verbosity=2)
