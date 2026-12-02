"""Intent tests: first contact, invalid collisions, and exact broad-phase equivalence."""

import os as _artifact_os
_ARTIFACT_ROOT = _artifact_os.path.abspath(_artifact_os.environ.get("TASKGEO_ISAAC_ARTIFACT_ROOT", "artifacts"))
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(f'{_ARTIFACT_ROOT}/isaac_panda_ours_repair_20261025')
sys.path.insert(0,str(ROOT/'v2'))
from common_v2 import install_paths
install_paths();sys.path.insert(0,str(ROOT/'code'))
import realchain_motion as m
from contact_stop_motion import plan_contact_stop,check_after_stop


class BoxHand:
    max_effective_opening_m=.08
    def pgi_grasp_to_hand_pose(self,t):return t.copy()
    def collision_meshes_at_opening(self,width):
        import itertools
        v=np.array(list(itertools.product([-.01,.01],repeat=3)))
        return {'hand':(v,None)}
    def lowest_collision_point_world(self,t,width):
        v=self.collision_meshes_at_opening(width)['hand'][0]
        return float((v@t[:3,:3].T+t[:3,3])[:,2].min())


def command():
    t=np.eye(4);t[:3,:3]=np.diag([1.,-1.,-1.]);t[:3,3]=[.4,0.,.005]
    return t


class SemanticsTests(unittest.TestCase):
    def test_runtime_neighbour_is_not_relabelled_as_target(self):
        from executor_paired import contact_stop_action,PhysicalExecutionFailure
        with self.assertRaises(PhysicalExecutionFailure) as cm:
            contact_stop_action('pre_to_contact',[dict(object='neighbour',body='left',force_world_N=[0,0,1])],.01,'target')
        self.assertEqual(cm.exception.kind,'nontarget_contact')

    def test_runtime_contact_stops_only_after_safety_checks(self):
        from executor_paired import contact_stop_action,PhysicalExecutionFailure
        contacts=[dict(object='target',body='left',force_world_N=[0,0,1])]
        self.assertEqual(contact_stop_action('pre_to_contact',contacts,.01,'target'),'stop')
        with self.assertRaises(PhysicalExecutionFailure) as cm:
            contact_stop_action('pre_to_contact',contacts,.001,'target')
        self.assertEqual(cm.exception.kind,'table_clearance')
        contacts[0]['force_world_N']=[0,0,21]
        with self.assertRaises(PhysicalExecutionFailure) as cm:
            contact_stop_action('pre_to_contact',contacts,.01,'target')
        self.assertEqual(cm.exception.kind,'force_limit')

    def test_runtime_early_contact_cannot_continue_silently(self):
        from executor_paired import contact_stop_action,PhysicalExecutionFailure
        with self.assertRaises(PhysicalExecutionFailure) as cm:
            contact_stop_action('hover_to_pre',[dict(object='target',body='left',force_world_N=[0,0,1])],.01,'target')
        self.assertEqual(cm.exception.kind,'unexpected_early_contact')

    def test_contact_before_unreachable_table_endpoint_is_eligible(self):
        t=command()
        r=plan_contact_stop(t,.04,np.array([[.4,0.,.06]]),np.array([True]),BoxHand(),0.)
        self.assertTrue(r['allowed'],r)
        self.assertGreater(r['predicted_first_contact']['pose'][2,3],t[2,3])
        np.testing.assert_array_equal(r['original_contact_tcp'],t)

    def test_table_without_prior_object_contact_is_rejected(self):
        r=plan_contact_stop(command(),.04,np.array([[.6,0.,.06]]),np.array([True]),BoxHand(),0.)
        self.assertFalse(r['allowed'])
        self.assertEqual(r['reason'],'table_clearance')

    def test_neighbour_collision_cannot_be_successful_approach_stop(self):
        points=np.array([[.4,0.,.06],[.4,0.,.075]])
        r=plan_contact_stop(command(),.04,points,np.array([True,False]),BoxHand(),0.)
        self.assertFalse(r['allowed'])
        self.assertEqual(r['reason'],'observed_cloud_penetration')

    def test_unsafe_actual_stop_is_rejected_before_closure(self):
        r=check_after_stop(command(),.04,np.array([[.4,0.,.06]]),np.array([True]),BoxHand(),0.)
        self.assertFalse(r['allowed'])

    def test_exact_acceleration_preserves_collision_counts(self):
        from ours_scorer_v2 import panda_geometry
        import gate_acceleration as a
        g=panda_geometry();rng=np.random.default_rng(17)
        points=rng.uniform([.2,-.3,-.05],[.8,.3,.3],size=(5000,3));mask=rng.random(5000)>.5
        for _ in range(15):
            t=command();t[:3,3]=rng.uniform([.35,-.1,.03],[.65,.1,.25])
            width=float(rng.uniform(.01,.075));h=a.original_hulls(g,width)
            for ignore in (False,True):
                kw=dict(phase='test',ignore_target=ignore)
                expected=a.original_check(t,points,mask,g,width,-.0155,h,**kw)
                actual=a.fast_check(t,points,mask,g,width,-.0155,h,**kw)
                self.assertEqual(actual,expected)


if __name__=='__main__':unittest.main(verbosity=2)
