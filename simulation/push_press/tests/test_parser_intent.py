"""S5 pure-CPU intent tests; fixtures are not model/native effect evidence."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from parsers.ranking import decision,learned_factor
from parsers.contact_patch import contact_patch
from parsers.global_geometry import observation_global,validate_observation,global_push,global_press
from parsers.planner import plan_both,_query_pool,global_coverage_diagnostics
from generation.geometry import TipGeometry


class TestFront:
    """Two planar 4x4-mm faces with a true 2-mm gap, via production geometry API."""
    def __init__(self):
        triangles=[];meshes={}
        for name,left in (("left_finger",-.006),("right_finger",.002)):
            v=np.array([[left,-.002,0],[left+.004,-.002,0],[left+.004,.002,0],[left,.002,0.]])
            f=np.array([[0,1,2],[0,2,3]])
            meshes[name]=(v,f);triangles.append(v[f])
        self.meshes=meshes
        self.tool_mask={k:np.array([True,True]) for k in meshes}
        self.face=SimpleNamespace(triangles=np.concatenate(triangles))


class AnalyticCollision:
    def surface_distance(self,points,vertices,faces):
        # For the test's axis-aligned rectangles only; production uses exact mesh.
        lo=np.asarray(vertices).min(0);hi=np.asarray(vertices).max(0)
        return np.linalg.norm(np.maximum(lo-points,np.maximum(points-hi,0)),axis=1)


def fixture():
    geometry=TipGeometry(TestFront(),AnalyticCollision())
    grid=geometry.front_grid();left=grid["components"][:,0]
    P=np.column_stack((grid["xy"][left],grid["front_z"][left]))
    N=np.tile([0.,0.,-1.],(len(P),1))
    prediction=dict(observed_points=P.copy(),keep_prob=np.ones(len(P)),normal=N,
        contact_weight=np.ones((len(P),2)),candidate_margin=np.array([.4,1.,.002,0.,0.]),
        margin_known=np.array([True,True,True,False,False]),
        points=P.copy(),source=np.zeros(len(P)),conf=np.ones(len(P)))
    return geometry,P,N,prediction


class ParserIntent(unittest.TestCase):
    def test_small_window_missing_margins_stay_unknown_not_veto(self):
        local=dict(margins=dict(mu=.2,support=1.),geometric_quality=.4)
        glob=dict(margins=dict(tip=.002),known=True,note=None)
        stop=dict(status="tool_first",s_tool=.05,m_access=.002,other="palm")
        pred=dict(candidate_margin=None,margin_known=np.zeros(5,bool))
        result=decision(local,glob,stop,pred)
        self.assertTrue(result["rankable"]);self.assertFalse(result["rejected"])
        self.assertEqual(result["score"],decision(local,glob,stop,None)["score"])
        self.assertEqual(result["learned_factor"],.5)
        with self.assertRaises(ValueError):
            decision(local,glob,stop,dict(candidate_margin=None,margin_known=np.array([1,0,0,0,0],bool)))

    def test_negative_learning_is_ranking_only(self):
        local=dict(margins=dict(mu=.2,support=1.),geometric_quality=.4)
        global_result=dict(margins=dict(tip=.002),known=True,note=None)
        stop=dict(status="tool_first",s_tool=.05,m_access=.002,other="palm")
        pred=dict(candidate_margin=np.array([-100.,-100.,-100.,np.nan,np.nan]),margin_known=np.array([1,1,1,0,0],bool))
        result=decision(local,global_result,stop,pred)
        self.assertTrue(result["rankable"]);self.assertFalse(result["rejected"])
        self.assertGreater(result["score"],3.);self.assertLess(result["learned_factor"],.01)

    def test_unknown_global_symmetric_and_not_veto(self):
        local=dict(margins=dict(mu=.2,support=1.),geometric_quality=.4)
        stop=dict(status="tool_first",s_tool=.05,m_access=.002,other="palm")
        glob=dict(margins=dict(tip=None),known=False,note="unseen_support")
        pred=dict(candidate_margin=np.zeros(5),margin_known=np.array([1,1,1,0,0],bool))
        both=[decision(local,glob,stop,p) for p in (None,pred)]
        self.assertTrue(all(r["rankable"] for r in both))
        self.assertEqual([r["global_factor"] for r in both],[.5,.5])

    def test_frozen_single_sigmoid_bottleneck_structure(self):
        local=dict(margins=dict(mu=.2,support=1.),geometric_quality=.4)
        stop=dict(status="tool_first",s_tool=.05,m_access=.002,other="palm")
        glob=dict(margins=dict(tip=.002),known=True,note=None)
        pred=dict(candidate_margin=np.array([-.1,-.25,.002,0.,0.]),margin_known=np.array([1,1,1,0,0],bool))
        result=decision(local,glob,stop,pred)
        expected=.4/(1.+np.exp(-np.arcsinh(-.25)))
        self.assertAlmostEqual(result["score"],3.+expected)
        self.assertTrue(result["rankable"])

    def test_known_computed_violation_stays_hard(self):
        result=decision(dict(margins=dict(mu=.2,support=1.),geometric_quality=.4),
            dict(margins=dict(tip=-.0001),known=True,note=None,hard_margin_names=["tip"],is_estimate=False),
            dict(status="tool_first",s_tool=.05,m_access=.002))
        self.assertTrue(result["rejected"]);self.assertIn("tip",result["negative_computed"])

    def test_observed_PCA_nomination_error_band_does_not_change_true_or_local_cone(self):
        angle=np.deg2rad(30.)
        config=dict(normal_error_deg=10.,max_candidates_per_task=64,coverage_pose_weight_m=.003)
        def make_query(name,point,variant,table_z,push_direction=None):
            return SimpleNamespace(tcp=np.asarray(point),variant=variant,rotation=np.eye(3))
        source=SimpleNamespace(CONFIG=config)
        tools=SimpleNamespace(make_query=make_query)
        for task,d,n in (("push",[1.,0.,0.],[-np.cos(angle),-np.sin(angle),0.]),
                         ("press",[0.,0.,-1.],[np.sin(angle),0.,np.cos(angle)])):
            sites=np.array([[0.,0.,.02]]);normals=np.array([n])
            extra=dict(nominal_site_world=[0.,0.,.02],window_bounds=[[-.02]*3,[.02]*3]) if task=="press" else {}
            with patch("parsers.planner.nomination",return_value=source),patch("parsers.planner.contract",return_value=tools):
                observed=_query_pool(sites,normals,0.,task,d,sites,prequalify=False,normal_estimate=True,**extra)
                truth=_query_pool(sites,normals,0.,task,d,sites,prequalify=False,normal_estimate=False,**extra)
            self.assertGreater(len(observed),0);self.assertEqual(len(truth),0)
        # Admission in the PCA uncertainty band is not a relaxed physical cone.
        geometry,P,N,pred=fixture()
        tilted=np.tile([np.sin(angle),0.,-np.cos(angle)],(len(P),1))
        local=contact_patch(P,geometry,dict(pred,normal=tilted),N)
        self.assertLess(local["margins"]["mu"],0.)

    def test_observed_tip_cop_negative_are_shared_ranking_only_true_rules_stay_hard(self):
        from scipy.spatial import ConvexHull
        hull=ConvexHull(np.array([[-.01,-.01],[.01,-.01],[.01,.01],[-.01,.01]]))
        observed=dict(com=np.array([.02,0.,.01]),support_hull=hull,note=None,
                      source="shared_raw_cluster_and_near_table_association")
        truth=dict(observed,source="upperbound_only_complete_geometry")
        query=SimpleNamespace(direction=np.array([1.,0.,0.]),table_z=0.)
        local=dict(margins=dict(mu=.2,support=1.),geometric_quality=.4)
        stop=dict(status="tool_first",s_tool=.05,m_access=.002,other="palm")
        pred=dict(candidate_margin=None,margin_known=np.zeros(5,bool))
        for function,args in ((global_push,(np.array([0.,0.,.01]),)),
                              (global_press,(np.array([[0.,0.,.01]]),np.array([[0.,0.,1.]])))):
            with patch("parsers.global_geometry.pressure_lp",return_value=SimpleNamespace()):
                estimate=function(query,*args,observed)
                full=function(query,*args,truth)
            results=[decision(local,estimate,stop,p) for p in (None,pred)]
            self.assertTrue(all(r["rankable"] and not r["rejected"] for r in results))
            self.assertTrue(all(r["global_soft_negative"] and r["score"]<r["score_before_global"] for r in results))
            self.assertTrue(estimate["is_estimate"])
            self.assertFalse(estimate["positive_estimate_is_stability_proof"])
            self.assertTrue(decision(local,full,stop)["rejected"])

    def test_local_force_cone_remains_hard_with_observed_global_estimates(self):
        from scipy.spatial import ConvexHull
        hull=ConvexHull(np.array([[-.01,-.01],[.01,-.01],[.01,.01],[-.01,.01]]))
        context=dict(com=np.array([0.,0.,.01]),support_hull=hull,note=None,
                     source="shared_raw_cluster_and_near_table_association")
        source=SimpleNamespace(PARAMS_V22=dict(max_load_points=1),
            farthest_contact_indices=lambda p,n,count:np.array([0]),
            press_equilibrium_multi=lambda *args:(-.05,None,None))
        with patch("parsers.global_geometry.pressure_lp",return_value=source):
            glob=global_press(SimpleNamespace(table_z=0.),np.array([[0.,0.,.01]]),np.array([[0.,0.,1.]]),context)
        result=decision(dict(margins=dict(mu=.2,support=1.),geometric_quality=.4),glob,
                        dict(status="tool_first",s_tool=.05,m_access=.002,other="palm"))
        self.assertTrue(result["rejected"]);self.assertIn("equilibrium_friction",result["negative_computed"])
        self.assertTrue(result["rankable_before_global"])

    def test_global_coverage_diagnostics_preserve_unknown_and_counterfactual_only(self):
        local=dict(margins=dict(mu=.2,support=1.),geometric_quality=.4)
        stop=dict(status="tool_first",s_tool=.05,m_access=.002,other="palm")
        worlds=[dict(margins=dict(tip=None),known=False,hard_margin_names=[],is_estimate=True),
                dict(margins=dict(tip=-.001),known=True,hard_margin_names=[],is_estimate=True),
                dict(margins=dict(equilibrium_friction=-.05,cop=None),known=False,
                     hard_margin_names=["equilibrium_friction"],is_estimate=True)]
        rows=[dict(decision=decision(local,g,stop)) for g in worlds]
        summary=global_coverage_diagnostics(rows)
        self.assertEqual(summary["declared_candidate_rows"],3)
        self.assertEqual(summary["rankable_before_global"],3)
        self.assertEqual(summary["rankable_after_global"],2)
        self.assertEqual(summary["global_hard_veto_count"],1)
        self.assertEqual(summary["global_unknown_count"],2)
        self.assertEqual(summary["score_lowered_by_global"],2)
        self.assertEqual(summary["counterfactual_legacy_tip_cop_extra_veto_count"],1)
        self.assertEqual(summary["counterfactual_legacy_tip_cop_hard_rankable"],1)

    def test_load_width_unknown_not_zero_negative_targets(self):
        factor,_=learned_factor(dict(candidate_margin=np.array([.4,1.,.002,-999.,-999.]),
                         margin_known=np.array([1,1,1,0,0],bool)))
        self.assertGreater(factor,.5)
        with self.assertRaises(ValueError):learned_factor(dict(candidate_margin=np.zeros(5),margin_known=np.ones(5,bool)))

    def test_one_front_total_support_is_valid(self):
        geometry,P,N,pred=fixture();result=contact_patch(P,geometry,pred,N)
        self.assertGreaterEqual(result["area_m2"],4e-6)
        self.assertGreaterEqual(result["margins"]["support"],0.)
        self.assertEqual(result["front_counts"][1],0)

    def test_weight_changes_actual_patch_quality(self):
        geometry,P,N,pred=fixture();full=contact_patch(P,geometry,pred,N)
        weaker=dict(pred,contact_weight=pred["contact_weight"]*.25)
        reduced=contact_patch(P,geometry,weaker,N)
        self.assertLess(reduced["weighted_support"],full["weighted_support"])
        self.assertLess(reduced["geometric_quality"],full["geometric_quality"])

    def test_predicted_normals_actually_change_friction(self):
        geometry,P,N,pred=fixture();flat=contact_patch(P,geometry,pred,N)
        tilted=np.tile([.8,0.,-.6],(len(P),1))
        altered=contact_patch(P,geometry,dict(pred,normal=tilted),N)
        self.assertLess(altered["margins"]["mu"],0.)
        self.assertGreater(flat["margins"]["mu"],0.)
        self.assertGreater(altered["predicted_normals_used"],0)

    def test_completion_changes_union_but_far_virtual_rejected(self):
        geometry,P,N,pred=fixture();baseline=contact_patch(P,geometry,pred,N)
        grid=geometry.front_grid();right=grid["components"][:,1]
        V=np.column_stack((grid["xy"][right],grid["front_z"][right]))
        complete=dict(pred,points=np.vstack((P,V)),source=np.r_[np.zeros(len(P)),np.ones(len(V))],conf=np.ones(len(P)+len(V)))
        joined=contact_patch(P,geometry,complete,N)
        self.assertGreater(joined["area_m2"],baseline["area_m2"])
        self.assertGreater(joined["front_counts"][1],0)
        far=dict(complete,points=np.vstack((P,V+[0.,0.,1.])))
        excluded=contact_patch(P,geometry,far,N)
        self.assertEqual(excluded["virtual_used"],0)
        self.assertEqual(excluded["area_m2"],baseline["area_m2"])

    def test_real_front_gap_not_convex_hull_fill(self):
        geometry,P,N,pred=fixture()
        self.assertFalse(geometry.front_grid()["components"].all(1).any())
        self.assertFalse(geometry.front_projection(np.array([[0.,0.]]))[1].any())

    def test_global_observation_rejects_hidden_fields(self):
        observation=dict(points_world=np.array([[0.,0.,.12]]),view_dir_world=np.array([0.,0.,1.]))
        for key in ("com","support_mask","clean_points","instance_segmentation","certificate_state"):
            with self.assertRaises(ValueError):validate_observation(dict(observation,**{key:0}))

    def test_push_does_not_check_COM_line(self):
        import ast
        from parsers.frozen import CONTRACT
        from scipy.spatial import ConvexHull
        hull=ConvexHull(np.array([[-.03,-.03],[.03,-.03],[.03,.03],[-.03,.03]]))
        query=SimpleNamespace(direction=np.array([1.,0.,0.]),table_z=0.)
        # Far lateral contact is deliberately off COM line; only tipping matters.
        # Execute the literal pure frozen helper without importing unrelated
        # trimesh/Embree/native dependencies, absent from this CPU environment.
        source=CONTRACT/"contract_v2/certify.py"
        node=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=="ray_to_hull")
        namespace={"np":np};exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),"exec"),namespace)
        helper=SimpleNamespace(ray_to_hull=namespace["ray_to_hull"])
        with patch("parsers.global_geometry.contract",return_value=helper),patch("parsers.global_geometry.pressure_lp",return_value=SimpleNamespace(PARAMS_V22=dict(mu_support=.4,sigma_pose=.001))):
            result=global_push(query,np.array([0.,.1,.01]),dict(com=np.array([0.,0.,.01]),support_hull=hull,note=None))
        self.assertEqual(set(result["margins"]),{"tip"});self.assertGreater(result["margins"]["tip"],0.)
        self.assertAlmostEqual(result["margins"]["tip"],.025)

    def test_raw_sweep_full_cloud_and_single_GPU_batch(self):
        from dataclasses import dataclass
        @dataclass
        class Q:
            task:str="push";variant:float=0.;tcp:object=None;rotation:object=None;direction:object=None;approach_m:float=.05
            def as_dict(self):return dict(tcp=self.tcp.tolist())
        q=Q(tcp=np.zeros(3),rotation=np.eye(3),direction=np.array([0.,0.,1.]))
        raw=np.array([[0.,0.,0.],[0.,.001,0.],[0.,-.001,0.],[0.,0.,.001],[9.,9.,9.]])
        observation=dict(points_world=raw,view_dir_world=np.array([0.,0.,1.]))
        seen=[]
        def stopped(query,P):seen.append(P.copy());return dict(status="tool_first",s_tool=.05,m_access=.002,other="palm")
        class GPU:
            device="cuda"
            def __init__(self):self.calls=[]
            def predict_batch(self,items):self.calls.append(items);return [{} for _ in items]
        predictor=GPU()
        fake=SimpleNamespace(observed_stop=stopped,CONFIG=dict(minimum_normal_neighbors=8,normal_neighbors=24))
        parsed=dict(rankable=True,rejected=False,score=3.1)
        with patch("parsers.planner.nomination",return_value=fake),patch("parsers.planner.nominate_observed",return_value=[q,q]),patch("parsers.planner.observation_global",return_value={}),patch("parsers.planner.push.parse",return_value=parsed):
            result=plan_both(observation,"push",[1.,0.,0.],0.,None,predictor,np.r_[np.zeros(11),2.],np.array([[-.01]*3,[.01]*3]))
        self.assertEqual(len(predictor.calls),1);self.assertEqual(len(predictor.calls[0]),2)
        self.assertTrue(all(np.array_equal(P,raw) for P in seen))
        self.assertEqual(predictor.calls[0][0]["points_grasp"].shape,(4,3))
        self.assertEqual(set(predictor.calls[0][0]),{"points_grasp","query12","view_dir_grasp"})
        self.assertEqual(result["taskgeo"]["attempt_budget"],3)


if __name__=="__main__":unittest.main(verbosity=2)
