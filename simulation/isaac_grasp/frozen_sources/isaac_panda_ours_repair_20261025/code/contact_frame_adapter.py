"""Align learned candidate/query C, native Panda geometry, and physical contact C.

The raw candidate remains the query/contact centre. The old bridge consumes a
different nominal N; its inverse is applied explicitly before that bridge.
Both scoring and native veto use the same verified contact-centred mesh scope.
"""
import numpy as np
from ours_native_v2 import NativeOurs

def contact_candidate_to_physical(pose_vgn,geometry):
    from elfin_panda_frame import native_vgn_to_hand_and_contact
    contact_vgn=np.asarray(pose_vgn,dtype=float)
    nominal=contact_vgn.copy()
    delta=float(geometry.contact_tcp_in_hand_m[2]-.062)
    nominal[:3,3]-=delta*nominal[:3,2]
    hand,contact=native_vgn_to_hand_and_contact(nominal,geometry)
    if not np.allclose(contact[:3,3],contact_vgn[:3,3],atol=1e-12,rtol=0):
        raise RuntimeError('Candidate query centre and physical contact centre diverged')
    return hand,contact,nominal

class ContactAlignedOurs(NativeOurs):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.identity=dict(self.identity,variant='ours_query_contact_C_aligned_v1',
            tcp_mapping='raw VGN translation is query C; N=C-delta*approach; verified N-to-hand-to-C bridge',
            native_geometry='Panda mesh rebased to query C for full scoring and native veto')

    def _native_constants_ok(self):
        import panda_collision_check as pc
        import panda_contact as ct
        expected=float(self.geometry.contact_tcp_in_hand_m[2]-.04)
        if abs(pc.TCP_BODY_Z_M-expected)>1e-12 or abs(ct.TCP_BODY_Z_M-expected)>1e-12:
            raise RuntimeError('Contact frame planning must use contact-centred Panda geometry')

    def plan(self,request):
        from panda_contact_origin import panda_contact_origin
        with panda_contact_origin(self.geometry) as audit:
            answer=super().plan(request)
            for row in answer['native']:
                raw=np.asarray(row.pop('world_from_native_tcp'))
                hand,contact,nominal=contact_candidate_to_physical(raw,self.geometry)
                row.update(world_from_contact=contact,world_from_query_contact_vgn=raw,
                           world_from_bridge_nominal=nominal,world_from_hand=hand)
            answer['contact_origin_audit']=audit.as_dict()
            return answer
