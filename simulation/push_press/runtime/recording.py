"""Optional raw native RGB frames. Public effect runs record no movie by default."""
import hashlib
from pathlib import Path
import numpy as np
from .authorization import sha,write_new,read


class ExecutionFrames:
    def __init__(self,args,job,context):
        self.args,self.job,self.context=args,job,context
        self.enabled=bool(job.get("record_rgb",False));self.frames=[]
        if self.enabled:
            approval=read(job["paradigm_authorization_json"])
            if approval["status"]!="ROOT_FROZEN_DELIVERY_S8":
                raise RuntimeError("real RGB execution export is enabled only for delivery S8")
            (args.out/"frames").mkdir(exist_ok=False)

    def append_data(self,rgb):
        if not self.enabled:return
        import imageio.v2 as imageio
        rgb=np.asarray(rgb,np.uint8)
        if rgb.ndim!=3 or rgb.shape[2]!=3:raise ValueError("actual native RGB shape required")
        index=len(self.frames);path=self.args.out/"frames"/f"frame_{index:06d}.png"
        imageio.imwrite(path,rgb)
        renders=self.context["clock"].renders
        if not renders or renders[-1]["after_clock_tick_index"]!=self.context["clock"].count-1:
            raise RuntimeError("RGB frame does not have the current native render receipt")
        self.frames.append(dict(index=index,path=str(path),sha256=sha(path),
            sim_s=float(self.context["world"].current_time),clock_tick_index=self.context["clock"].count-1,
            phase=renders[-1]["phase"],
            pixels="raw_native_rgb_no_overlay",width=int(rgb.shape[1]),height=int(rgb.shape[0])))

    def close(self):
        if not self.enabled:return
        write_new(self.args.out/"FRAME_CAPTURE.json",dict(schema="paradigm_native_rgb_capture_v1",frames=self.frames,
            input_job_sha256=sha(self.args.job),native_terminal_binding="pending_worker_result_and_clock_close",
            frame_source="actual camera after clock-verified zero-step native render",movie_created=False))


def finalize_frames(out,job_path):
    out=Path(out)
    if not (out/"FRAME_CAPTURE.json").exists():return
    capture=read(out/"FRAME_CAPTURE.json")
    if capture["input_job_sha256"]!=sha(job_path):raise RuntimeError("RGB capture job drift")
    for frame in capture["frames"]:
        if sha(frame["path"])!=frame["sha256"]:raise RuntimeError("native RGB frame drift")
    episode=dict(input_job_sha256=sha(job_path),physical_trace_sha256=sha(out/"physical_trace.jsonl"),
                 result_sha256=sha(out/"result.json"),clock_receipt_sha256=sha(out/"clock_receipt.json"),
                 frame_count=len(capture["frames"]))
    payload=__import__("json").dumps(episode,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    write_new(out/"FRAME_MANIFEST.json",dict(schema="paradigm_native_execution_frames_v1",
        episode_sha256=hashlib.sha256(payload).hexdigest(),episode=episode,frames=capture["frames"],
        frame_source=capture["frame_source"],movie_created=False,physical_success_claim=False))
