"""Read-only frozen cloud equality diagnostic for the adapter's strict gate."""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
TAKEOVER = HERE.parent
sys.path.insert(0, str(TAKEOVER / "build_sources/neu/protocol"))
import open3d as o3d
from neugraspnet.src.utils.perception import CameraIntrinsic, TSDFVolume, camera_on_sphere
from neugraspnet.src.utils.transform import Rotation, Transform


def digest(a):
    a = np.asarray(a)
    return {"shape": list(a.shape), "dtype": str(a.dtype),
            "sha256": hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()}


def sorted_digest(a):
    return digest(a[np.lexsort((a[:, 2], a[:, 1], a[:, 0]))])


def main():
    bank_path = TAKEOVER / "paired_bank001/scene_bank.json"
    scene = json.loads(bank_path.read_text(encoding="utf-8"))["scenes"][0]
    depth = np.load(bank_path.parent / scene["depth_file"], allow_pickle=False)
    supplied = np.load(bank_path.parent / scene["cloud_file"], allow_pickle=False)
    K = np.asarray(scene["camera_intrinsic"])
    intrinsic = CameraIntrinsic(640, 480, K[0, 0], K[1, 1], K[0, 2], K[1, 2])
    camera_matrix = np.asarray(scene["camera_extrinsic"])
    extrinsic = Transform.from_matrix(camera_matrix)
    results = {"supplied": digest(supplied), "supplied_sorted": sorted_digest(supplied),
               "depth": digest(depth), "open3d_version": o3d.__version__,
               "camera_matrix": digest(camera_matrix),
               "roundtrip_matrix": digest(extrinsic.as_matrix()),
               "roundtrip_matrix_max_abs_diff": float(np.max(np.abs(camera_matrix - extrinsic.as_matrix())))}
    for i in range(2):
        volume = TSDFVolume(0.3, 120)
        volume.integrate(depth, intrinsic, extrinsic)
        cloud = volume.get_cloud().crop(o3d.geometry.AxisAlignedBoundingBox(
            np.array([.02, .02, .055]), np.array([.28, .28, .3])))
        value = np.asarray(cloud.points)
        results[f"reconstructed_{i}"] = digest(value)
        results[f"reconstructed_sorted_{i}"] = sorted_digest(value)
        if value.shape == supplied.shape:
            results[f"index_max_abs_diff_{i}"] = float(np.max(np.abs(value - supplied)))
            from scipy.spatial import cKDTree
            a, _ = cKDTree(supplied).query(value, k=1)
            b, _ = cKDTree(value).query(supplied, k=1)
            results[f"nn_max_diff_{i}"] = [float(np.max(a)), float(np.max(b))]
    direct = SimpleNamespace(as_matrix=lambda: camera_matrix)
    volume = TSDFVolume(0.3, 120)
    volume.integrate(depth, intrinsic, direct)
    value = np.asarray(volume.get_cloud().crop(o3d.geometry.AxisAlignedBoundingBox(
        np.array([.02, .02, .055]), np.array([.28, .28, .3]))).points)
    results["direct_matrix_cloud"] = digest(value)
    results["direct_matrix_cloud_max_abs_diff"] = float(np.max(np.abs(value - supplied)))
    original = camera_on_sphere(Transform(Rotation.identity(), np.r_[.15, .15, 0.0]),
                                .6, np.pi / 6, 0.0)
    results["original_matrix"] = digest(original.as_matrix())
    results["original_matrix_max_abs_diff"] = float(np.max(np.abs(original.as_matrix() - camera_matrix)))
    volume = TSDFVolume(0.3, 120)
    volume.integrate(depth, intrinsic, original)
    value = np.asarray(volume.get_cloud().crop(o3d.geometry.AxisAlignedBoundingBox(
        np.array([.02, .02, .055]), np.array([.28, .28, .3]))).points)
    results["original_transform_cloud"] = digest(value)
    results["original_transform_cloud_max_abs_diff"] = float(np.max(np.abs(value - supplied)))
    historical_size = 6 * 0.05
    historical_origin = Transform(Rotation.identity(), np.r_[historical_size / 2, historical_size / 2, 0.0])
    historical_extrinsic = camera_on_sphere(historical_origin, 2 * historical_size, np.pi / 6, 0.0)
    results["historical_size"] = historical_size
    results["historical_matrix"] = digest(historical_extrinsic.as_matrix())
    results["historical_matrix_max_abs_diff"] = float(np.max(np.abs(historical_extrinsic.as_matrix() - camera_matrix)))
    volume = TSDFVolume(historical_size, 120)
    volume.integrate(depth, intrinsic, historical_extrinsic)
    value = np.asarray(volume.get_cloud().crop(o3d.geometry.AxisAlignedBoundingBox(
        np.array([.02, .02, .055]), np.array([historical_size - .02, historical_size - .02, historical_size]))).points)
    results["historical_size_cloud"] = digest(value)
    results["historical_size_cloud_max_abs_diff"] = float(np.max(np.abs(value - supplied)))
    for name, camera in (("historical_size_bank_matrix", direct),
                         ("historical_size_roundtrip_matrix", extrinsic)):
        volume = TSDFVolume(historical_size, 120)
        volume.integrate(depth, intrinsic, camera)
        value = np.asarray(volume.get_cloud().crop(o3d.geometry.AxisAlignedBoundingBox(
            np.array([.02, .02, .055]), np.array([historical_size - .02, historical_size - .02, historical_size]))).points)
        results[name] = digest(value)
        results[name + "_max_abs_diff"] = float(np.max(np.abs(value - supplied)))
    print(json.dumps(results, sort_keys=True))


if __name__ == "__main__":
    main()
