# SPDX-License-Identifier: LicenseRef-Gaussian-Splatting
"""Recreate the fixed H36M compact-observation mask protocol and verify SHA256s."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from occlusion_utils import _joint_bbox, _sample_rectangle, make_rng


ROOT = Path(__file__).resolve().parent
CONDITIONS = {
    "clean": ("clean", 0., "none"),
    **{f"rectangle_0p{i}": ("rectangle", i/10, "none") for i in (2, 4, 6)},
    **{f"random_block_0p{i}": ("random_block", i/10, "none") for i in (2, 4, 6)},
    **{f"body_part_{p}": ("body_part", 0., p) for p in ("both_arms", "both_legs", "torso")},
}


def sha(a):
    return hashlib.sha256(a.tobytes(order="C")).hexdigest()


def view_sizes(rows):
    return np.array([[(1000, w) for w in ((1002,)*4 if int(r["subject"]) in (7, 10) else
                                          (1002, 1000, 1000, 1002))] for r in rows], dtype=np.int16)


def generate(rows, raw, cond, seed, aliases=None):
    kind, ratio, part = CONDITIONS[cond]
    sizes = view_sizes(rows)
    boxes = np.zeros((len(rows), 4, 4, 4), dtype=np.int16)
    for i, row in enumerate(rows):
        for v, (h, w) in enumerate(sizes[i]):
            h, w = int(h), int(w)
            if kind == "body_part":
                boxes[i, v, 0] = _joint_bbox(raw[i, v], part, w, h, 20)
            elif kind != "clean":
                n = 1 if kind == "rectangle" else 4
                scene_id = int(row["global_scene_id"])
                tag_name = aliases.get(str(scene_id), row["scene_name"]) if aliases else row["scene_name"]
                rng = make_rng(seed, scene_id, v, f"{tag_name}:{kind}:{ratio}:{part}")
                boxes[i, v, :n] = [_sample_rectangle(h, w, ratio/n, rng) for _ in range(n)]
    rounded = np.rint(raw)
    x, y = np.moveaxis(rounded, -1, 0)
    h, w = (sizes[..., axis, None] for axis in range(2))
    valid = np.isfinite(raw).all(axis=-1) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    for slot in range(boxes.shape[-2]):
        l, t, bw, bh = (boxes[..., slot, axis, None] for axis in range(4))
        valid &= ~((x >= l) & (x < l+bw) & (y >= t) & (y < t+bh))
    return dict(boxes=boxes, sizes=sizes, xy=np.where(valid[..., None], rounded, np.nan).astype(np.float32),
                confidence=valid.astype(np.float32))


def verify(rows, z, archived_observations, archived_masks):
    hashes = {}
    with np.load(archived_observations, allow_pickle=False) as f:
        assert f["scene_names"].tolist() == [r["scene_name"] for r in rows]
        for k, v in z.items():
            np.testing.assert_array_equal(f[k], v)
            actual, reference = sha(v), sha(f[k])
            assert v.dtype == f[k].dtype and actual == reference, k
            hashes[k] = actual
    mask_digests = {}
    scene_ids = {int(r["global_scene_id"]) for r in rows}
    with archived_masks.open() as f:
        for row in map(json.loads, f):
            key = (row["scene_id"], row["camera"])
            if key[0] not in scene_ids:
                continue
            assert key not in mask_digests and row["seed"] == 2026 and row["ratio"] == 0.2
            mask_digests[key] = row["mask_sha256"]
    assert len(mask_digests) == len(rows) * 4
    aggregate = hashlib.sha256()
    for i, row in enumerate(rows):
        for v, (h, w) in enumerate(z["sizes"][i]):
            mask = np.zeros((h, w), dtype=np.uint8)
            for x, y, bw, bh in z["boxes"][i, v].astype(int):
                mask[y:y+bh, x:x+bw] = 1
            h = sha(mask)
            assert h == mask_digests[int(row["global_scene_id"]), v], (i, v)
            aggregate.update(bytes.fromhex(h))
    return dict(scenes=len(rows), masks=len(mask_digests), array_sha256=hashes,
                ordered_mask_sha256=aggregate.hexdigest())


def verify_sealed(rows, observations):
    """Compare masks and visibility without needing archived private outputs."""
    expected = json.loads((ROOT / 'manifests/rectangle_0p2_seed2026_sha256.json').read_text())
    combined = hashlib.sha256()
    for view_sizes, view_boxes in zip(observations['sizes'], observations['boxes'], strict=True):
        for (h, w), boxes in zip(view_sizes, view_boxes, strict=True):
            mask = np.zeros((h, w), dtype=np.uint8)
            for x, y, bw, bh in boxes.astype(int):
                mask[y:y+bh, x:x+bw] = 1
            combined.update(bytes.fromhex(sha(mask)))
    actual = dict(scenes=len(rows), masks=len(rows)*4, ordered_mask_sha256=combined.hexdigest(),
                  visibility_sha256=sha(observations['confidence']))
    if actual != expected:
        raise ValueError(f'Sealed verification failed. Expected {expected}; got {actual}.')
    return actual


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--xy-h5", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=ROOT / "manifests/exact_2078.csv")
    p.add_argument("--condition", choices=CONDITIONS, default="rectangle_0p2")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--verify-masks", type=Path)
    p.add_argument("--verify-observations", type=Path)
    p.add_argument("--verify-sealed", action="store_true", help="Compare with the released mask/visibility digests")
    p.add_argument("--out", type=Path, help="Optional local NPZ; contains detector-derived coordinates")
    a = p.parse_args()
    with a.manifest.open(newline="") as f:
        rows = list(csv.DictReader(f))
    with h5py.File(a.xy_h5, "r") as f:
        raw = f["locations"][:].reshape(-1, 4, 17, 3)[..., :2]
        assert len(raw) == len(rows)
        assert np.array_equal(f["global_scene_id"][:], [int(r["global_scene_id"]) for r in rows])
    aliases = None
    exact_rectangle = (a.condition, a.seed) == ("rectangle_0p2", 2026) and a.manifest.resolve() == (ROOT / "manifests/exact_2078.csv").resolve()
    if a.verify_sealed and not exact_rectangle:
        p.error("--verify-sealed requires the bundled exact_2078.csv, rectangle_0p2 and seed 2026")
    if exact_rectangle:
        aliases = json.loads((ROOT / "manifests/rectangle_0p2_seed2026_rng_aliases.json").read_text())
    z = generate(rows, raw, a.condition, a.seed, aliases)
    if a.verify_sealed:
        print(json.dumps(verify_sealed(rows, z), indent=2))
    if a.verify_masks or a.verify_observations:
        assert a.verify_masks and a.verify_observations and (a.condition, a.seed) == ("rectangle_0p2", 2026)
        print(json.dumps(verify(rows, z, a.verify_observations, a.verify_masks), indent=2))
    if a.out:
        with a.out.open("xb") as f:
            np.savez_compressed(f, **z, scene_names=[r["scene_name"] for r in rows])


if __name__ == "__main__":
    main()
