# Verify the exact rectangle-0.2 benchmark

The reference values were established by independently regenerating rectangle 0.2, seed 2026, on the ordered 2,078 S9/S11 scenes. The original verification compared each of the 8,312 scene-view mask digests with the sealed mask manifest, and the binary visibility array with the sealed observation bundle. The public check compares the ordered aggregate of those mask digests and the visibility digest without needing either archived output.

| Array / digest | SHA256 |
| --- | --- |
| Binary visibility confidence (C-order float32 array bytes) | 2f66f728862299d532c03009e666ffaa06a77e7104aa8017319ae682bc7abd85 |
| Concatenated raster SHA256 byte strings in scene/view order | 135f8d744acc90f10d8ddf4e03bef7cf3084b93fcf9cb479479d12b7793b38d6 |

Masks were regenerated independently, not replayed from archived boxes. Canonical scene names would supply a different random seed token for 6,772 of 8,312 views. The historical alias file fixes the name-only difference; no frame, identity, or detector coordinate is substituted. Archive rows outside the exact 2,078 are excluded.

Using authorised local H36M assets, prepare an HDF5 with `locations` of shape `(2078, 4, 17, 3)` (or the same values flattened) and `global_scene_id` in precisely the order in `manifests/exact_2078.csv`. The last dimension is `(x, y, score)`; use the clean CPN detections in full-image pixel coordinates ordered by the cameras listed in the README. Keep this file outside the checkout. The mask digest does not depend on the detector; matching the visibility digest requires the same aligned CPN peaks and conventions, not just any local detections.

From the `occlusion_benchmark` directory, run:

~~~bash
python benchmark.py --xy-h5 "$LOCAL_H36M_OBSERVATIONS" \
  --condition rectangle_0p2 --seed 2026 --verify-sealed
~~~

The command fails if either digest differs. It does not write predictions or run accuracy evaluation. This verification does not extend to other conditions.
