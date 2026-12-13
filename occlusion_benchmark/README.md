# H36M shared-observation occlusion benchmark

This package provides code, mask specifications, and scene identifiers. It does not distribute Human3.6M images, videos, detector coordinates, calibration, annotations, ground truth, predictions, pose banks, or checkpoints. Obtain Human3.6M and detector assets from their authorised providers. The licences below apply only to this directory; they do not relicense the parent repository or any third-party data.

| File | Licence | Source or purpose |
| --- | --- | --- |
| `benchmark.py` | [Gaussian-Splatting License](UPSTREAM_LICENSE.md) | EMS-Splat shared compact observation preparation adapted for mask generation and verification; reuses the existing sampler. |
| `occlusion_utils.py` | [Gaussian-Splatting License](UPSTREAM_LICENSE.md) | Unmodified from `utils/occlusion_utils.py` at EMS-Splat commit `f0cba742f688deae23725860d9fa907515dc5ea2`. |
| `evaluate.py` | [MIT](LICENSE-MIT) | Standalone NumPy implementation of matched-coordinate metrics and proper Procrustes alignment, developed for the corrected EMS-Splat protocol. |
| `g3_stats.py` | [MIT](LICENSE-MIT) | Standalone paired sequence-cluster bootstrap used by the EMS-Splat evaluation. |
| `manifests_build.py` | [MIT](LICENSE-MIT) | Standalone export of scene identifiers, with input paths supplied by the caller. |
| `manifests/exact_2078.csv` | CC BY 4.0 | S9/S11 full evaluation scene selection, exact order. |
| `manifests/diagnostic_520.csv` | CC BY 4.0 | S9/S11 diagnostic subset. |
| `manifests/s8_screen_96.csv` | CC BY 4.0 | S8 screening scene selection. |
| `manifests/s8_confirmation_1026.csv` | CC BY 4.0 | S8 confirmation scene selection. |
| `manifests/s8_heldout_930.csv` | CC BY 4.0 | Confirmation scene selection excluding the screening scenes. |
| `manifests/rectangle_0p2_seed2026_rng_aliases.json` | CC BY 4.0 | Historical RNG tags assigned by EMS-Splat; identifiers only. |
| `manifests/rectangle_0p2_seed2026_sha256.json` | CC BY 4.0 | Expected mask and visibility digests, not detector outputs. |
| `README.md` | CC BY 4.0 | EMS-Splat protocol specifications and licence map. |
| `VERIFY.md` | CC BY 4.0 | EMS-Splat reproducibility instructions. |
| `LICENSE.md` | Notice | Scope and attribution of the licences above. |
| `LICENSE-MIT` | Licence text | MIT terms for the named standalone code only. |
| `UPSTREAM_LICENSE.md` | Licence text | Unmodified Gaussian-Splatting License from the parent repository. |

## Parameters

- Clean uses no box. Rectangle uses one box at area ratios 0.2/0.4/0.6. Random block uses four independently sampled boxes with one quarter of the nominal area each; overlap can reduce union area. The archived sampler uses a uniform aspect-ratio draw in [0.5, 2.0] and discrete uniform feasible top-left coordinates.
- Semantic regions are both arms, both legs, and torso. They use 20-pixel padding and the H36M 17-joint mapping in occlusion_utils.py. This branch does not consume a random seed.
- The default mask seed is 2026; the repeated synthetic conditions also use 2024 and 2025. A rounded peak inside the image and outside the boxes is visible (confidence 1); otherwise confidence is 0 and the corresponding coordinate is missing.
- Archived rectangle 0.2 / 2026 uses historical RNG scene-name tokens. In 1,693 scenes these differ from canonical labels; the bundled JSON retains the original tokens without changing frame identity. Other conditions follow the documented generator, but are not byte-level certified against their old runs here.

## Run

Use a Python environment with NumPy, h5py, PyTorch, and Pillow. Supply a locally prepared HDF5 with locations ordered (scene, view, joint, [x,y,score]) and global_scene_id matching the manifest. The score column is not used in this mask protocol. Cameras: 54138969, 55011271, 58860488, 60457274. Keep local inputs and generated detector-coordinate bundles outside any release.

~~~bash
python benchmark.py --xy-h5 "$LOCAL_H36M_OBSERVATIONS" \
  --condition rectangle_0p2 --seed 2026 --out "$LOCAL_OUTPUT_NPZ"
~~~

Use evaluate.metrics on predictions and ground truth with shape (scene, 17, 3), in millimetres, and already aligned by identity. It reports absolute and root-relative MPJPE, proper-rotation Procrustes MPJPE, and root-relative PCK@150. Use g3_stats.Bootstrap(ids).contrast(...) for paired per-scene errors. Identities are (subject, action, subaction, image_id); draws resample subject/action/subaction sequences with seed 2026 (10,000 draws), not independent frames. Do not combine incompatible protocols or duplicate masks in a contrast.
