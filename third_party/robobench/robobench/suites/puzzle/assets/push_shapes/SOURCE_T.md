# push_shapes T-block provenance

The T piece of `push_shapes` is the original T block of RoboDojo's `push_T` task. The X and L
pieces, three pads and recessed board were authored separately. The T block comes from the official
[`RoboDojo-Benchmark/RoboDojo`](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo)
dataset, whose dataset card declares the assets under Apache-2.0.

Task provenance: upstream
[`push_T.py`](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/2184bf8844ea9d205382c4aefa3a694311418251/task/RoboDojo/tasks/push_T.py)
and
[`push_T.yml`](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/2184bf8844ea9d205382c4aefa3a694311418251/task/RoboDojo/config/push_T.yml)
at RoboDojo revision `2184bf8844ea9d205382c4aefa3a694311418251`. The `push_shapes`
per-piece checks use 7 mm position and 7 degree orientation tolerances, with a 10 mm lift tolerance.

The upstream USDZ package has the following path and checksum.

| Local filename | Dataset path | SHA-256 |
| --- | --- | --- |
| `t.usdz` | `Assets/Object/RoboDojo/Rigid/t/00000/object.usdz` | `98bae9ae3dddf67e58004695930c09f3d36f715dfa2bf5d65d1ed2b7179fa493` |

The asset bundle's `block_t/source.usdc` comes from the package's `main.usdc` member. The
`block_t/main.usda` overlay preserves the source visual and enables its collision mesh as a
convex decomposition. Install the assets using the [asset guide](../../../../../../../README.md#assets).
