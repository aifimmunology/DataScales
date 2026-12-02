# RAPIDS User Notebook

Standard-usage notebook(s) for GPU single-cell analysis with `rapids-singlecell` — the
reference path for moving AnnData to device, running the pipeline, and accounting for
host↔device transfer. GPU/CUDA-only (runs on an HPC node, not the local CPU env).

Notebooks and supporting scripts live here.

## Related

- The [`rapids-out-of-core`](../plugins/datascales-skills/skills/rapids-out-of-core/SKILL.md) skill of
  the `datascales-skills` plugin teaches an AI agent this pipeline: the cluster set-up, loading in
  blocks, the calls, sizing and what to check when a run is slow.
- The [`process`](../capsules/process/code/README.md) capsule holds a pinned environment and an
  out-of-core version of this notebook.
- Build the input store with [annizarr](https://github.com/A-Jolly-Holly/annizarr).
