# Capsules

Sources for the Code Ocean capsules: `anndata_ingest` (formerly `ingest`), `qc`, `process` and
`spatial_ingest`. Rules shared by every capsule (layout, conventions, environments, git, testing) are
in [CLAUDE.md](CLAUDE.md); each capsule's design and findings are in its own `spec.md`.

Every store operation in the capsules goes through [annizarr](https://github.com/A-Jolly-Holly/annizarr)
([docs](https://a-jolly-holly.github.io/annizarr/)). To run the same steps outside Code Ocean with
an AI agent, use the [`datascales-skills`](../plugins/datascales-skills/README.md) plugin. Its skills
use the same branch names as the capsules: every cell on `main`, curated cells on `qc`. Its map
(`skills/datascales-workflow/map.md`) describes each capsule in one line; update it when a capsule's
inputs or outputs change.

## Environments

Each capsule's environment is set on its Code Ocean **environment page**. These files are copies, so the
environment can be read, reused in other environments, and loaded onto a new capsule:

| File | Holds | Loaded with |
|---|---|---|
| `<capsule>/environment/requirements.txt` (`process`: `code/environment/`) | pip packages | page → pip3 gear → **Edit Bulk** |
| `<capsule>/environment/environment.yml` | conda packages (only where needed, e.g. `python-annoy`) | page → conda gear → **Edit Bulk** |
| `<capsule>/environment/pixi.toml` (`process`: `code/environment/`) | the same packages, for use outside Code Ocean (no lock is kept) | `pixi install --manifest-path <capsule>/environment/pixi.toml` |
| `<capsule>/environment/postInstall` | Claude Code only, no packages | copied into the capsule's `environment/` |

The base image and VS Code extensions are set on the page only.

### Keep the files in step with the real capsules

The page can change without these files changing. How to bring them up to date before any release:
[CLAUDE.md](CLAUDE.md) §6.1.

### process: pins that matter

`process/code/environment/requirements.txt` pins its top-level packages plus the parts of the CUDA stack that
must agree with each other (`numpy`, `numba`, `numba-cuda`, `cupy-cuda13x`, `cuda-toolkit`, `torch`,
`dask`, `distributed`, exact RAPIDS 26.10 versions). The resolver picks everything else at build time.
If a rebuild breaks, pin the offending package. To see what a change resolves to before rebuilding:

```bash
uv pip compile process/code/environment/requirements.txt --python-version 3.13 \
    --python-platform x86_64-manylinux_2_28 --no-annotate --no-header
```

On 2026-10-27 this gave 246 packages (torch 2.14.1, CUDA 13.0 wheels), including squidpy, spatialdata and omnipath
for the interactive tutorial notebooks in `process/code/notebooks/`.

### Using the environments outside Code Ocean

`pixi install --manifest-path <capsule>/environment/pixi.toml` (`process`: `code/environment/pixi.toml`) builds the capsule's environment anywhere pixi runs.
`anndata_ingest` and `qc` solve for `linux-64` and `osx-arm64`. `process` is `linux-64` only and needs a CUDA 13 driver; to
solve it on a machine without a GPU, set `CONDA_OVERRIDE_CUDA=13`. Put pixi's cache somewhere large
(`PIXI_CACHE_DIR`): the process environment is about 5 GB to download.
