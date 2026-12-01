# Map of DataScales

What exists, one line each, with where to read more. Read the linked README before giving
details: the projects and capsules are still changing. Checked against `main` on 2026-12-01.

## Repositories

| Repository | Holds |
|---|---|
| DataScales (`github.com/aifimmunology/DataScales`, branch `main`) | The projects, benchmark tools and findings, the Code Ocean capsules and this plugin, all listed below. The repository is also a Claude Code plugin marketplace |
| annizarr (`github.com/A-Jolly-Holly/annizarr`, docs `a-jolly-holly.github.io/annizarr`) | The store builder and editor, `pip install annizarr`. Version 0.2.4 |

## Projects in the DataScales repository

The README says `tools/`; the folder is `dev_tools/`.

| Path | What it is | Read |
|---|---|---|
| `benchmarking_results/zarr_layouts/` | Read times for CSR, CSC and dense layouts, sorted against unsorted, read threading. Synthetic 2M × 34k cells on GCS | its `README.md` |
| `benchmarking_results/rapids_vs_scanpy/` | Per-step pipeline times, scanpy against rapids, 2M to about 30M cells, 1 and 4 GPUs, Dask block size | its `README.md` |
| `benchmarking_results/autoshard/`, `writer_engine/` | annizarr auto-shard and writer measurements, laptop scale | their `README.md` |
| `dev_tools/rapids-benchmark/` | Times each step of the GPU pipeline on a store: wall, host memory, GPU memory. Use it to time a run instead of writing a new timer | its `README.md`, `--help` |
| `dev_tools/zarr-query-bench/` | Times row and column reads of a store's `X` | its `README.md` |
| `rapids_user_notebook/` | The standard GPU scRNA notebook and its pixi environment (4 GPUs) | the notebook |
| `Icechunk_multiuser_workflow/` | Demo script: two users, one after the other, on branches of a 13.8M-cell repository | its `README.md` |
| `build_megazarr/` | Recipe for one sorted store of about 30M PBMC cells from five cohorts. The merge script is not in the repository | its `README.md` |
| `datavis_realtime_analysis/` | Browser app: lasso cells on a UMAP, label them, re-cluster the selection on a GPU. Runs on a GCP GPU machine | its `README.md` |
| `atac_rna_scvi_benchmarking/` | Findings: re-embedding from a stored scVI or PeakVI latent against PCA + Harmony | its `README.md` |
| `dev_tools/convert-to-zarr`, `zarrsmith`, `scizarr_IC` | Frozen predecessors of annizarr. Do not use for new work | — |

## Code Ocean capsules

Sources are in `capsules/` on `main`. Name one only when the task matches it closely, and
send the person to the capsule's `code/README.md` for the current fields and defaults.
`capsules/README.md` covers the environments; each capsule's design is in its `spec.md`.

| Capsule | Does | Writes |
|---|---|---|
| `anndata_ingest` | Grows one AnnData store run by run with annizarr. Raw samples (10x or HISE `.h5`, raw-count `.h5ad`, a SpatialData table) get QC metrics, CellTypist labels and Scrublet scores per sample; existing AnnData or SpatialData tables are added as they are. CellTypist models come from an attached data asset; the default is the AIFI PBMC L1 to L3 models | An Icechunk repository, one commit per run, or a plain Zarr |
| `spatial_ingest` | Adds Xenium bundles, Atera bundles and SpatialData objects to one SpatialData Zarr with a joint cell table. CellTypist labels only with a custom model for the panel | A plain SpatialData Zarr, local or on S3, never Icechunk |
| `qc` | Reports cell quality by sample for an Icechunk repository (read at `main`), an AnnData Zarr or a SpatialData Zarr; after a person reviews `qc_decisions.json`, an apply run writes the passing cells | Branch `qc` of the repository, or a new Zarr |
| `process` | A pinned RAPIDS environment (CUDA 13) with an out-of-core scRNA notebook and an Atera spatial notebook; optional pipeline from the App Panel, with PCA or a newly trained scVI model | A full copy with the results in `/results`, or one commit on the branch read |

Order: `anndata_ingest` → `qc` report → person reviews → `qc` apply → `process`. `process`
reads `main` unless its branch is set to `qc`. The skills use the same branch names: every cell on
`main`, curated cells on `qc`.

On Code Ocean: `/data` is read-only, `/results` is saved per run, `/scratch` is cleared after
a run. A store that keeps growing belongs on S3, and S3 writes need an AWS secret attached to
the capsule.

## This plugin

| Path | What it is | Read |
|---|---|---|
| `plugins/datascales-skills/` | The five skills in this plugin and this map | its `README.md` |
| `.claude-plugin/marketplace.json` | Makes the repository a plugin marketplace named `datascales` | — |

Install or update from the repository:

```
/plugin marketplace add aifimmunology/DataScales
/plugin install datascales-skills@datascales
```
