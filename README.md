# DataScales

Tools, capsules and findings for fast, memory-bounded storage and analysis of large
single-cell and spatial data: one AnnData store on Zarr v3, versioned with Icechunk, read in
blocks with Dask, analysed with RAPIDS on a GPU.

## Allen Institue Internal Doc Guide
Please see [this](https://docs.google.com/document/d/11JMgXjHHFAKixMpC5xz3l481DFO3h6q4qu3ga0rwzLI/edit?usp=sharing) doc for information on if it makes sense to use
these tools in your workflow, and how to use them. AIFI internal guide

<br>
## overview
| You want to | Go to |
|---|---|
| Build, edit or version a store | [annizarr](https://github.com/A-Jolly-Holly/annizarr) (`pip install annizarr`) |
| Have an AI agent plan and run the workflow | [The Claude Code plugin](#claude-code-plugin) |
| Run it on Code Ocean without writing code | [`capsules/`](capsules/) |
| See what was measured | [`benchmarking_results/`](benchmarking_results/) |

## annizarr

[annizarr](https://github.com/A-Jolly-Holly/annizarr) is the store builder and editor. It has
its own repository, is on [PyPI](https://pypi.org/project/annizarr/) and has
[documentation](https://a-jolly-holly.github.io/annizarr/).

- **Convert:** `.h5ad` and 10x files to one Zarr v3 store, streamed, dense or sparse.
- **Edit in place:** `append`, `sort`, `rechunk`, `add-layer`.
- **Version:** every command can write to an Icechunk repository as one commit.
- One command line (`annizarr` or `anz`) and a Python API (`import annizarr as az`).

It grew out of `convert-to-zarr`, `zarrsmith` and `scizarr_IC`, which are kept frozen under
[`dev_tools/`](dev_tools/). The capsules and the plugin both use annizarr for every store
operation.

## Claude Code plugin

`datascales-skills` is a [Claude Code](https://claude.com/claude-code) plugin with five short
skills. It teaches an agent this workflow, so a person can ask for clusters, QC or a UMAP
without naming a tool. The skills work on any machine and name a capsule only when the task
matches one. This repository is the plugin's marketplace.

```
/plugin marketplace add aifimmunology/DataScales
/plugin install datascales-skills@datascales
```

| Skill | Covers |
|---|---|
| `datascales-workflow` | Planning a whole analysis: whether the workflow fits, the order of steps, whether a GPU is worth it, QC, starting values. Holds a map of this repository |
| `zarr-for-single-cell` | Building and tuning the store with annizarr |
| `icechunk-analysis-history` | Commits and branches: every cell on `main`, curated cells on `qc`, results per step |
| `rapids-out-of-core` | The GPU pipeline on data larger than memory |
| `spatial-on-gpu` | Xenium and Atera cell tables: QC, spatial graph, niches |

Source and details: [`plugins/datascales-skills/`](plugins/datascales-skills/README.md). The
marketplace file is [`.claude-plugin/marketplace.json`](.claude-plugin/marketplace.json).

## Code Ocean capsules

Sources are in [`capsules/`](capsules/README.md). Each capsule's `code/README.md` has its
fields and defaults.

| Capsule | Does |
|---|---|
| [`anndata_ingest`](capsules/anndata_ingest/code/README.md) | Grows one AnnData store run by run, as an Icechunk repository or a plain Zarr |
| [`spatial_ingest`](capsules/spatial_ingest/code/README.md) | Adds Xenium, Atera and SpatialData samples to one SpatialData Zarr |
| [`qc`](capsules/qc/code/README.md) | Reports cell quality; after a person reviews it, writes the passing cells |
| [`process`](capsules/process/code/README.md) | A pinned RAPIDS environment with an out-of-core scRNA notebook and a spatial notebook |

## Projects

| Folder | What it is |
|---|---|
| [`benchmarking_results/`](benchmarking_results/README.md) | Findings, figures and raw results: Zarr layouts, RAPIDS against scanpy, annizarr writer and auto-shard |
| [`rapids_user_notebook/`](rapids_user_notebook/README.md) | The standard GPU single-cell notebook and its pixi environment |
| [`Icechunk_multiuser_workflow/`](Icechunk_multiuser_workflow/README.md) | Demo: two users on branches of one versioned store |
| [`build_megazarr/`](build_megazarr/README.md) | Recipe for one large sorted store from several cohorts |
| [`datavis_realtime_analysis/`](datavis_realtime_analysis/README.md) | Browser app: label cells on a UMAP and re-cluster a selection on a GPU |
| [`atac_rna_scvi_benchmarking/`](atac_rna_scvi_benchmarking/README.md) | Findings: scVI and PeakVI latents against PCA and LSI for re-clustering |

## Benchmark tools (`dev_tools/`)

Each tool is its own package with its own pixi environment.

| Tool | What it does |
|---|---|
| [`rapids-benchmark`](dev_tools/rapids-benchmark/README.md) | Times each step of the GPU pipeline on a store: wall time, host memory, GPU memory. GPU machine only |
| [`zarr-query-bench`](dev_tools/zarr-query-bench/README.md) | Times row and column reads of a store's `X` |
| [`convert-to-zarr`](dev_tools/convert-to-zarr/README.md), [`zarrsmith`](dev_tools/zarrsmith/README.md), [`scizarr_IC`](dev_tools/scizarr_IC/README.md) | Frozen predecessors of annizarr, kept to reproduce the findings. Use annizarr for new work |

## License

Released under the [MIT License](LICENSE).
