---
name: datascales-workflow
description: Plans an analysis of large single-cell or spatial data as one workflow, AnnData on Zarr, Icechunk history and rapids-singlecell on a GPU, as the DataScales team at the Allen Institute for Immunology runs it. Use when someone wants to analyse data that is too big for memory, keeps growing or is shared between people; asks whether a GPU is worth it; wants QC through clustering at scale; or asks which DataScales tools, capsules or benchmarks exist. Start here for a whole analysis; the topic skills cover single steps.
---

# The DataScales workflow

DataScales is a set of tools and measured habits for single-cell data that outgrows one
`.h5ad`: one AnnData store on Zarr v3, built with `annizarr`, versioned with
Icechunk, analysed out-of-core with `rapids-singlecell` and Dask on a GPU. Everything here
works on any machine. [map.md](map.md) lists the team's projects and Code Ocean capsules;
name a capsule only when the task matches one closely.

## When it does not fit

Say so and stop. Plain scanpy on an `.h5ad` is the better choice when the data is small, and easily fits in
memory, one person uses it and it will not grow. The scope is small 1 time analysis.
A store is worth building when samples keep arriving, several people share the data, or the
matrix does not fit in memory. Seurat objects and MuData must be exported to `.h5ad` first.

## The workflow

| Step | What happens | Skill |
|---|---|---|
| 1. Build one store | Convert the `.h5ad` / 10x files to one Zarr store, raw counts in CSR `X`, cells sorted by the label people filter on | `zarr-for-single-cell` |
| 2. Keep every cell on `main` | Build the store as an Icechunk repository. `main` holds every cell as ingested and is changed only by ingest | `icechunk-analysis-history` |
| 3. QC makes the curated store | Compute metrics, agree thresholds with the person, write only the passing cells to branch `qc`, record the decision | below |
| 4. Analyse on the GPU | Read the curated cells in blocks: normalize, HVG, PCA, neighbors, UMAP, Leiden | `rapids-out-of-core` |
| 5. Write small results back | Embeddings, labels and settings go into the store, one commit per step with a message. `X` is not rewritten | `icechunk-analysis-history` |

Spatial data (Xenium, Atera) follows the same steps on the cell table; see `spatial-on-gpu`.

**The history is the default, not an extra.** The person will ask for clusters, QC or a
UMAP, not for Icechunk. Whenever these steps apply, do steps 2 and 5 without being asked
and tell the person where the repository is. Use plain Zarr only if they ask for it.

## Should this run on a GPU?

Full pipeline, load to Leiden, on internal PBMC data. Every number is a single run.
Out of core capabilities should be considered depending on GPU memory size and or the dataset size
neighbors step is usually when GPU memory is at its peak. Managed memory is a great option

| Cells | scanpy on CPU | rapids, 1× A100 80 GB |
|---|---|---|
| 2M | 1 h 37 min | 2.1 min |
| 5M | 3 h 49 min, 295 GB RAM | 8.5 min |
| 13.8M | did not fit in memory | 23.7 min |
| about 30M | not run | about 46 min, GPU memory full |

- The CPU runs and the A100 runs were on different machines, so treat ratios as rough.
- GPU memory at the peak (neighbors), with managed memory: about 8 GB at 2M cells, 16 GB at
  5M, 40 GB at 13.8M, and a full 80 GB card at 30M. Host RAM stayed under 50 GB.
- A 15 GB Tesla T4 ran 1M cells in about 4 minutes (capsule README, single run).
- The gain is in neighbors, UMAP and Leiden, the steps people rerun while tuning.
- Reading in blocks is what bounds memory, with or without a GPU.
- Under a few hundred thousand cells that fit in memory, the team has no evidence a GPU
  workflow is worth the set-up. Say that, and let the person choose.

## Cell QC

What the workflow adds to QC is small: every cell stays on `main`, branch `qc` becomes the
curated store with only the cells that passed, and the decision is recorded. Thresholds
are per dataset. Show the person the
distributions and the number of cells each rule removes, and confirm before applying.

| Rule | Starting value (scRNA, PBMC) | Spatial panels (Xenium, Atera) |
|---|---|---|
| Genes per cell | keep 200 < genes < 5000 | at least 5 genes |
| Counts per cell | none | at least 20 transcripts |
| Mitochondrial % | below 10 | not used: most panels have no MT genes |
| Doublets | drop Scrublet calls | at least 1 nucleus; Scrublet is not built for spatial |

Record the thresholds and counts in the store and the commit metadata.
`icechunk-analysis-history` has the code, which writes the passing cells band by band so the
store never has to fit in memory. If the person asked for plain Zarr, write the passing
cells to a new store and keep the raw one. Gene filtering, ambient RNA and cell labelling are separate work.

## Starting values to confirm

These are the team's defaults, not rules. State them and ask before a long run.

| Step | Starting value |
|---|---|
| Rows per Dask block | 24,000 |
| Normalize | `target_sum=1e4`, then `log1p` |
| Highly variable genes | 2,000, flavor `seurat` |
| Scale | `max_value=10`, `zero_center=False` |
| PCA | 50 components |
| Batch correction | Harmony, only if the person names a batch column |
| Neighbors | 20 neighbors on the first 30 PCs, `ivfflat` |
| UMAP | `min_dist=0.45`, spectral init |
| Leiden | resolution 1.1 |

The institute's CPU notebooks use other values (50 neighbors, `min_dist=0.05`, Leiden 1.0),
so results will differ from an earlier CPU run. Ask which the person wants to match.

## What the team found

Single runs; hardware beside each number in the topic skills.

- Reading cells from CSR is fast and reading one gene from CSR is slow (about 29 s against
  0.26 s from a CSC copy, 2M cells on GCS). Keep `X` as CSR and add a CSC layer for gene reads.
- Sorting cells by cell type made a 200k-cell read 18 times faster (2.04 s against 37.2 s).
- One 80 GB GPU finished sooner than four smaller GPUs. Going from 1 to 4 GPUs on the same
  machine gave about 1.3 times, because UMAP and Leiden run on one GPU.
- Small Dask blocks are the hazard: 6,000-row blocks cost up to 1.9 times against 24,000.
- Not measured: Icechunk overhead against plain Zarr, storage shared between commits,
  several people writing at once.

## Traps that cross steps

- **Order matters.** Appending cells breaks the sort order and drops embeddings and graphs.
  Append, then sort, then analyse.
- **One writer at a time** on an Icechunk repository on a local or shared disk. Two processes
  committing at once lost half their commits with no error (reproduced 2026-11-30, local
  macOS disk, not tested on S3 or GCS).
- **The annizarr command line always reads `main`.** `--branch` names the branch written.
  To read another branch, pass `az.Repo(path, branch="qc")` in Python.
- **A Python script that calls annizarr needs `if __name__ == "__main__":`.** It starts
  worker processes, and without the guard the call fails on macOS.
- **Do not state more than was measured.** Give the hardware and "single run" with any
  number above.

## Which skill for which step

| Need | Skill |
|---|---|
| Layout, sort order, chunks, building or editing the store | `zarr-for-single-cell` |
| GPU cluster, loading in blocks, the analysis calls, slow or out-of-memory runs | `rapids-out-of-core` |
| Commits, branches, reading an earlier state, writing the curated store after QC | `icechunk-analysis-history` |
| Xenium or Atera tables, spatial graph, niches | `spatial-on-gpu` |
