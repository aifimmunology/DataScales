---
name: spatial-on-gpu
description: Analyses spatial transcriptomics cell tables (10x Xenium, Atera, or any SpatialData table with cell coordinates) with rapids-singlecell on a GPU. Use when someone wants spatial QC, a spatial neighbor graph, tissue niches or zones, neighborhood enrichment, co-occurrence, ligand-receptor analysis or spatially variable genes on a GPU, wants to combine several spatial samples, or asks how a SpatialData store fits with Zarr and Icechunk. Not for segmentation, image processing or dissociated scRNA.
---

# Spatial analysis on a GPU

Spatial statistics run on the cell table: counts in `X`, cell centers in `obsm["spatial"]`.
`rapids-singlecell` has GPU versions of the squidpy graph functions under `rsc.gr`. The calls
below are copied from the team's Atera breast cancer notebook (170,057 cells × 18,028 genes,
`capsules/process/code/notebooks/` in the DataScales repository; rapids-singlecell 0.18.1,
squidpy 1.8.3, spatialdata 0.8.0). They were run as written on 2026-12-01 on one Xenium
sample (259,541 cells × 480 genes, 1× A100 80 GB, rapids-singlecell 0.18.1; about 55 s,
single run), with expression clusters in place of `cell_type`. `rsc.gr.ligrec` and
`rsc.dcg.ulm` were not run. Print
`rsc.__version__` and check a failing call against the docs. One sample of this size fits on
a GPU without Dask. The institute's Xenium best-practices file
(`standardized_notebooks/xenium/best-practices/readme.md`) is the reference for choices.

## The data

| Object | Holds | Use it for |
|---|---|---|
| SpatialData `.zarr` | Images, shapes, transcripts and tables per sample | Viewing, cropping, anything that needs images |
| Per-sample table (`<sample>_table`) | That sample's cells, its gene panel, `obsm["spatial"]` in µm | Every spatial step |
| Joint table (`table`, from the `spatial_ingest` capsule) | All samples' cells, union of genes, no coordinates | Clustering and labelling across samples |

- Read only the table: `read_elem(zarr.open_group(STORE, mode="r")["tables/table"])`.
- The whole SpatialData store stays plain Zarr. Icechunk cannot hold its points and shapes,
  and `spatialdata` 0.8.0 reads and writes paths only. A table alone can be versioned.
- In a joint table a gene a sample did not measure reads 0. Compare samples only on genes
  measured in all of them.
- annizarr has no reader for Xenium or Atera bundles.

## QC

Cut-offs depend on the tissue and the panel. Plot where in the tissue each cut-off removes
cells and confirm with the person before filtering.

| Check | Starting point |
|---|---|
| Low counts | Notebook: at least 10 transcripts. `qc` capsule default: 20 |
| Low genes | `qc` capsule default: at least 5 |
| Nuclei | At least 1 nucleus per cell; review cells with several |
| Negative probes | No more than 4 to 5 per cell; plot them to find poor regions |
| Mitochondrial % | Usually absent: most panels have no MT genes |
| Doublets | Scrublet is not designed for spatial data; top 1 to 2% at most, with caution |

## The steps

```python
import cupy as cp, numpy as np, anndata as ad, pandas as pd, rapids_singlecell as rsc, rmm
from rmm.allocators.cupy import rmm_cupy_allocator
rmm.reinitialize(managed_memory=True, pool_allocator=False)    # spill to host RAM, not fail
cp.cuda.set_allocator(rmm_cupy_allocator)

adata.X = adata.X.astype(np.float32)
rsc.get.anndata_to_GPU(adata, convert_all=True)
rsc.pp.calculate_qc_metrics(adata, expr_type="counts", var_type="genes", log1p=True)
keep = adata.obs["total_counts"] >= 10                         # confirm the cut-off
if "nucleus_count" in adata.obs:
    keep &= adata.obs["nucleus_count"] >= 1
adata = adata[keep].copy()
rsc.pp.filter_genes(adata, min_cells=3)
adata.layers["counts"] = adata.X.copy()
rsc.pp.normalize_total(adata)
rsc.pp.log1p(adata)
adata.layers["lognorm"] = adata.X.copy()
rsc.pp.highly_variable_genes(adata, n_top_genes=2000, flavor="seurat_v3", layer="counts")
rsc.pp.pca(adata, n_comps=50, mask_var="highly_variable")
rsc.pp.neighbors(adata, n_neighbors=15, use_rep="X_pca")
rsc.tl.leiden(adata, resolution=1.0, key_added="leiden_expr")
rsc.tl.umap(adata)

rsc.gr.spatial_neighbors_delaunay(adata, percentile=99)        # drops the longest 1% of edges

niche_ad = ad.AnnData(X=rsc.get.X_to_CPU(adata.obsm["X_pca"]), obs=pd.DataFrame(index=adata.obs_names))
niche_ad.obsp["spatial_connectivities"] = adata.obsp["spatial_connectivities"]
rsc.gr.calculate_niche_cellcharter(niche_ad, n_components=9)   # niches on PCs, not all genes
adata.obs["cellcharter_niche"] = niche_ad.obs["cellcharter_niche"].astype("category").values

rsc.gr.co_occurrence(adata, cluster_key="cell_type", interval=np.linspace(0, 250, 26), multi_gpu=False)
rsc.gr.nhood_enrichment(adata, cluster_key="cell_type", n_perms=500)
moran = rsc.gr.spatial_autocorr(adata, mode="moran", layer="lognorm", copy=True)
```

| Point | Why |
|---|---|
| Niches on the 50 PCs | On all 18,028 genes the GPU ran out of resources |
| Number of niches (9 here) | A choice for this tissue. Ask the person; compare with zones they expect |
| `percentile=99` | Triangulation links cells across gaps in the tissue |
| `rsc.gr.ligrec` | Needs the AnnData back on the CPU (`rsc.get.anndata_to_CPU`) and takes no seed; set `cp.random.seed` |
| squidpy plots | CPU only: move the AnnData back once, before plotting |
| Cell types | The notebook scores marker genes with `rsc.dcg.ulm` and labels each cluster by its best mean score. The marker list is for that tissue only |

## Rules

- **Keep samples apart in spatial steps.** Each sample has its own coordinate system, so a
  graph must never link cells from two samples. Either run the spatial steps on one sample's
  table at a time, or on a table holding several samples pass `library_key="<sample column>"`
  to `rsc.gr.spatial_neighbors_delaunay` (run on four Xenium samples, 2.3M cells: no edge
  between samples). Cluster on the joint table and map labels back by `cell_id`.
- **Labels need a tissue reference.** The `anndata_ingest` capsule's default CellTypist models are PBMC
  models. For tissue, use a reference for that tissue cut down to the panel's genes, or
  marker scores per cluster, and expect manual review.
- **CellCharter is the team's usual tool for zones**; treat zones as a tool, not ground truth.
- For a joint table too large for one GPU, use `rapids-out-of-core` for the expression steps.
- Save results under their own names (`spatial_leiden`, `X_umap_spatial`) so they do not
  replace results from an scRNA run on the same table.
- **Save one copy, with a history.** Drop layers that repeat `X`, then save the analysed
  table as an Icechunk repository (`az.convert(adata, ...)` in `icechunk-analysis-history`)
  and add later results as commits. Use `adata.write_zarr` only if the person asks for plain Zarr. In the team's test both agents left 14 to 15 GB
  of `.h5ad` with five or six copies of a 2.3M-cell matrix.
- **Record the run.** Put the library versions, the GPU and the settings used into
  `uns` or a small JSON file beside the outputs.
