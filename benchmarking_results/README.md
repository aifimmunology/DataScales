# Benchmarking results

**Findings, not code.** Each folder holds what a benchmark *found* — a findings README,
`figures/`, and `results/` (raw per-run JSON/CSV with full provenance: library versions, git
commit, host/CPU/GPU, dataset shape + nnz + dtype, chunk/shard/codec). The instruments that
produced them live in [`dev_tools/`](../dev_tools/), each with its own README.

| Findings | What | Instrument |
|----------|------|------------|
| [`zarr_layouts/`](zarr_layouts/) | cell×gene **storage-layout query** benchmarks: dense vs sparse (CSR/CSC), gene- vs cell-axis queries, sorted vs unsorted, zarr read threading. | [`dev_tools/zarr-query-bench`](../dev_tools/zarr-query-bench/); stores built with [`dev_tools/convert-to-zarr`](../dev_tools/convert-to-zarr/) |
| [`rapids_vs_scanpy/`](rapids_vs_scanpy/) | **GPU pipeline** timings: RAPIDS vs Scanpy (in-memory and Zarr/Dask-streamed) per-step wall / host RSS / GPU VRAM across dataset sizes and cluster configs. | [`dev_tools/rapids-benchmark`](../dev_tools/rapids-benchmark/) |
| [`writer_engine/`](writer_engine/) | h5ad→zarr **writer engine**: old dask-based `convert-to-zarr` vs new thread/process-pool `annizarr`, wall time + peak RSS + CLI startup across dense/csr/backed/sharded cases. | [annizarr](https://github.com/A-Jolly-Holly/annizarr)'s `writer_engine_bench.py` (commit in the findings README) |
| [`autoshard/`](autoshard/) | annizarr's `chunks.auto_shard` (zarr v3 `shards="auto"` on 1-D sparse arrays): object-count/write-time cost vs read-latency effect (sequential/random/celltype), local warm-cache. | [annizarr](https://github.com/A-Jolly-Holly/annizarr) CLI (`convert --auto-shard`) + [`dev_tools/zarr-query-bench`](../dev_tools/zarr-query-bench/) |

## Where these findings are used

The [`datascales-skills`](../plugins/datascales-skills/README.md) Claude Code plugin quotes the
main numbers from `zarr_layouts/` and `rapids_vs_scanpy/` so an agent can choose a layout,
a block size and a GPU. When a finding here changes, update the skill that quotes it and bump
the plugin version.
