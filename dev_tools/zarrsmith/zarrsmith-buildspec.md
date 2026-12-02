# zarrsmith build spec

zarrsmith = store-surgery ops on existing AnnData zarr stores (add-expr, rechunk, sort,
append), built on convert-to-zarr's shared core (one streaming/parallel engine, one
config/storage/encoding layer).

## Decisions (locked)

- **Split (2026-09):** two tools again. `dev_tools/convert-to-zarr` owns creation
  (`convert-to-zarr convert-h5ad|convert-10x-h5|concat-h5ads` — the public surface the repo
  workflows/tests pin) plus the shared core modules (sources/writers/engine/layout/config/
  storage/validation/errors/sorting). `dev_tools/zarrsmith` owns editing
  (`zarrsmith add-expr|rechunk|sort|append`) and depends on convert-to-zarr as a local path
  dependency — the core lives once.
- Name: **zarrsmith** for the editing tool.
- Mutation policy: additive ops (append, add-expr) write in place on plain zarr (new
  arrays/groups only, re-consolidate metadata if present); rewriting ops (rechunk, sort)
  always write a new store via temp + atomic swap. `--icechunk` turns any op into one commit.
- Append input: zarr stores only (convert h5ad first).
- Append extends X + obs only (2026-09): derived obs-aligned elements (obsm, obsp, layers)
  are all invalidated by new cells — embeddings from different runs don't share a coordinate
  space, graphs and layers go shape-inconsistent — so one `--drop-derived` flag drops them
  with consent; layers are re-derived separately with add-expr (the per-append full-matrix
  refresh was O(store) each time).
- Append `--extend-layers` (2026-09): CSR add-expr layers share X's sparsity exactly, so they
  extend in place — indices shift-copy from the cells store's X, indptr reuses X's appended
  values, data gets the lognorm (recorded target_sum) over the new cells only. O(appended nnz),
  old chunks untouched (icechunk snapshots keep sharing them). A marked layer whose indptr
  differs from X falls back to the drop plan; csc/dense layers still drop.
- Icechunk storage targets: local path or `s3://bucket/prefix` (env credentials). GCS
  scaffolding dropped. Icechunk repos auto-detected for inputs AND in-place targets.
- Build order: restructure → add-expr → rechunk → sort (standalone) → append.
- Code style: minimal, sparse comments (one-liners for real constraints only), no module headers.

## Status

- [x] Phase 0 — restructure (rename + converter.py split, tests green, zero behavior change)
- [x] Phase 1 — add-expr (ops/expr.py; csc/dense via disk-backed column-band buckets, csr streamed)
- [x] Phase 2 — rechunk (ops/rechunk.py; threaded tile copy, non-target elements copied as-is)
- [x] Phase 3 — sort (ops/sort.py sort_store; shares _stream_sorted_store with --backed convert)
- [x] Phase 4 — append (ops/append.py; in-place resize, --drop-obsp / --refresh-expr escapes)

Still open from the invariants list: peak-RSS assertions in tests, `--verify` flag.

## Review backlog (multi-agent review, hotfixes landed separately)

Efficiency (landed): sort concat threads for zarr-backed temps; icechunk cpus clamp
dropped (threads share one session — icechunk's documented pattern; commit stays single;
Session.fork() is the future path for the process-pool backed writers); configure_runtime
sets zarr async.concurrency/max_workers + pins BLAS, small pools in process workers;
add-expr factor pass fused into the transform (single data pass), int32 buckets, band
sizing accounts for the 20 B/entry write phase; append segments chunk-aligned + threaded,
target_sum persisted on the layer and honored by --refresh-expr; rechunk validates
--array before touching the output, streams obsm/obsp, caps workers×block RAM; sort
fail-fast on existing output, argsort-run bucketing (no per-group masks).

Efficiency (landed, 2026-09): append obs extends per column in place (schema validated at
the zarr encoding level, categorical codes/nullable values+mask appended directly, duplicate
check streamed over the store index) — append peak RAM is O(appended cells), not O(store),
and each icechunk commit no longer rewrites obs history; BLAS env pinned in the package
__init__ before numpy loads (setdefault after import was a no-op for OpenBLAS).

Efficiency (still open): rechunk tile alignment to both grids (source chunks straddling
output tiles are re-decoded); buffered temp-group appends in sort (tail-chunk RMW remains
at high-cardinality keys); icechunk Session.fork() for the backed process-pool writers.

Workflow (landed): sort auto-re-derives a lone gexp layer on the sorted output
(introspected fmt/chunks/target_sum); icechunk repos auto-detected (repo/ + snapshots/,
no zarr.json, or an s3:// URL) for inputs and in-place targets — add-expr/append work on
a repo with no extra flags; append presents a loss plan (derived-elements drop, cells-store
extras left behind) and requires a flag, --yes, or an interactive confirmation.
Vendored libs re-synced to the locked versions (zarr 3.3.0, anndata 0.12.19,
dask 2026.7.1, icechunk 2.1.2, rapids-singlecell 0.16.1); key APIs re-verified.

Hygiene (still open): one batch-bytes constant + helper (currently 6 copies), one
make-sparse-group helper (currently 5 hand-rolled), ZarrsmithError root + unified CLI
dispatch, merge the two parallel runners, scanpy → optional extra, temp+atomic-swap for
rechunk/sort or amend the claim above, --version/inspect, README fixes (--cpus/--backed
row, 64 MB cap claim, "Planned ops").

Tests (still open): remaining append guards, int32→int64 promotion via patchable
constant, rechunk of layers/raw/sharded arrays, memory-bound assertions.

## Module map (post-split)

```
dev_tools/convert-to-zarr/src/convert_to_zarr/   # creation + the shared core
├── cli.py         convert-h5ad | convert-10x-h5 | concat-h5ads (thin)
├── config.py      frozen dataclasses + TOML/YAML + CLI overrides + _resolve_backend_cfg
├── storage.py     plain-zarr / icechunk open_output_store + finalize
├── validation.py  input checks
├── errors.py      ConversionError
├── layout.py      codec + shard math (_x_compressors, _dense_shards)
├── engine.py      parallel band workers, _run_parallel, _stage progress
├── sources.py     input readers: h5ad eager/backed, 10x h5
├── writers.py     streaming dense/sparse/concat writers + anndata encoding attrs
├── sorting.py     _compute_sort + eager/streamed sort core (used by convert --sort-by)
└── ops/           convert, concat

dev_tools/zarrsmith/src/zarrsmith/               # editing (this tool); core via path dependency
├── cli.py         add-expr | rechunk | sort | append (thin)
├── expr.py        add_expr_layer
├── rechunk.py     rechunk_store
├── sort.py        sort_store (standalone; wraps convert_to_zarr.sorting)
└── append.py      append_cells
```

New ops read bands from a source and write through `writers.py`; each op should stay ~100–300
lines. The zarr-store source (open an existing store, expose X/parts/obs/var + band iteration)
is the shared piece the new ops need first.

## Phase 1 — add-expr

`zarrsmith add-expr STORE --format csc|dense|csr --chunk-elems N [--target-sum 1e4]`

- Reads CSR `X` (raw counts), writes log-normalized (`normalize_total(target_sum)` + `log1p`)
  values to `layers/gexp` with proper encoding attrs (`csc_matrix`/`csr_matrix`/`array`,
  shape attr, data/indices/indptr children). Create `layers` group with dict encoding if absent.
- csr output: per-row-band streaming (band sums → scale data → write). Trivially parallel.
- csc output: streamed transpose, two passes. Pass 1: histogram `indices` → CSC indptr.
  Pass 2: partition columns into K bands; scatter entries into per-band temp buckets; each
  band sorts + writes independently (parallel). Memory = one column band.
- dense output: column bands from the same pass; chunks `(n_obs, max(1, N // n_obs))`.
- `--chunk-elems N`: elements per chunk on the 1-D sparse arrays; dense derives from it.
- indptr/indices dtype: int64 when nnz > int32 max.
- This unblocks the datavis app's gene queries (browser reads the CSC column via
  indptr slice → data/indices range reads).

## Phase 2 — rechunk

`zarrsmith rechunk STORE --array X --chunks R C [--shards F] [--compressor ...] -o OUT`

- New store via temp dir + atomic rename; never in place.
- Dense: band size = common multiple of old/new row chunks → grid-aligned reads AND writes,
  disjoint bands in parallel, no locks (same pattern as _densify_band_segment).
- Sparse 1-D arrays: flat copy at new chunk size, parallel over aligned output ranges.
- dtype/codec byte-identical unless flagged (isolate the variable, per repo benchmarking rules).

## Phase 3 — sort (standalone)

`zarrsmith sort STORE --by COL... -o OUT`

- Zarr input; reuse the bucket-per-group + concat engine from convert_to_zarr/sorting.py
  (`_write_sorted_backed` is the reference implementation).
- Refuse when obsp present (permutation must reorder both axes). Same policy as today.

## Phase 4 — append

`zarrsmith append STORE --cells NEW.zarr`

- In place: extend X data/indices (one boundary-chunk RMW), rewrite indptr, extend obs arrays.
- Hard errors: var mismatch (names + order), categorical category mismatch (no silent
  union/coercion), X dtype mismatch.
- Detect indices/indptr int32 → int64 promotion when nnz crosses 2^31.
- Loud refusal + an explicit flag for invalidated derived elements — obsm/obsp/layers
  (`--drop-derived`); sorted-store contiguity gets a warning to re-sort.

## Cross-cutting invariants (every op)

- Output stays anndata-readable: encoding attrs on every new array/group (see repo CLAUDE.md
  AnnData section); verify against vendored anndata source when touching write paths.
- Memory bound = workers × band; assert peak RSS in tests (hermetic, tmp_path, tiny stores).
- Pin + log BLAS/OMP/Blosc threads; zarr read concurrency needs both `async.concurrency`
  and `threading.max_workers`.
- Re-consolidate metadata after mutation if the store had it.
- `--verify` flag (worth adding with Phase 1): reopen output, sampled checksum vs source.
- Icechunk: one commit per op, commit message = op + params.

## Later candidates (not scheduled)

subset (obs-query → new store), recompress/reshard as rechunk knobs, drop (remove
layer/obsm entry). Keep out: pipelines/DAGs, distributed clusters, GPU paths.
