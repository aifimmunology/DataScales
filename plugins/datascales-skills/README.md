# datascales-skills

Skills that help an agent build a workflow with `rapids-singlecell`, Zarr and Icechunk for
large single-cell and spatial data, as the DataScales team at the Allen Institute for
Immunology runs it. They teach the tools and work on any machine.

**Owning team:** TODO (team name and support channel).

## Install

This plugin lives in the DataScales repository, which is its marketplace:

```
/plugin marketplace add aifimmunology/DataScales
/plugin install datascales-skills@datascales
```

The skills expect [annizarr](https://github.com/A-Jolly-Holly/annizarr) (`pip install annizarr`,
[docs](https://a-jolly-holly.github.io/annizarr/)) for the store, and `rapids-singlecell` on a
Linux machine with an NVIDIA GPU for the analysis.

## Skills

One file per skill, about two screens each.

| Skill | Use it when | Lines |
|---|---|---|
| `datascales-workflow` | Planning a whole analysis: whether the workflow fits, the order of steps, whether a GPU is worth it, QC, starting values. Holds `map.md`, a one-page map of the team's projects and Code Ocean capsules | 131 + 64 |
| `zarr-for-single-cell` | Building or tuning the store: layout, sort order, chunks, annizarr commands, reading efficiently | 112 |
| `rapids-out-of-core` | Running the GPU pipeline on data larger than memory: cluster, loading, the calls, sizing, slow or out-of-memory runs | 145 |
| `icechunk-analysis-history` | Commits and branches: raw on `main`, QC as a state, results per step, reading an earlier state | 162 |
| `spatial-on-gpu` | Xenium or Atera cell tables: QC, spatial graph, niches, neighborhood statistics | 115 |

QC thresholds and analysis parameters are starting points the agent confirms with you.

## What was run

| Part | Status |
|---|---|
| annizarr commands, Icechunk calls, lazy reads, the QC write from `main` to branch `qc` | Run on 500 to 600-cell synthetic stores, macOS, annizarr 0.2.4, icechunk 2.4.1, anndata 0.13.4, zarr 3.4.2 |
| The same commands and calls on Linux | Run on 2026-12-01 on a 204k-cell PBMC store, annizarr 0.2.4, icechunk 2.3.1, anndata 0.12.19, zarr 3.4.2. The QC write needed one anndata setting, now in the skill |
| GPU calls in `rapids-out-of-core` and `spatial-on-gpu` | Copied from the team's `process` capsule notebooks. Run as written on 2026-12-01 on 1× A100 80 GB, rapids-singlecell 0.18.1, RAPIDS 26.4: scRNA on 182k and 2.0M cells, spatial on one Xenium sample of 259,541 cells. `rsc.gr.ligrec` and `rsc.dcg.ulm` not run. |
| Timings and memory figures | Quoted from the DataScales repository's findings; single runs unless stated |

## Sources

- DataScales repository: `benchmarking_results/`, `rapids_user_notebook/`,
  `Icechunk_multiuser_workflow/` and `capsules/`, all on `main`.
- annizarr documentation: https://a-jolly-holly.github.io/annizarr/
- Xenium best practices: `standardized_notebooks/xenium/best-practices/readme.md`.

## Changing this plugin

Bump `version` in `.claude-plugin/plugin.json` with every change and run
`claude plugin validate plugins/datascales-skills --strict` from the repository root. When a
capsule, a benchmark finding or an annizarr command changes, update the skill or the map that
quotes it.
