# pi0.5 DROID perf artifacts

Scripts and raw data backing the numbers in [`../perf_pi05_droid.md`](../perf_pi05_droid.md).

Everything here previously lived in `/tmp` and was lost once to a `/tmp` wipe.
Paths are now durable and in-repo. Nothing in this folder is regenerated
automatically — regenerate deliberately with the scripts below.

## Layout

| Path | What it is |
|---|---|
| `data/droid_requests_30.json` | The 30 DROID requests fed to **both** mstar and openpi. Image paths point at `mstar-benchmark-cache/` in the repo, not `/tmp`. |
| `results/mstar_run1_cool.json` | mstar benchmark, cooled GPU, 45 C. JCT mean `84.06 ms`. |
| `results/mstar_run2_rerun.json` | mstar benchmark, cooled GPU, 58 C. JCT mean `93.70 ms`. |
| `results/mstar_run3a_coldstart.json` | First run after server launch. JCT mean `70.02 ms` — **not representative**, see the cold-start artifact section in the perf doc. |
| `results/mstar_run3b.json`, `run3c`, `run3d` | Steady-state runs: `88.20` / `89.37` / `88.67 ms`. Mean of means `88.75 ms` — **this is the headline mstar number**. |
| `profiles/mstar_run3_series_prof.txt` | Combined dump for the whole run-3 series: `160` blocks = `40` per run x 4, in order 3a, 3b, 3c, 3d. Pass `30` as the second arg to `parse_prof.py` to get the last run (3d); slice earlier runs by editing `n_take`. |
| `results/openpi_nocompile_rerun.json` | openpi 3-image rerun, no torch compile. JCT mean `48.37 ms`. |
| `results/openpi_compile_rerun.json` | openpi 3-image rerun, torch compile on. JCT mean `47.47 ms`. |
| `profiles/mstar_run1_cool_prof.txt` | Server-side profiler dump for mstar run 1. |
| `profiles/mstar_run2_rerun_prof.txt` | Server-side profiler dump for mstar run 2 — source of the latency breakdown table. |
| `scripts/export_droid_requests.py` | Builds `data/droid_requests_30.json` from mstar's `DROIDDataset`. |
| `scripts/run_openpi_saved_requests.py` | Replays the saved requests through openpi in-process. Runs in the **openpi** env only. |
| `scripts/parse_prof.py` | Aggregates a profiler dump into the timeline and per-node tables. |

## Image data

The 90 PNGs (30 episodes x 3 cameras) referenced by `droid_requests_30.json`
live in `mstar-benchmark-cache/` at the repo root. That directory is durable on
disk but is **gitignored** (`.gitignore:21`), so it survives a `/tmp` wipe but
not a fresh clone. Regenerate it by running the benchmark once, or by running
`export_droid_requests.py`, which repopulates the cache from the HF DROID
dataset.

## Reproducing

Parse a profiler dump:

```bash
python test/pi05/perf_artifacts/scripts/parse_prof.py \
  test/pi05/perf_artifacts/profiles/mstar_run2_rerun_prof.txt 30
```

Re-export the request set:

```bash
cd /home/cong/repo/mstar && PYTHONPATH=/home/cong/repo/mstar \
  python test/pi05/perf_artifacts/scripts/export_droid_requests.py
```

Full mstar server-launch and benchmark commands are in
[`../perf_pi05_droid.md`](../perf_pi05_droid.md) under "MStar 3-Image Rerun on
Cooled GPU".

## Gotchas carried over from the runs

- The mstar server **hangs on the first request unless launched with
  `--log-stats-file`**. Every run here has profiling on; measured profiler
  overhead is `~9 ms`.
- The PaliGemma tokenizer was unavailable, so the server ran with
  `tokenizer is None` and fell back to raw UTF-8 byte tokens, which also drops
  `robot_state` from the prompt. Semantics only, not latency: both token counts
  land in the same captured `1024` CUDA-graph bucket. A tokenizer can be
  rebuilt offline from `/home/cong/.cache/openpi/big_vision/paligemma_tokenizer.model`.
- `[warn] could not load tasks.parquet: 'task'` — in `lerobot/droid_100` the
  instruction is the parquet index, not a `task` column, so every prompt falls
  back to `"manipulate the object"`. Applies equally to both systems.
- `run_openpi_saved_requests.py` starts its timer **after** `build_obs`, so PNG
  decode is excluded and there is no HTTP hop. mstar's JCT includes both. This
  favours openpi in the comparison.
