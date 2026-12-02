# HPC Guide

How to run `pricing_marl` experiments on the cluster, monitor them, and bring
results back. This replaces the old chronological log, which is preserved at
[docs/archive/HPC_PROGRESS_GUIDE.md](../docs/archive/HPC_PROGRESS_GUIDE.md)
(useful if you need the exact history of past reruns).

Everything in this folder is server-side tooling:

| File | Purpose |
|---|---|
| `heatmap.sbatch`, `heatmap_turingvm.sbatch` | exp02 full sweep (generic cluster / turingvm) |
| `heatmap_k30_qtable_turingvm.sbatch` | exp02 restricted to K=30 with Q-table snapshots → `data/result_K30_qtable` |
| `exp03_k_choice_{scrc,turingvm}.sbatch` | exp03 endogenous-K scan |
| `exp04_fix_k_choice_scrc.sbatch` | exp04 fixed heterogeneous-K |
| `exp05_k_1_scan_scrc.sbatch` | exp05 K=1 scan |
| `exp06_weighted_explore_scrc.sbatch` | exp06 weighted-exploration robustness → `data/results_exp06` |
| `exp07_no_collapse_scrc.sbatch` | exp07 no-state-collapse robustness → `data/results_exp07` |
| `exp08_async_poisson_scrc.sbatch` | exp08 async Poisson clocks → `data/results_exp08` |
| `exp09_calvano_ladder_scrc.sbatch` | exp09 Calvano ladder / mechanism decomposition → `data/results_exp09` (§8) |
| `exp10_seller_reset_main_scrc.sbatch`, `exp11_reset_mixed_n3_scrc.sbatch`, `exp12_reset_target_pm_scrc.sbatch` | seller-level reset experiments → `data/results_exp10/11/12` (§9) |
| `progress_report.py` | progress monitor for exp02-style result trees |
| `exp10_12_progress_report.py` | progress monitor for exp10–exp12 (`--exp 10|11|12`) |
| `exp0{3,4,5,6,7,8,9}_progress_report.py` | progress monitors for exp03–exp09 |
| `fix_initial_qtables.py` | one-off repair tool for old buggy `init` Q-snapshots (kept for reference) |

## 0. One-time migration to the new layout (as of 2026-08)

The repository was reorganized in 2026-08 (sbatch/progress scripts moved from
the project root into `hpc/`, debug analysis into `analysis/dev/`, backups
into `data/archive/`). The cluster copy at `~/bigdata/pricing_marl` still has
the **old flat layout**. All useful results have already been downloaded to
the laptop, so nothing on the cluster is precious. Before the next experiment
round, do a clean cutover:

```bash
# --- on the cluster ---
mv ~/bigdata/pricing_marl ~/bigdata/pricing_marl_old   # keep as safety net

# --- from the laptop: upload code + lookup tables (NOT results/archives) ---
cd ~/Documents/GitHub/Amazon_BuyBox_Reinforcement_Learning
rsync -av \
  --exclude '__pycache__' --exclude '.DS_Store' \
  --exclude 'data' --exclude 'analysis/figures' --exclude 'docs' \
  pricing_marl/ sl9818@login.scrc.nyu.edu:~/bigdata/pricing_marl/
rsync -av pricing_marl/data/lookup_tables/ \
  sl9818@login.scrc.nyu.edu:~/bigdata/pricing_marl/data/lookup_tables/
```

Notes:

- **Do not merge into the old folder** — stale root-level copies of
  `*.sbatch` / `progress_report.py` would risk being submitted by habit. A
  fresh folder guarantees only the `hpc/` versions exist.
- **Upload `data/lookup_tables/`** (currently ~127 MB): it saves recomputing
  every table on the first run. Everything else under `data/` stays local.
- The conda env lives in `~/.conda/envs/pricing_marl`, outside the project
  folder — it survives the move; no reinstall needed.
- Submission habit changes to: `cd ~/bigdata/pricing_marl && sbatch hpc/<file>.sbatch`
  (see §2). Progress checks become `python hpc/<...>_progress_report.py`.
- After the first successful new-layout run, delete the safety net:
  `rm -rf ~/bigdata/pricing_marl_old`.

## 1. One-time setup on the server

```bash
# project lives at ~/bigdata/pricing_marl (mirror of this folder)
rsync -av --exclude data --exclude '__pycache__' \
  pricing_marl/ sl9818@login.scrc.nyu.edu:~/bigdata/pricing_marl/

# create the conda env once
module load anaconda3/py3.9
conda create -n pricing_marl python=3.12
conda run -n pricing_marl pip install -r ~/bigdata/pricing_marl/requirements.txt
```

The sbatch scripts locate the env by probing a list of candidate paths
(`$HOME/.conda/envs/pricing_marl/bin/python`, etc.) — see the `ENV_PY` block
inside any `*_scrc.sbatch` if the env lives elsewhere.

## 2. Submitting a job

Always submit **from the project root** on the server:

```bash
cd ~/bigdata/pricing_marl
sbatch hpc/exp05_k_1_scan_scrc.sbatch
```

Notes:

- The `turingvm`/`scrc` scripts resolve the project root from
  `SLURM_SUBMIT_DIR` (they also tolerate being submitted from inside `hpc/`).
  `heatmap.sbatch` instead hard-codes `PROJECT_DIR="$HOME/bigdata/pricing_marl"`.
- Partitions in current scripts: `def` (SCRC, 32 CPUs) and `bigmem`
  (turingvm, 48 CPUs). Adjust `#SBATCH --partition/--cpus-per-task` per cluster.
- Worker count: the Python code reads `PRICING_MARL_N_JOBS` first, then
  `SLURM_CPUS_PER_TASK`. The sbatch scripts set this for you, plus
  `OMP_NUM_THREADS=1` etc. to prevent thread oversubscription.

### Targeted / partial runs (env-var filters)

Every experiment script accepts env-var filters so you can rerun a subset
without editing code. Naming pattern (see each script's header for the full
list):

```
PRICING_MARL_FILTER_N / _MU / _K                    # exp02
PRICING_MARL_EXP03_FILTER_N / _MU / _K              # exp03
PRICING_MARL_EXP04_FILTER_N / _MU / _K_PROFILE      # exp04
PRICING_MARL_EXP05_FILTER_N / _MU                   # exp05
..._EXPERIMENT_SET   (3strats | 4strats)
..._ROUNDS_PER_CONFIG, ..._MAX_EPISODES, ..._CONVERGE_PERIOD, ..._EVAL_H
..._RESULTS_DIR      (redirect output, e.g. for smoke tests)
```

### Smoke test before a big run

```bash
cd ~/bigdata/pricing_marl
export PRICING_MARL_EXP05_RESULTS_DIR="$HOME/bigdata/pricing_marl/data/results_exp05_smoke"
export PRICING_MARL_EXP05_FILTER_MU="0.04"
export PRICING_MARL_EXP05_ROUNDS_PER_CONFIG="1"
export PRICING_MARL_EXP05_MAX_EPISODES="100"
export PRICING_MARL_EXP05_CONVERGE_PERIOD="10"
export PRICING_MARL_EXP05_EVAL_H="60"
sbatch hpc/exp05_k_1_scan_scrc.sbatch
# then unset everything and submit the real run
```

## 3. Monitoring

```bash
squeue -u $USER
tail -f exp05_k1_<jobid>.out          # sbatch stdout log, written in submit dir

# progress by file counts ("paired" = run_<id>.parquet + run_<id>_qtable.parquet)
cd ~/bigdata/pricing_marl
python hpc/progress_report.py --rounds 100 --recent 20              # exp02 → data/results
python hpc/exp05_progress_report.py --rounds 30 --recent 20         # exp05 → data/results_exp05
# custom root (e.g. the K=30 qtable rerun):
python hpc/progress_report.py --root data/result_K30_qtable --rounds 100 \
  --grid-file experiments/exp02_heatmap_scan.py --n-count 5 --mu-count 10 --k-count 1
```

A run is complete only when **both** the eval parquet and the qtable parquet
exist; the runner skips finished run IDs on resubmission, so a crashed job can
simply be resubmitted.

## 4. Lookup-table reuse (saves hours)

Lookup tables (`data/lookup_tables/`) depend only on:
`N, num_grids, mu, a, c, a0, xi, K (base_K for exp03/04), strategy set, grid construction`.

They do **not** depend on: seeds/rounds, `converge_period`, `eval_H`, `beta`,
results directory, or (for exp03/04) the K-profile. So when rerunning with
different RL settings, keep the server's `data/lookup_tables/` in place and
only clear the results directory. Tables are file-locked, so parallel jobs on
a shared filesystem won't recompute them; grid-floor-affected configs get a
`_floorC` filename suffix automatically.

## 5. Getting results back

```bash
rsync -av sl9818@login.scrc.nyu.edu:~/bigdata/pricing_marl/data/results_exp05/ \
  ~/Documents/GitHub/Amazon_BuyBox_Reinforcement_Learning/pricing_marl/data/results_exp05/
```

Then run the analysis scripts/notebooks locally (see the main
[README](../README.md), §4).

## 6. Adding a new experiment (expNN checklist)

1. **Experiment script** `experiments/expNN_<name>.py` — copy
   `exp05_k_1_scan.py` as the template (it is the cleanest). Keep the
   conventions:
   - env-var filters named `PRICING_MARL_EXPNN_*`;
   - batch names `scan_<tag>_<label>_mu<mu>_k<K>` (analysis loaders parse this);
   - output root `data/results_expNN`;
   - call `run_experiment_batch(...)` from `src.runner` (or
     `src_ext_K_action.runner` for composite (rule, K) actions).
2. **sbatch file** `hpc/expNN_<name>_scrc.sbatch` — copy
   `exp05_k_1_scan_scrc.sbatch`, change the job name, exported env vars, and
   the final `python -u experiments/expNN_<name>.py` line.
3. **Progress monitor** `hpc/expNN_progress_report.py` — copy
   `exp05_progress_report.py` and adjust the expected grid / directory regex.
4. Smoke test with tiny overrides (§2), check output schema locally, then
   launch the full run.
5. Add the experiment and its figure/table mapping to the main README.

## 7. Current round: exp06 / exp07 / exp08 (reviewer response, 2026-08)

Full sequence, assuming the §0 migration is done:

```bash
# 1. login
ssh sl9818@login.scrc.nyu.edu

# 2. submit all three (independent jobs; each takes 32 CPUs on partition def)
cd ~/bigdata/pricing_marl
sbatch hpc/exp06_weighted_explore_scrc.sbatch
sbatch hpc/exp07_no_collapse_scrc.sbatch
sbatch hpc/exp08_async_poisson_scrc.sbatch

# 3. monitor
squeue -u sl9818
python hpc/exp06_progress_report.py --rounds 30    # expected 600 paired (N=3 + N=10, 4strats)
python hpc/exp07_progress_report.py --rounds 30    # expected 600 paired (300 per strategy set)
python hpc/exp08_progress_report.py --rounds 30    # expected 600 paired (300 per strategy set)
```

Then download from the laptop:

```bash
for e in exp06 exp07 exp08; do
  rsync -av sl9818@login.scrc.nyu.edu:~/bigdata/pricing_marl/data/results_$e/ \
    ~/Documents/GitHub/Amazon_BuyBox_Reinforcement_Learning/pricing_marl/data/results_$e/
done
```

and run the three `desc_exp0X_overview.ipynb` notebooks under
`analysis/robust_exp0X_*/`. If a job dies, just resubmit the same sbatch —
finished run IDs are skipped automatically.

## 8. exp09 — Calvano ladder (mechanism decomposition, 2026-08)

Five rungs (`cal_full`, `cal_smin`, `cal_arule`, `cal_both`, `cal_both_k30`)
× 10 mu × 30 seeds = **1,500 runs**, ~25 min on 32 cores. Self-contained: it
needs no lookup tables and does not read any other experiment's results.

```bash
cd ~/bigdata/pricing_marl
sbatch hpc/exp09_calvano_ladder_scrc.sbatch

# monitor (expected 1,500 paired: 300 per cell)
python hpc/exp09_progress_report.py --rounds 30
python hpc/exp09_progress_report.py --rounds 30 --cell cal_full   # one rung
```

Smoke test first, per §2:

```bash
PRICING_MARL_EXP09_RESULTS_DIR=$PWD/data/results_exp09_smoke \
PRICING_MARL_EXP09_FILTER_MU=0.25 \
PRICING_MARL_EXP09_ROUNDS_PER_CONFIG=1 \
PRICING_MARL_EXP09_MAX_EPISODES=20000 \
PRICING_MARL_EXP09_CONVERGE_PERIOD=2000 \
PRICING_MARL_EXP09_EVAL_H=600 \
sbatch hpc/exp09_calvano_ladder_scrc.sbatch
```

Engine validation (fast, no cluster needed): `python tests/test_exp09_engine.py`.

The optional low-β arm (Extention_Plan.md §4.5) is the same job with
`PRICING_MARL_EXP09_BETA=1e-6` and
`PRICING_MARL_EXP09_RESULTS_DIR=$PWD/data/results_exp09_lowbeta`; it is **not**
part of the scheduled round.

## 9. exp10 / exp11 / exp12 — seller-level reset (2026-11)

Reset is now a seller attribute (see the main README). Three jobs, all on the
core `src/` engine with `converge_period = 100,000`:

| Job | Runs | Rough wall time on 32 cores |
|---|---|---|
| exp10 `rall` (all sellers reset) | 50,000 | ~0.5 day |
| exp10 `rnone` (3-rule baseline, same convergence rule) | 50,000 | ~1.5–2 days |
| exp11 (N = 3, four reset configurations) | 12,000 | ~4–6 h |
| exp12 (reset target `p^M`) | 600 | < 30 min |

Wall times are extrapolated from laptop timings, not measured on the cluster.

**Measured on 2026-11-29 (first submission) — read this before reusing the table above:**

- 32 cores / 32G was not available. The `def` partition has four nodes (34, 14,
  16, 18 cores) and another user's jobs held 12 cores and ~230G on each, leaving
  about 7.3G of requestable memory per node. Resources were therefore overridden
  on the command line, without editing the sbatch files:
  `sbatch --nodelist=<node> --cpus-per-task=<n> --mem=<at most 7G> hpc/<file>.sbatch`
- Memory: about 130 MB per parallel worker (one `sstat` sample, exp12, 4 workers).
- Speed: one cluster core is roughly one third of a laptop core (from the first
  63 exp12 runs). Multiply the per-core cost behind the table by about 3:
  roughly 190 s per run for exp10 `rnone`, 55 s for `rall`, 60–75 s for exp11.
- exp10 at 100 seeds does not fit the 4-day limit on 20 cores (`rnone`) or
  6 cores (`rall`). Run it in two passes: first
  `PRICING_MARL_EXP10_ROUNDS_PER_CONFIG=30` (covers the whole grid), then the
  same command without that variable to add seeds 30–99.
- exp11 has a 2-day limit in its sbatch file; on 4 cores it needs about
  2–2.5 days. Pass `--time=4-00:00:00` on the command line.

```bash
# 0. from the laptop: upload code (no data, no docs)
cd ~/Documents/GitHub/Amazon_BuyBox_Reinforcement_Learning
rsync -av --exclude '__pycache__' --exclude '.DS_Store' \
  --exclude 'data' --exclude 'analysis/figures' --exclude 'docs' \
  pricing_marl/ sl9818@login.scrc.nyu.edu:~/bigdata/pricing_marl/

# 1. on the cluster: validate the engine (about a minute, login node is fine)
cd ~/bigdata/pricing_marl
~/.conda/envs/pricing_marl/bin/python tests/test_seller_reset_engine.py

# 2. smoke test (a few minutes), then inspect and delete the smoke folder
PRICING_MARL_EXP11_RESULTS_DIR=$PWD/data/results_exp11_smoke \
PRICING_MARL_EXP11_FILTER_MU=0.13 PRICING_MARL_EXP11_FILTER_K=30 \
PRICING_MARL_EXP11_ROUNDS_PER_CONFIG=2 PRICING_MARL_EXP11_MAX_EPISODES=3000 \
PRICING_MARL_EXP11_CONVERGE_PERIOD=500 PRICING_MARL_EXP11_EVAL_H=120 \
sbatch hpc/exp11_reset_mixed_n3_scrc.sbatch
python hpc/exp10_12_progress_report.py --exp 11 --root data/results_exp11_smoke --rounds 2
rm -rf data/results_exp11_smoke

# 3. real runs: four independent jobs (exp10 split by arm so they run side by side)
PRICING_MARL_EXP10_EXPERIMENT_SET=rall  sbatch hpc/exp10_seller_reset_main_scrc.sbatch
PRICING_MARL_EXP10_EXPERIMENT_SET=rnone sbatch hpc/exp10_seller_reset_main_scrc.sbatch
sbatch hpc/exp11_reset_mixed_n3_scrc.sbatch
sbatch hpc/exp12_reset_target_pm_scrc.sbatch

# 4. monitor
squeue -u $USER
python hpc/exp10_12_progress_report.py --exp 10     # expected 100,000 paired (50,000 per arm)
python hpc/exp10_12_progress_report.py --exp 11     # expected 12,000 paired
python hpc/exp10_12_progress_report.py --exp 12     # expected 600 paired
```

Notes:

- Because step 3 passes an env var on the `sbatch` line and the scripts use
  `--export=ALL`, each exp10 job only runs its own arm. Never submit two jobs
  that cover the same arm at the same time: both would write the same files.
- A job that is killed or times out can be resubmitted as is; finished run
  ids are skipped. To go faster, split an arm further by N, e.g.
  `PRICING_MARL_EXP10_EXPERIMENT_SET=rnone PRICING_MARL_EXP10_FILTER_N=10 sbatch ...`
  (again, no two jobs on the same arm *and* N).
- New lookup tables carry a `_rst<flags>` suffix (plus `_rtM` for exp12) and
  are computed on first use; the `rnone` and `r000` arms reuse the existing
  baseline tables.
- To reproduce the paper's original convergence rule instead, add
  `PRICING_MARL_EXP10_CONVERGE_PERIOD=10000` (same variable name with
  `EXP11` / `EXP12`) and point `..._RESULTS_DIR` at a separate folder.

Download from the laptop when done:

```bash
for e in exp10 exp11 exp12; do
  rsync -av sl9818@login.scrc.nyu.edu:~/bigdata/pricing_marl/data/results_$e/ \
    ~/Documents/GitHub/Amazon_BuyBox_Reinforcement_Learning/pricing_marl/data/results_$e/
done
```
