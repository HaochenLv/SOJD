# Reproducing the replay and archived partitioning experiments

Run the commands below from the package root in a fresh working copy. Keep the
bundled experiment records separate from newly generated files. Use CPython
3.12 with assertions enabled, OR-Tools 9.15.6755 and Matplotlib. The simulator
also requires Node.js on PATH (tested with 24.24.0). No npm packages, GPU or
Helix installation are required for E3 legacy, E4 or E5. E6 has its own
environment and uses the two reconstructed inputs described below.

## Quick checks without downloading data

```sh
python -B check_replay_files.py
python -B src/dynamic.py
python -B E3_legacy/recheck.py pilot
```

The first command checks the portable sources and planning snapshots. The
second checks request admission, first output and final output times against
the original Python SegmentedReplay implementation. The distributed fixture
uses artificial sequences with one and twenty requests. The 20-request
fixture cycles eight prompt sizes and output counts 1–4 at 1 ms intervals.
These are smoke tests only. The pilot solves four archived deployment cases.

## Rebuild the two workloads

The package omits third-party trace rows and filtered CSVs. The following
commands retrieve the Microsoft Azure Code trace for 2023 and the first 2 MiB
of the 2024 Code release. Each script checks the source and generated file
digests. See [E4 workload](E4_workload/README.md) and
[E5 workload](E5_workload/README.md) for attribution, source URLs and filters.

```sh
python -B E4_workload/reconstruct.py --download
python -B E5_workload/rebuild.py --download
```

For offline use or a server that ignores HTTP range requests, substitute local
files. The second command accepts a full CSV or the exact binary prefix.

```sh
python -B E4_workload/reconstruct.py --source AzureLLMInferenceTrace_code.csv
python -B E5_workload/rebuild.py --source AzureLLMInferenceTrace_code_1week.csv
```

After either pair of commands, check the streams and reproduce the workload tables.

```sh
python -B check_replay_files.py --with-data
python -B E4_workload/audit.py
python -B E4_workload/audit.py --extra-link 0.85 --stem expanded
python -B E5_workload/audit_windows.py
```

E4 uses 4,503 filtered length pairs in `E4_workload/code1536.csv`. E5 uses
13,812 eligible records across four consecutive six-minute windows in
`E5_workload/eligible.csv`. E6 planning reads both files at these locations.
The E6 solver can run once they exist, independently of the E4 and E5 sweeps.

## E4 capacity sweep

```sh
python -B src/e4.py
python -B src/summarize_e4.py
```

The driver checks the engine, solves both planning instances, registers the
design and runs 120 trials. The summary applies the registered refinement rule.
In the recorded study it added three trials at 85% of the link-limited estimate.
The horizon is 600 seconds, including 120 seconds of warm-up. Each window
counts completions from all requests. Latencies use requests arriving during
measurement and follow them through drain. Outputs include `E4/summary.csv`,
`E4/trials.csv` and `E4/capacity.pdf`.

## E5 forecast error and longer windows

```sh
python -B src/e5plan.py
python -B src/e5.py
python -B src/summarize_e5.py
```

The planner builds 12 distinct forecast inputs before replay. The 14 scenarios,
two methods, three nested traffic shares and four windows give 336 comparisons
at the method-window level. Identical physical replay inputs share a single
result, giving 120 distinct runs. Each measurement spans [60, 360) seconds.
The E5 summary pools the drained arrival cohorts and takes nearest-rank
percentiles. The adapter's per-run diagnostic percentiles use linear
interpolation. Outputs include `E5/summary.csv`, `E5/paired.csv`,
`E5/trials.csv` and `E5/error.pdf`.

The drivers save immutable input registrations in each local `protocol.json`
and per-run JSON receipts under `trials/`. Run the commands in order. For a
clean repeat or changed code use a fresh working copy to avoid stale receipts.

## E3 archived comparisons

```sh
python -B E3_legacy/recheck.py run
python -B E3_legacy/summarize.py
```

The [archived-case guide](E3_legacy/README.md) describes the 219 distinct
cases, 438 unrestricted and fixed-width solves, and four additional route-only
checks. The supplied `legacy_reference.zip` and aggregate calibration are the
starting inputs. The run exclusively creates `E3_legacy/recomputed.zip`. To
summarize the recorded solutions directly, place a copy of that results ZIP
in the same directory in a fresh tree and run only the second command.

## Comparing a new run with the recorded study

```sh
python -B check_replay_files.py --with-data --with-results
```

Run this after all three experiments. It checks the two workloads, all
14 plans and the main E3, E4 and E5 tables. `replay_hashes.json` preserves
the recorded source and protocol digests alongside the portable versions.
The E4/E5 simulator and experimental drivers retain their original logic.
The only change in `src/dynamic.py` selects a synthetic regression file
when the original trace receipts are unavailable. The E3 scripts omit
private archive preparation and start from the frozen case ZIP. Original
input hashes there use source basenames.

New registrations hash the local sources and generated plans. Raw plan
digests can change because each run measures solver time. The comparison
strips only each method's `timing_ns` dictionary before hashing canonical
JSON. Text comparisons normalize line endings. Keep legacy protocols with
their recorded outputs, since copying an old registration into a new run
would mix these two sets of hashes.
