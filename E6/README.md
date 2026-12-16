# Comparison with Helix

## Table 10. Llama 2 70B replay

Both deployments use the official Helix simulator, GPU profiles, link delays and online MaxFlow scheduler on the same 24-GPU cluster. The published Helix placement serves requests on two pipelines. SOJD uses one pipeline. Both complete 828 requests within the measurement windows. SOJD has lower P95 time to first token (TTFT) in all 16 paired replays and a higher pooled P95 time per output token (TPOT).

| Deployment | Completed / arrivals | P95 TTFT (s) | P95 TPOT (s/token) |
|---|---:|---:|---:|
| Helix | 828 / 893 | 10.28 | 2.79 |
| SOJD | 828 / 893 | 8.52 | 3.62 |

We divide the 8% Azure 2024 Code sample used in Table 9 into four disjoint 2% samples. Each sample runs separately over the same four consecutive six-minute windows, preserving arrival times and token counts. The first minute of each window is warm-up. We count a completion if the request arrives after warm-up and finishes by the end of that window.

We let each run drain and pool the measured requests before computing nearest-rank percentiles. TTFT includes all 893 arrivals after warm-up. TPOT averages the intervals between successive output tokens for each of the 780 requests with at least two output tokens.

### Check the saved results

Run the commands from the extracted `SOJD` directory. Only Python 3.12 is needed for this step.

```sh
python -B E6/natural_results.py --verify records/E6/natural
```

The checker reads the paired timings in `measurements.csv` and reconstructs `table10.csv`, `by_sample.csv` and `by_window.csv` in memory. The row index restarts in each sample and window. A blank TPOT denotes a single output token. The archive omits raw trace rows and per-token event histories.

### Rerun Table 10

Rebuild the [Azure 2024 Code windows](../E5_workload/README.md) and obtain the [official Helix source](https://github.com/Thesys-lab/Helix-ASPLOS25/tree/8639497a4aaf1eb3b7594614cb0bbd376c1342b3). Use a separate Python 3.12 environment for the simulator. The commands use POSIX virtual environment paths. On Windows, replace `bin/python` with `Scripts/python.exe`. For an existing local trace, see [REPLAY.md](../REPLAY.md).

```sh
python -B E5_workload/rebuild.py --download
git -c core.autocrlf=false clone https://github.com/Thesys-lab/Helix-ASPLOS25.git helix-src
git -C helix-src -c core.autocrlf=false checkout 8639497a4aaf1eb3b7594614cb0bbd376c1342b3
python -m venv helix-env
helix-env/bin/python -m pip install -r E6/requirements-helix.txt
python -B E6/natural_replay.py --helix helix-src --helix-python helix-env/bin/python --out helix-run
```

Choose a new output directory. The runner verifies the upstream files, the saved 24-GPU placement and the reconstructed inputs. It runs both deployments for each sample and window and compares the resulting measurements with the archive. To repeat the comparison on an existing run, use

```sh
python -B E6/natural_results.py --input helix-run --check-against records/E6/natural
```

The planning procedure below regenerates the SOJD deployment from the 2023 Code workload. Table 10 uses the resulting 24-GPU plan, `plan_012.json`, and the original arrival times from 2024.

## Additional experiments at fixed arrival rates

The following checks reuse 72 requests at two offered rates and include a 21-GPU placement to examine sensitivity to the set of reachable GPUs. They use shorter windows than Table 10 and omit warm-up.

| Requests/min | Layout | Window completions / 72 | Output tokens in windows | P95 TTFT (s) | P95 TPOT (s/token) |
|---:|---|---:|---:|---:|---:|
| 6 | Published Helix | 69 | 1,310 | 10.203 | 1.695 |
| 6 | SOJD, K=24 | 68 | 1,299 | 8.081 | 3.289 |
| 6 | SOJD, K=21, supplementary | 69 | 1,328 | 7.556 | 2.403 |
| 12 | Published Helix | 63 | 1,021 | 10.203 | 2.877 |
| 12 | SOJD, K=24 | 60 | 960 | 8.081 | 5.032 |
| 12 | SOJD, K=21, supplementary | 61 | 1,001 | 7.558 | 4.951 |

### Regenerate the placements and fixed-rate runs

Install the planner dependencies and rebuild the two Code inputs. Skip any inputs already rebuilt. For local source files, follow the offline instructions in [REPLAY.md](../REPLAY.md). Running the E4 and E5 simulation sweeps is optional.

```sh
python -m pip install -r requirements.txt
python -B E4_workload/reconstruct.py --download
python -B E5_workload/rebuild.py --download
python -B check_replay_files.py --with-data
```

Use separate environments for planning and simulation to keep the numerical dependencies compatible. Our runs used Python 3.12.10, OR-Tools 9.15.6755 in the project's planner environment, and the versions in `requirements-helix.txt` for the simulator. The released Helix implementation imports gurobipy. The comparison uses LoadExisting and does not request a new Gurobi optimization. The replay scripts require no GPUs. Supply the official source separately, respecting its license. Use the same Helix checkout and environment as for Table 10.

```sh
python -B E6/reproduce.py --helix helix-src --helix-python helix-env/bin/python --out E6/replication
```

Run the last command using the project planner environment. The runner enforces a new output directory, a zero Python hash seed, independent simulation instances and the 119 upstream file digests in `helix_inputs_sha256.json`. It does not fetch data or install packages. The optional `--pkgs` argument accepts an existing local directory of Helix packages. See the upstream [Helix artifact](https://github.com/Thesys-lab/Helix-ASPLOS25/tree/8639497a4aaf1eb3b7594614cb0bbd376c1342b3) and [paper](https://doi.org/10.1145/3669940.3707215). The Azure trace provenance and extraction rules are documented in [E4](../E4_workload/README.md) and [E5](../E5_workload/README.md).

### Check the fixed-rate runs

The runner generates `E6/replication/` and calls the summarizer automatically. To repeat its full event audit after that run, use

```sh
python -B E6/summarize.py --out E6/replication
```

This command checks the six endpoint plans and supplementary 21-card plan, reconstructs the request slices from E5, and verifies the recorded chains and layer coverage. It recalculates the three CSV tables and compares them with the tables in the new run directory. The corresponding fixed-rate tables are in `records/E6/`.

### Design of the fixed-rate experiments

- **Common environment.** Llama 2 70B, official 3cluster24 topology, four A100s, eight L4s and twelve T4s. Both primary arms load their layouts into the unmodified online MaxFlow simulator with KV high-water mark 0.9 and expected output length ratio 0.6. Each loaded stage uses the native KV capacity for its GPU type and resident layer count. Each replay uses the original bandwidth and propagation delay for the selected GPU pair. The engine uses payload bytes divided by the configured rate. One unit called mbps in this artifact corresponds to 10⁶ bytes/s.
- **Scope of the baseline.** The released Helix ILP solution loads 122 layer copies across 24 cards. It permits five complete GPU paths. Physical T4 indices 9, 12 and 23 have no connections in the released layout. Of 21 reachable devices, 20 were used on two chains of lengths 14 and 11 with 39 and 33 requests per rate. We retained the original deployment and scheduler. We did not reoptimize the Helix placement for this workload.
- **Primary SOJD placement.** The planner used 4,503 eligible Azure 2023 Code length pairs, four equal-rate groups, four resident slots per group and a 1,536-token reservation. The reference rate was 6 requests/min. Compute costs use linear interpolation of official per-layer prompt profiles and the per-token cost of a four-request decoding batch. Memory feasibility uses the SOJD layer-specific weight and workspace ledger with official decimal GPU memory sizes. The common execution engine uses the official model manager for both layouts. The exported layers were checked against both ledgers. We used the minimum inter-GPU bandwidth per region pair for the planning abstraction, a single direct logical link per pair and zero background traffic. All 24 cards carry distinct consecutive stages. All six endpoint orders tied on the four exact objectives. Ascending region indices selected 0→1→2. This comparison cannot isolate the benefits of site ordering, layer partitioning or shared-link traffic engineering.
- **Supplementary SOJD placement.** To examine sensitivity to the reachable inventory, a post-primary run removed the three disconnected T4s, used the published start and end regions (2→1→0), and reassigned interchangeable devices within the same region and type to match the physical endpoints 19 and 1. Both original and reassigned witnesses pass the planner audit. This check changes multiple factors together, including the number of stages. The comparison retains the original Helix results.
- **Shared workload.** Each of the first three E5 Azure 2024 Code windows contributed the first 24 requests in its pre-established 2% substream. Relative arrival times were scaled by the interval from the first through the 25th arrival to 240 or 120 seconds. Exact lengths and event order were preserved. The same 72 requests appear at both rates. These slices are neither independent between rates nor disjoint from E5. There was no warm-up. Model loading was excluded.
- **Events.** For a target of O output tokens, one initialization and O−1 increments produce O sink events, including the case O=1. The last event determines window completion. Time to first token is the time from arrival to the first sink event. TPOT is the duration between first and last results divided by O−1 for the 62 requests per rate having O>1. All requests ran through drain for latency. Nearest-rank percentiles pool requests across the three slices. The last two columns of `summary.csv` and `per_window.csv` separately report linearly interpolated P95 values. All 18 runs drained, and each iteration traversed all 80 layers in order exactly once. These are simulation results.
