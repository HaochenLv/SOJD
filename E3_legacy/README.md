# E3 · Rechecking the frozen partitioning comparisons

The archive contains 216 pre-existing random deployments and the four cases from Fig. 9. Case D (`geant2012__native__12`) already belongs to the 216 cases. There are 219 distinct inputs. All proportions below refer to the random set only.

## Results

| Subset | Cases | SOJD lowers U vs Fixed split | SOJD lowers Φ vs Fixed split | Median reduction in Φ among improvements | Median increase in B among improvements |
|---|---:|---:|---:|---:|---:|
| Full archived sample | 216 | 0 | 23 | 33.33% | 10.50 pp |
| Can serve the reference load | 175 | 0 | 7 | 40.00% | 10.00 pp |
| Cannot serve the reference load | 41 | 0 | 16 | 33.33% | 11.58 pp |

Each archived optimum preserves the capacity of its own Capacity-first plan. The latter already supplies feasible ordered layer widths at this capacity, so Fixed split can always match that rate. The restricted domain freezes the ordered widths but may change GPUs, site order, and paths. In all 23 improvements, re-partitioning removed at least one site from the chosen order and reduced bit-hop rate at the same peak load. All 23 occurred in the restricted bandwidth tier, where capacities were divided by 50. Of the 108 nominal-bandwidth cases, none improved either network metric through re-partitioning. The median reduction over the full 216 cases is zero. The 35 peak-load gains vs Capacity-first were all achievable with Fixed split.

The 216 archived cases cover four to six sites, three topologies, two models (105 30B and 111 70B), two workload mixes, and two bandwidth tiers. They are a different design from the new heterogeneity grid. A case is reference-feasible when its preserved estimated rate is at least its own reference rate. This was cross-checked against U ≤ 1 using exact fractions. A modeled overload at the reference rate is a valid planning output under the paper's definition.

## What was verified

1. For all distinct cases, the 2023 Azure positive-length filter with P+O ≤ 1,536 yielded 4,503 Code and 14,011 Conversation requests. The retained token counts and per-layer Helix prefill and four-sequence decode charges in `calibration.json` exactly reproduce all group traffic and per-GPU-type busy fractions. The snapshot contains aggregate statistics, with hashes of the originating files.
2. The archived baseline was `capacity`, which minimizes (δ, B, R, Φ). The archived SOJD oracle was `floor0`, which minimizes (U, Φ, B) while preserving the maximum estimated rate. For 193 of 216 cases the original SOJD witness already had the baseline's widths. The other 23 archival fixed-width optima came from the restricted search. The 661 stored arm checks comprise three arms on each of 219 inputs and four additional route-only records. Some records legitimately reuse a witness.
3. Both the unrestricted and fixed-width problems were freshly solved on each of the 219 distinct inputs. Each of the 438 solutions passed the independent placement, compute, memory, link-ledger and admissible-path checks. Exact rate, U, Φ and B matched the archived objectives throughout. No discrepancy was found in site order or ordered widths. The new and old routes need not be identical. For `geant2012__native__14`, R was 0.226602 in the archive and 0.201424 in the new solution in both arms. Both values fall below B = 0.84, preserving all four optimized objectives.
4. Each Fig. 9 route-only optimum was independently recomputed at the baseline's deployment and capacity. All four matched the original objective values. In A and B, the archived routing-only and fixed-width values had been inferred from a feasible unrestricted optimum with unchanged placement. In this recheck both restrictions were solved.

## Reproduction

Use Python 3.12 and OR-Tools 9.15.6755 with the shared `src` and `archived` directories at the same level as `E3_legacy`. The planning API comes from `src/study.py` and `src/nonuniform.py`. The original two-path exact routing backend is retained. Three processes ran the matrix with a 180-second watchdog per pair, and no worker timed out. Per-arm timings are diagnostics under concurrent execution and should not enter the runtime figures.

- `legacy_reference.zip` contains one JSON per distinct input, including demand, physical links, GPUs, path menus, labels and frozen witnesses. `source_hashes.json` gives its digest and the original input file digests. Source digests are indexed by original basenames. The prebuilt package is the starting point for this check.
- `recomputed.zip` contains the achieved exact objective values, full and fixed witnesses, verification flags and corresponding archived scores. `fig9_routes.json` contains the four re-solved route-only witnesses.
- In a fresh copy containing the code, `source_hashes.json`, `legacy_reference.zip` and `calibration.json`, run `python -B recheck.py run` followed by `python -B summarize.py`. The solver creates `recomputed.zip` exclusively. To inspect an existing archive without repeating all planning solves, `python -B summarize.py` checks the records, re-solves Fig. 9 route-only cases, and refreshes `paired_results.csv`, `fig9_routes.json` and `summary.json`. No external source files are needed for these two commands. Preserve the original release files when reproducing.
- The CSV holds archived raw fractions for rates in requests/minute, U and B as unit fractions, and Φ in bit·hop/s. Divide Φ by one million to express Mbit·hop/s. The normalized R column records the archived value. The summary identifies the two arms of the one legal R tie. Blank route-only cells outside Fig. 9 mean that route-only was not tested on that input.
