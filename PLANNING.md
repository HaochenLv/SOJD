# Reproducing the planning experiments

Start in a fresh copy of the package root. The commands below use 64-bit CPython 3.12.10 with assertions enabled. The planner requires OR-Tools. Plotting requires Matplotlib. A CPU is sufficient. The separate Helix replay has its own environment.

~~~sh
python -m pip install ortools==9.15.6755 matplotlib==3.11.1
python -I -B smoke_plan.py
~~~

The smoke check reconstructs all six path catalogs, compares both E1 solvers on seven sites, verifies a uniform case, exercises E2 integer routing and solves all four E3 arms on one instance. It writes no trials. The planning entry point is `src/study.py`. Import it before `nonuniform` when using the library directly. The 14 modules in `archived/` retain the original planning definitions with local imports. Obsolete launchers, unrelated replay code and historical search paths were removed. The witness checker in `A4_oracle/` uses independent rational arithmetic.

## Full runs

~~~sh
python -B E1_audit/certify_scale.py --output E1_certificates.json
python -B src/run.py original
python -B src/run.py prefix
python -B src/summarize_e1.py
python -B src/plot_e1.py
python -B src/e2.py
python -B src/summarize_e2.py
python -B src/e3.py
python -B src/summarize_e3.py
~~~

The certificate command requires an unused filename under `E1_audit/`. If the certificate already exists, substitute `--verify E1_certificates.json`. It recomputes the 30 E1 lower bounds and witnesses. The algorithm under test never reads these certificates. The E1 summarizer uses both trial JSON and JSONL progress logs.

Runners create `E1_original/`, `E1_prefix/`, `E2/` and `E3/` alongside `src/`. Summaries and plots go into `E1/`, `E2/` or `E3/`. Completed trials are reused. Use a separate clean copy for a fresh run. Records placed under `records/` alone are outside the runners' working paths.

The reference timing protocol used Windows. E1 and E2 pin each isolated worker to logical CPU 2, with a 1,536 MiB working-set guard and planning budgets of 45 and 20 seconds respectively. The independent certificate command pins CPU 6 on Windows. Windows execution requires those processor indices to be available. Other platforms skip affinity and the live working-set guard. Run the factorial E1 baseline with an external memory limit there. Completion, elapsed time and memory cutoffs depend on the host. Summarizers enforce the reference protocol and may stop if a new run hits a different budget or solver outcome. Preserve its trial records and report any limit explicitly. E3 uses three workers and makes no timing comparison.

## Inputs and path rules

* **E1.** The six files in `data/` specify 7–12 occupied GPU sites, 18 candidate cards, 14 active cards, endpoints A and E, per-layer memory and load, four request groups at a combined six requests per minute and a directed network. The zero-background objective is included for checking. The only varying background rates are on R4a→E and R4b→E. Each setting has three repetitions per solver.
* **Paths.** Build ordered pairs of distinct occupied sites. Sites in one region share two aggregation switches and have one two-edge path per switch. Across regions, take the ordered product of the two source switches, K1 or K2 and the two destination switches. Switches are sorted by name with the destination switch varying fastest. This gives eight four-edge paths. Each edge identifier denotes one directed link. The smoke check compares both membership and order.
* **E2.** The seven-site 40/0 case anchors 32 configurations with three repetitions each. Keep total compute demand, forward and feedback rates and 16 sequence reservations constant. Select the requested number of routes from zero-based indices 0, 7, 2, 5, 1, 6, 3, 4, skipping unavailable indices. Same-region pairs therefore retain at most two. The meter in `E2_audit/` distinguishes enumeration and CP-SAT calls, including isolated subproblems.
* **E3.** The 378 configurations restrict the catalog to A, B, C and E and keep the first and last paths per pair. The two paths per pair are edge-disjoint. The grid varies the GPU mix at B and C, sequence reservation, E ingress capacity and intermediate-site traffic. `E3_fixed/arms.py` checks Capacity-first, rerouting alone, fixed ordered layer widths with placement search, and full SOJD at a common sustainable rate. The original-case recheck is a separate legacy experiment.

## Optional reconstruction of E2 weights

The supplied `E2_trace/weights.json` suffices. No trace download is needed for planning. To verify the aggregate offline, use the original Microsoft [Azure 2023 Conversation CSV](https://github.com/Azure/AzurePublicDataset/blob/215becdacba1ce682c7368642ce97d5a332de7a6/data/AzureLLMInferenceTrace_conv.csv) from the [Splitwise dataset](https://github.com/Azure/AzurePublicDataset/blob/215becdacba1ce682c7368642ce97d5a332de7a6/AzureLLMInferenceDataset2023.md), Patel et al., ISCA 2024.

~~~sh
python -B E2_trace/extract_weights.py --source AzureLLMInferenceTrace_conv.csv
~~~

Alternatively use `--download` in place of the local source argument. The script checks the pinned CSV digest, retains 14,011 of 19,366 requests with positive P and O and P + O ≤ 1,536, and sorts by total length then physical line. For G equal to 1, 2, 4, 8 or 16, bin i covers ranks from floor(iN/G) through floor((i+1)N/G) − 1. Store counts and sums of P + O − 1 and O − 1. These offline length bins isolate routing sensitivity. They assume no online output-length predictor. The script compares aggregate wire rates against all six inputs and verifies or creates the same weights file.
