# Evidence for the submitted figures

These files use the original submission's numbering. They preserve the historical benchmark inputs, placements, paths, timings, and derived measurements. The data contain no raw Azure request traces. Cases reused across panels and methods are paired observations.

## Offline check

From the revision package root, run

~~~sh
python -B legacy_evidence/verify.py
~~~

The checker uses Python 3.12 and the standard library. It checks the SHA-256 manifest, recomputes planning metrics using rational arithmetic, reconstructs all figure tables, and verifies completion counts and pooled TTFT quantiles. It checks 668 plan rows, including 660 physical witnesses. The eight Capacity-first and Peak-first records for 7–10 candidate sites contain archived objectives and timings only. Their GPU and path columns are blank. Historical optimality and wall-clock time are not re-established by this arithmetic check. The optional `--write` flag regenerates the tables in place from the frozen records.

| Figure | Files | How to interpret the data |
|---|---|---|
| 1 | deployments.csv | Abilene D access in both directions. The original bandwidth scan includes 50, 100, 200 and 10,000 Mb/s. The compute arm uses the archived staged policy. |
| 2 | No numerical series | Schematic of the pipeline and forward and feedback traffic on a four-port fat-tree. |
| 3–4 | examples.csv | Calculated examples using 60 requests/min, busy fraction 0.6, and a 20 Mb/s handoff. The eight plans assign the 9, 8 and 3 Mb/s groups to P or Q in lexicographic order. |
| 5–6 | scaling.csv, deployments.csv | The 70B series has 14 active GPUs and zero background. The conditional order bound assumes a single surviving first intermediate site. Report medians of three successful Greedy or SOJD trials and single timings for other methods. The ten-site exhaustive search was uncertified at 400 s and manually stopped at 435.2415011 s. The 11–12 site baseline attempts had 60 s limits. Blank completed times indicate censored trials. |
| 7 | medians.csv, deployments.csv | Nine paired snapshots for each split of the 396.8 Mb/s total ingress background. Both ingress capacities are 496 Mb/s. The order in a split is ATLAng→E followed by NYCMng→E. |
| 8 | medians.csv, deployments.csv | Nine snapshots for each of five background levels. The historical source prefix FIG7_GREEDY refers to this submitted figure. |
| 9 | deployments.csv | A and B preserve the original Capacity-first compute assignments under SOJD. The SOJD witness proves attainability by Routing only and Fixed split through nesting of the feasible sets. These are not additional timed solves. C and D have separately archived restricted solutions. |
| 10 | medians.csv, deployments.csv | Three topologies, two models and three seeds per pair. Control and treatment respectively denote balanced and concentrated backgrounds, wide and narrow alternate ingress, or bypass available and shared bottleneck. In the last comparison the bypass is the control. |
| 11 | replays.csv, ingress_bins.csv, deployments.csv | The suffix bgXX denotes percent background on a 200 Mb/s forward access edge. Multiply XX by two for Mb/s. The 300 Mb/s alternate ingress and backbone remain unchanged. The displayed utilization series uses bg60. |
| 12 | replays.csv, ingress_bins.csv | Fixed bg60 plans from Figure 11. Each earlyXXX suffix denotes Mb/s for the first 30 s. The later background is 120 Mb/s. The plotted utilization series uses early180. |
| 70B replay | replays.csv, deployments.csv | The strict capacity floor is labeled sojd. Abilene D access is 50 or 10,000 Mb/s. The third case has four regions. Both the placements and time horizon differ from the 30B study. |

In deployments.csv, GPU identifiers are followed by layer counts in execution order. Path indices are one-based for each directed site pair in the frozen menu. Each group's final index is for feedback. All percentages are in percentage units. The estimated rates are requests/min. The traffic column is in Mbit·hop/s. The archived operating point can be overloaded even when a smaller estimated rate is feasible. The five-second bins give mean total load across the four clips on pop-E→E.

The compressed JSON stores plans by figure, case and method. Every case includes the specification, GPU inventory, directed links, candidates, request groups, and reference rate. Use the following code to read a plan.

~~~python
import gzip, json
with gzip.open("legacy_evidence/records.json.gz", "rt", encoding="utf8") as stream:
    data = json.load(stream)
case = data["plans"]["9"]["B"]
witness = case["plans"]["sojd"]["witness"]
~~~

The records use decimal bits/s and integer nanoseconds. Rationals are numerator/denominator objects or fraction strings. The 5–6 menus use source and destination keys. Other menus use src and dst. The profiles use the Helix timing data pinned at commit 8639497a4aaf1eb3b7594614cb0bbd376c1342b3. The 35 entries in sources.csv identify the historical input records and their digests. The optional extract.py is for archive custodians with the original evidence and experiments directories, in that order, and the sibling data directory. Reproduction from the distributed records needs no private archive.

## Optional timestamp verification

Use the [Azure 2024 Code week CSV](https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_code_1week.csv) in its original byte encoding, subject to Microsoft's dataset terms. The script reads only the four inclusive byte ranges specified in ranges.csv. It also accepts a directory containing code_01.bin through code_04.bin with those exact bytes. It checks the four range hashes. The full-asset digest is upstream metadata. The script makes no network requests.

~~~sh
python -B legacy_evidence/replay.py AzureLLMInferenceTrace_code_1week.csv --inputs-only
python -B legacy_evidence/replay.py AzureLLMInferenceTrace_code_1week.csv
~~~

Full verification additionally uses Node.js, src/replay.cjs and src/dynamic.py from the parent package. Select a subset using `--figure 11`, `--figure 12` or `--figure 70B`. The test skips the first partial line of each byte range. It takes the first 128 complete rows with positive prompt and output lengths summing to at most 1,536. The four 30B clips retain relative arrival times and use a 60 s cutoff. The 70B arrivals are floored after multiplying by 102,864,491,449 ns and dividing by the clip's source window in nanoseconds. That source window extends to an eligible later arrival beyond the last selected timestamp. The 70B cutoff is 102,864,491,449 ns.

For each clip, requests enter round-robin groups, use four slots per group, and drain fully. The cutoff is exclusive. TTFT is pooled across all four clips and P95 uses rank 487 of 512. Timing hashes encode ordered triples of admission, first output and final output in compact JSON. Verification against the archived range bytes matched all 144 clip runs and all 55,296 event timestamps. The 18,432 replay records repeatedly reuse the same four sets of requests. This is an implementation regression check on simulated traffic.
