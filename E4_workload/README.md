# E4 controlled-rate Code workload

This input tests a fixed offered rate while retaining empirical pairs of prompt and output lengths. The original timestamps are discarded. The resulting stream cannot establish robustness to natural arrival bursts or predict interactive service quality.

## Source and attribution

The dual-ingress planning fixture in `../E4_inputs/bg60.json` uses LLaMA-1 30B, ten active cards and Azure Code with a context bound of 1,536 tokens. The source is the [2023 Azure LLM Inference Dataset, Code](https://github.com/Azure/AzurePublicDataset/blob/215becdacba1ce682c7368642ce97d5a332de7a6/AzureLLMInferenceDataset2023.md) from Microsoft, distributed under a [Creative Commons attribution license](https://github.com/Azure/AzurePublicDataset/blob/215becdacba1ce682c7368642ce97d5a332de7a6/LICENSE). Credit Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri, Saeed Maleki and Ricardo Bianchini, “Splitwise: Efficient Generative LLM Inference Using Phase Splitting,” ISCA 2024.

We retained the 4,503 of 8,819 rows with positive lengths P and O satisfying P + O ≤ 1,536. The length-only derivative contains the original line number (the header is line 1), P and O. Repeated length pairs with distinct line numbers remain distinct observations. The released sample has mean P = 636.7735, O = 25.7368, activation length P + O − 1 = 661.5103 and feedback length O − 1 = 24.7368 tokens per request. The original Code planning totals of 2,978,781 activation tokens and 111,390 feedback tokens agree exactly.

## Reproduction

Run in this directory using CPython 3.12.10. Only the standard library is required. To generate the required CSV from an existing download, use

~~~sh
python -B reconstruct.py --source AzureLLMInferenceTrace_code.csv
~~~

Alternatively, run the first command below to fetch the pinned CSV from Azure's public repository. The second command verifies all permutations and arrival windows and regenerates the default summary files.

~~~sh
python -B reconstruct.py --download
python -B audit.py
~~~

The reconstruction script validates the SHA-256 content after CRLF normalization and the exact filtered CSV hash. The archived raw digest reflects the original CRLF file. The audit also checks each work estimate against the separate planning profile when that fixture is available.

~~~python
from arrivals import arrivals
stream = arrivals(rpm=222.90324893142815, rep=0, duration=600)
assert len(stream) == 2230 and stream[0][0] == 0
~~~

## Sampling procedure

The per-request ranking score is the estimated L4 work per layer. We interpolate the LLaMA-1 30B prompt-time profile linearly in P and add (O − 1) × 4.7/4 ms under the planning assumption of a full decode batch of four. The first token comes from prefill. The full population has mean work 44.8625 ms per layer. The score serves only to stratify requests. Actual replay batches can vary. The source profile in the planning fixture is from Helix commit 8639497a4aaf1eb3b7594614cb0bbd376c1342b3.

1. Sort by work, breaking ties by line number. Split the ranked list of N rows at floor(jN/32) for j from 0 to 32. The 32 strata contain 140 or 141 rows each.
2. Create a fresh Python random generator for each seed 0, 1 or 2. Shuffle each stratum in order. In each block, randomly permute all nonempty strata and take the last remaining row from each one. This produces 140 blocks of 32 and one final block of 23, without replacement.
3. Reuse each seed's sequence across rates and deployments. At nominal rate r requests per minute and duration D seconds, request i arrives at floor(i × 60,000,000,000/r) ns, beginning at i = 0. Generate ceil(Dr/60) arrivals in the half-open interval [0,D). The same seed therefore gives nested prefixes of paired lengths, with different pacing. A run beyond 4,503 requests would restart a full permutation with seed rep + 3 × epoch. No default run crosses this threshold.

## Interpreting the audit

The default grid contains 17 compute rates and 11 link rates with three seeds per rate. Each sequence is summarized once over [0,600) and once over [120,600) seconds. These are request arrival cohorts, independent of completions. Source-row hashes encode the sequence of (line,P,O). Triples hashes encode the sequence of (arrival_ns,P,O), using the original run time origin. Both are ASCII comma-separated decimal integers, one LF-terminated row per record with no header. The window summaries give the percentage deviation of each per-request mean from the full filtered population.

| Default input | Requests after warm-up per run | Mean activation deviation | Mean L4 work deviation |
|---|---:|---:|---:|
| Compute, 51 sequences | 178–2,140 | −2.41% to +6.55% | −4.20% to +6.79% |
| Link, 33 sequences | 82–392 | −6.49% to +7.53% | −6.38% to +9.07% |

At exactly the nominal modeled capacity, the three compute sequences have mean work deviations of −2.02%, +2.40% and −1.57% in the measurement interval. The three link sequences have mean activation deviations of −0.62%, +4.34% and +0.25%. Stratification controls the frequency of work quantiles and leaves finite-sample variation within each quantile. Replicates randomize order and composition from one empirical population. They do not represent independent traffic traces.

Additional grid points may be summarized separately, for example with the command below. The extra rates are expressed as fractions of the corresponding modeled capacity.

~~~sh
python -B audit.py --extra-link 0.85 --stem expanded
~~~
