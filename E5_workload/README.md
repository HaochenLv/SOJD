# E5 arrival windows

Use `windows.arrivals(win, share)` with integer window indices 0–3 and shares 2, 8 or 100. The return value is a fresh list of integer triples (arrival time in nanoseconds, prompt tokens, output tokens). All times are relative to the **left window boundary**, including any initial idle interval. The sequence depends only on the window and share, so all estimators and plans can consume the same arrivals. The module uses only Python's standard library.

~~~python
import windows
requests = windows.arrivals(0, 2)
assert len(requests) == 67
assert all(0 <= t < 360 * 10**9 and p + o <= 1536 for t, p, o in requests)
~~~

## Source and transformation

The input comes from Microsoft's [Azure LLM Inference Dataset 2024, Code](https://github.com/Azure/AzurePublicDataset/releases/tag/dataset-llm-2024), asset 436400338. The acquisition used this [release CSV](https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_code_1week.csv) with headers `Range: bytes=0-2097151` and `Accept-Encoding: identity`. The archived response was HTTP 206 with `Content-Range: bytes 0-2097151/691989454`. The 2 MiB prefix has SHA-256 digest `87a8c4727b1d9866ffcb500a89dff3ee8cbfa61e00a9ad8c3bd621cbd57a6795`. Only that prefix was independently verified. The complete file digest in `provenance.json` comes from the archived source metadata.

1. Drop the truncated final physical line of the prefix. It contains 50,900 complete data records after the header. Anchor time at the **first unfiltered record**, 2024-05-10 00:00:00.009930 UTC. Use four consecutive half-open 360 s windows starting at that instant. Physical lines 2–33,617 lie in these windows. Line 1 is the header.
2. Retain only positive prompt and output lengths with sum at most 1,536 tokens. Keep both lengths and the original arrival time in each window. Source order resolves ties. Of the 33,616 original requests in the 24 minutes, 13,812 qualify. The derived file `eligible.csv` records window, original physical line, time relative to that window in ns and token lengths.
3. Encode `SOJD-E5:` followed by the base-10 physical line number in ASCII. Interpret its SHA-256 digest as an unsigned big-endian integer. Retain a request if that integer modulo 100 is strictly below the share. There is no time rescaling, replacement or second draw. The three samples in a window are nested. Actual retained fractions vary across windows.

## Reproduction and checks

Run from this directory using Python 3.12.10. The script generates the filtered input locally. No request data are bundled. To rebuild from a local original CSV or the saved binary prefix and independently validate all 12 streams, run

~~~sh
python -B rebuild.py --source code_prefix_2MiB.bin
python -B audit_windows.py --source code_prefix_2MiB.bin
~~~

To obtain and verify the prefix directly from the release, then regenerate the summaries from the derivative, run

~~~sh
python -B rebuild.py --download
python -B audit_windows.py
~~~

The downloader requires a matching partial-content response and reads at most 2 MiB. The local source check independently parses source times and validates every retained source line and timestamp. Each stream digest in `window_stats.csv` uses LF-terminated, comma-separated ASCII integers without a header. The records digest includes the physical line as its first field. The triples digest uses only (arrival_ns, prompt_tokens, output_tokens).

## Workload summary

| Target share | W0 requests | W1 | W2 | W3 | Pooled requests/min | Window rates, requests/min | Interarrival CV |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2% | 67 | 62 | 79 | 60 | 11.17 | 10.00–13.17 | 0.906–1.253 |
| 8% | 274 | 242 | 298 | 250 | 44.33 | 40.33–49.67 | 1.001–1.135 |
| 100% | 3,762 | 3,316 | 3,607 | 3,127 | 575.50 | 521.17–627.00 | 1.039–1.070 |

Each rate divides the count by the entire six minutes. The interarrival coefficient of variation (CV) divides the population standard deviation of successive within-window gaps by their mean. The CSV also reports the population CV and variance-to-mean ratio of request counts in aligned 1 s, 10 s and 60 s bins, including empty bins. It includes the first and last arrival offsets and mean token lengths.

The four adjacent windows describe one short portion of a single Code trace. The 2% and 8% streams model hypothetical traffic shares. The full stream is the context-filtered subset. The windows and nested samples do not establish independent replication across days or services. In particular, 60–79 requests per low-share window leave few observations in the upper tail. Preserve the window identities when reporting results.
