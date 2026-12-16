# SOJD

Site-Order Joint Deployment for distributed LLM inference across heterogeneous GPU sites.

[**Download the reproducibility package**](https://github.com/HaochenLv/SOJD/raw/refs/heads/main/SOJD_Reproducibility.zip)

Extract the archive and run the offline checks in the `SOJD` folder with Python 3.12. No GPU or trace download is required.

```sh
python -B verify_records.py
```

| Experiment | Paper | Code |
|---|---|---|
| Planning time under background traffic | §5.4, Table 5 | [Search](src/nonuniform.py) |
| GPU and routing scalability | §5.4, Table 6 | [Solver tests](src/e2.py) |
| Layer partitioning | §5.5, Table 7 | [Ablation](src/e3.py) |
| Effect of the arrival rate | §5.6, Table 8 | [Paired replays](paired_arrivals.py) |
| Varying background traffic | §5.6, Table 9 | [Trace replay](background_replay.py) |
| Comparison with Helix | §5.6, Table 10 | [Simulator and results](E6/README.md) |

The archive includes the configurations, simulation results and instructions for rerunning the experiments.
