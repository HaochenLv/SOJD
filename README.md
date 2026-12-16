# SOJD

Site-Order Joint Deployment for distributed LLM inference across heterogeneous GPU sites.

[**Download the complete reproducibility package**](https://github.com/HaochenLv/SOJD/raw/refs/heads/main/SOJD_Reproducibility.zip)

Extract the archive, open the `SOJD` folder and run the offline check with Python 3.12. No GPU is required.

```sh
python -B verify_records.py
```

| Experiment | Paper | Code |
|---|---|---|
| Planning time under background traffic | §5.4 | [Search](src/nonuniform.py) |
| GPU and routing scalability | §5.4 | [Solver tests](src/e2.py) |
| Layer partitioning | §5.5 | [Ablation](src/e3.py) |
| Estimated and simulated throughput | §5.7 | [Load tests](src/e4.py) |
| Background traffic forecast errors | §5.8 | [Trace replay](src/e5.py) |
| Helix comparison | §5.9 | [Simulator](E6/README.md) |

The archive includes configurations, results and instructions for reproducing each experiment.
