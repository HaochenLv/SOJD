# SOJD · Site-Order Joint Deployment

Reproducibility materials for *Capacity-Preserving Placement and Routing of Large Language Model Inference Pipelines across GPU Sites*.

[**Download the complete experiment package**](https://github.com/HaochenLv/SOJD/raw/refs/heads/main/SOJD_Reproducibility.zip)

The archive contains the planner, workload and benchmark construction, simulator, recorded trials, configuration files and independent checks. The experiments run on CPUs. Serving measurements come from simulation. The code visible on this page is provided for inspection. Use the full archive for reproduction, including recorded inputs and results.

## Verify the download

The SHA-256 digest of `SOJD_Reproducibility.zip` is

```text
128017f016b1ec5db09caa5f9bbec87d646b7b4f1aa14d301c189fbc28596a92
```

Extract the archive and enter the `SOJD` folder. Use Python 3.12 with assertions enabled. The first command checks the file manifest and recorded results offline, using only the Python standard library.

```sh
python -B verify_records.py
python -m pip install -r requirements.txt
python -I -B smoke.py
python -I -B smoke_plan.py
```

See the README inside the archive for all validation commands. The [planning guide](PLANNING.md), [replay guide](REPLAY.md) and [Helix guide](E6/README.md) specify additional software and data requirements. For full trace replay, obtain Microsoft traces and the original Helix resources from the upstream providers as described in those guides. Their respective licenses apply.

## Experiment guide

| Study | Question | Implementation |
|---|---|---|
| E1 | How does background traffic affect search time at 7–12 sites? | [Bounded search](src/nonuniform.py) and [runner](src/run.py) |
| E2 | How do inventory, request groups and path counts affect solver effort? | [Parameter sweep](src/e2.py) |
| E3 | When does changing the layer partition help? | [Heterogeneous instances](src/e3.py) |
| E4 | How close is simulated throughput to the rate estimate? | [Load sweep](src/e4.py) and [event simulation](src/replay.cjs) |
| E5 | How do trace duration and forecast error affect completions? | [Planning](src/e5plan.py) and [replay](src/e5.py) |
| E6 | How do a single chain and the published Helix layout perform in the official simulator? | [Protocol](E6/README.md) and [runner](E6/reproduce.py) |

The public archive contains derived measurements and trace reconstruction instructions. It excludes third-party raw request traces and third-party simulator source code.
