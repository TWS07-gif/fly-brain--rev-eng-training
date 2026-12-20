# Closed-loop gripper study

This exploratory simulation tests whether fly-derived initialization helps a virtual gripper recover from unfamiliar conditions with less training than a GRU. It uses one-dimensional simulated physics, not a physical robot or recorded fly behavior.

The GPU experiment trained 120 models with 10 seeds and 25, 100, 500 or 1,440 training histories. Each history has three action outcomes. At each decision the controller considers ease, hold, or tighten. The three-step planner evaluates 27 sequences, executes the first action and replans. The models predict a single step and the planner feeds predictions back into later steps.

Fast recovery means simulated sliding speed is at or below 0.012 from the fifth decision after a disturbance through the end of the 24-step episode, with no drop or damage. The measure includes objects that never slide. These steps do not measure real-world time.

| Training histories | Fly fast recovery | GRU fast recovery | Random same-mask control |
|---:|---:|---:|---:|
| 25 | 49.9% | 63.8% | 48.6% |
| 100 | 65.8% | 70.4% | 63.8% |
| 500 | 75.7% | 71.9% | 74.4% |
| 1,440 | 76.2% | 71.4% | 75.1% |

Neither model reached the prespecified target of 90% fast recovery and at most 2% damage. Paired seed bootstrap intervals for fly minus GRU fast recovery included zero at each size. At 100 histories, intact holds were 84.6% for fly and 78.9% for GRU, while damage was 3.0% and 2.8% respectively. Fast recovery across all three unfamiliar conditions decreased when switching from one-step to three-step planning at 100 histories. Repeated prediction error is a possible explanation, not a tested cause.

Ten seeds vary training data and model initialization. They use synthetic conditions that had been inspected in the preceding study. Scores average friction shifts, sudden pulls and soft-object conditions equally. They do not establish performance on real robots, novel sensors or unseen physical environments. The same-mask random control helps distinguish the effect of initial weight values from shared wiring.

Open [the interactive report](results/report.html) for condition breakdowns and definitions. [The protocol](protocol.txt) defines the target and measures.

## Reproduce on Windows

From this directory, with the Python 3.12 CUDA environment described in the parent README, run:

```powershell
$py = (Resolve-Path ..\.venv\Scripts\python.exe).Path
& $py run.py --smoke
& $py run.py
```

The script requires an RTX 2060 and CUDA and refuses to overwrite the existing results directory. Rename the saved results directory before rerunning. Each seed file has 24,576 rows. The config and saved seed files are in [results](results/). Three-step rollout estimates future shear using the latest observed shear-to-force ratio and assumes constant load. No future disturbance is given to the model.
