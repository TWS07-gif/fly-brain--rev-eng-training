# Fly Test | Bio-inspired grip recovery

I wanted to test whether a small circuit taken from a fruit-fly connectome gives a learning system a head start on a specific task: noticing an object slip and recovering its grip. **The experiment did not establish that the fly-derived model learned to recover with less data.** I’m leaving the negative result here because the controls and the difference between predicting slip and recovering from it were the useful parts.

> **Result:** no demonstrated low-data advantage over conventional recurrent models in this simulation. A useful negative result, with reproducible controls and recorded CUDA results.

[Experiment](experiments/tactile/closed-loop/README.md) · [Protocol](experiments/tactile/closed-loop/protocol.txt) · [Raw summary](experiments/tactile/closed-loop/results/summary.csv) · [Upstream model](UPSTREAM.md)

![Comparison of mean fast recovery for three controllers. The GRU leads at the two smallest training sizes; uncertainty intervals include zero for pairwise differences.](experiments/tactile/closed-loop/results/fast-recovery.svg)

## What I did

1. **Spiking pilot.** I used a 96-neuron subgraph from the upstream model as a first pass at predicting slip from simulated sensor signals. [Pilot setup and replay instructions](experiments/tactile/README.md#run-the-original-spiking-pilot)
2. **Slip forecasting.** I set up a separate comparison of fly-derived weights, random weights on the same wiring, shuffled wiring and standard neural networks. This asks whether the model can predict slip from sensor history; it does not ask it to control the grip. [Study and reproduction instructions](experiments/tactile/README.md)
3. **Closed-loop grip control.** I compared a fly-initialised model, a GRU (a standard recurrent network), and a same-wiring random-weight control. The controller could loosen, hold or tighten its grip, then see the effect of its action. The saved run records an RTX 2060 and CUDA 12.6: three model types × four training-set sizes × ten seeds = **120 fits**, each evaluated with one- and three-step planning. This is a separate run from the 140-fit forecasting protocol. [Closed-loop methods](experiments/tactile/closed-loop/README.md) · [Run configuration](experiments/tactile/closed-loop/results/config.json)

## What I learned

**Fast recovery in simulation, using three-step planning**:

| Training histories | Fly-derived weights | GRU | Random weights, same wiring |
| ---: | ---: | ---: | ---: |
| 25 | 49.9% | 63.8% | 48.6% |
| 100 | 65.8% | 70.4% | 63.8% |
| 500 | 75.7% | 71.9% | 74.4% |
| 1,440 | 76.2% | 71.4% | 75.1% |

- **A better average isn’t enough.** At the smallest two training sizes the GRU had higher mean fast recovery. The fly model edged ahead at the larger sizes, but the paired intervals included zero against both controls at every size. No model met the preset target of **at least 90% fast recovery and at most 2% damage**.
- **How the object is held matters, not just whether it drops.** At 100 histories the fly model held more objects intact than the GRU (84.6% vs 78.9%), but fewer episodes met the fast-recovery definition, and it caused damage in 3.0% of episodes vs 2.8%. Those metrics tell different stories.
- **Planning further ahead didn’t automatically help.** At 100 histories, fast recovery fell for all three models when I switched from one-step to three-step planning on the same fitted models. One possibility is that prediction errors accumulated during the rollout; the experiment doesn’t establish the cause.

[Interactive report](experiments/tactile/closed-loop/results/report.html) · [Summary CSV](experiments/tactile/closed-loop/results/summary.csv) · [Paired differences](experiments/tactile/closed-loop/results/differences.csv) · [Prespecified protocol](experiments/tactile/closed-loop/protocol.txt)

## What I’m still unsure about

- **Was it the wiring, the starting weights or the way I mapped the inputs?** The same-wiring control tests the contribution of the initial weight values. It does not tell me how much the wiring itself helped. A random graph matched for each node’s connections would be a stronger follow-up control.
- **Why did the longer planner hurt?** I didn’t isolate prediction error from the planner’s assumptions about how the object would move. Comparing predicted and actual trajectories at each step could help separate them.
- **Would any result carry over to a physical gripper?** The physics was one-dimensional, and the disturbance families had already been inspected in earlier work. The study doesn’t establish transfer to new objects, real sensors or hardware. The subgraph came from published fly connectivity, but the fitted weights aren’t measurements of a fly’s synapses, and the simulated inputs aren’t established equivalents of fly sensory signals.

## Upstream model and benchmarks

My tactile experiments live in [`experiments/tactile`](experiments/tactile). The whole-brain emulator and [full benchmark documentation](UPSTREAM.md) come from [Eon’s upstream fly-brain repository](https://github.com/eonsystemspbc/fly-brain), based on Shiu et al. They are not results of this gripper study.


[Full upstream documentation and license information](UPSTREAM.md) · [Repository license](LICENSE)
