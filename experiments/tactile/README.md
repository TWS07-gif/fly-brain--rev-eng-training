# Fly-derived tactile sample efficiency study

This exploratory study compares connectivity-derived initialisation against controls on synthetic slip forecasting. It includes the previous 96-neuron pilot adapted for CUDA. The sample-efficiency study uses a differentiable recurrent network built from the selected fly connectivity. It is not a spiking simulation or the complete fly brain.

## Run on Windows with an RTX 2060

Install Git, 64-bit Python 3.12 and a recent NVIDIA driver. In PowerShell run these commands from a parent directory. Use a fresh clone or switch your existing checkout to updated main.

```powershell
nvidia-smi
git clone https://github.com/TWS07-gif/fly-brain--rev-eng-training.git
cd fly-brain--rev-eng-training/experiments/tactile
py -3.12 -m venv .venv
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $py -m pip install --upgrade pip
& $py -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126
& $py -m pip install numpy pandas pyarrow
& $py -c "import torch; print(torch.__version__,torch.version.cuda); print(torch.cuda.get_device_name(0)); print(torch.ones(1,device='cuda').item())"
```

Expect the GPU name and 1.0. If the driver check fails, update the NVIDIA driver and restart. For a new terminal, return to experiments/tactile and repeat the $py assignment. These commands avoid PowerShell activation scripts.

```powershell
& $py study.py --device cuda --sizes 25 100 --seeds 1 --epochs 2 --output smoke-output
Start-Process .\smoke-output\report.html
& $py study.py --device cuda --output study-output
Start-Process .\study-output\report.html
```

The short check runs 14 fits. The full study runs 140. Use a new output folder on each run. If VRAM is exhausted close other GPU applications and try --batch-size 32 with a fresh folder. Keep batch size consistent across comparisons. CPU validation ran on macOS. Windows and CUDA still require hardware verification.

## Reading the report

Toggle the curves to compare bio_train with bio_random first. Both have the same sparse mask, initial input and readout layers, and incoming weight norms. Only recurrent initial values differ. Positive paired differences favour the fly weights. Look for a consistent gain at small sizes and compare the number of examples needed to reach a fixed target such as 0.85 mean AUROC. Report the first tested size that meets the target or mark it unreached. A model that also beats shuffle and strong baselines is a better candidate for follow-up. Check results.csv for individual conditions and seeds. Summary.csv contains means. Config.json records device and settings. Regenerate the page with `& $py report.py study-output`.

## Experiment

Sizes 25, 100, 500 and 1,440 are nested subsets of identical trials for each seed. Five model seeds share one generated dataset. Validation selects checkpoints. Six test friction/stiffness pairs are the same as the previous pilot, but trials are generated from different seeds. The conditions were previously inspected, so results are exploratory. Conditions are not independent samples for firm statistical inference. No real object, active grip control or hardware energy measurement is included.

The 96-node connectivity is the graph extracted from Eon's published model at commit `72b04ce1436cd2a6d864bfac7d278e3a168a6d4a`. It contains 64 sensory nodes, 32 downstream nodes and 1,217 signed edges. Signed synapse counts, normalised per target, provide an initialisation; these are not measured biological synaptic strengths. Eight sensor values enter through a trainable linear mapping, and eight recurrent tanh steps produce a state for classification. The input mapping is learned and has no established biological correspondence.

The study compares frozen biological weights, trainable biological weights, the same mask with random weights, globally shuffled graph and weights, MLP, GRU and Transformer. The shuffle preserves the global edge count and values but not node degrees. Parameter counts exclude masked entries. Each trainable sparse model has 1,217 recurrent edges. Baselines have different capacities and parameter counts, so interpret comparison with care. All models use the same subsets, optimiser, epochs, validation set and input normalisation fitted only to the training subset. Pooled and per-condition AUROC, accuracy, checkpoint epoch and time are saved. A single seed does not measure experimental uncertainty.

## Run the original spiking pilot

Optional. Use the same terminal and repository checkout to generate an animated replay of the original pilot. This uses the repository's own code and connectivity files. Each rerun replaces the pilot outputs.

```powershell
cd pilot
& $py circuit.py
& $py encode.py
& $py fit.py
& $py verify.py
& $py replay.py
Start-Process .\Slip-replay.html
cd ..
```

These scripts automatically select CUDA. Run them in the `pilot` directory. CUDA uses different random draws and numerical operations, so saved scores will differ from the original CPU run. `verify.py` checks the current run's predictions and metrics. Training is small enough that CPU may be faster. On memory exhaustion, lower the 192-trial split in encode.py and reduce the training batch size in fit.py.

## Attribution

Derived connectivity and the original spiking simulator come from https://github.com/eonsystemspbc/fly-brain and Shiu et al.'s model. See the upstream repository for provenance and licensing, including the separate MIT licence in its paper-phil-drosophila directory. This package includes the upstream GPL-2.0 licence. The simulator is a spring-and-friction approximation, not a physical measurement.

## Closed-loop virtual gripper

The [closed-loop study](closed-loop/README.md) extends the tactile model to choose grip actions and compares one-step and three-step planning against a GRU and same-mask random control. It found no established advantage in fast recovery with less training. Its saved results and limitations are documented alongside the code.
