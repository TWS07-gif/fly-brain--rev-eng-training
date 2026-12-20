# Fly-derived tactile sample efficiency study

This exploratory study compares connectivity-derived initialisation against controls on synthetic slip forecasting. It includes the previous 96-neuron pilot adapted for CUDA. The sample-efficiency study uses a differentiable recurrent network built from the selected fly connectivity. It is not a spiking simulation or the complete fly brain.

## Run on Windows with an RTX 2060

Install Git, Python 3.12 and a recent NVIDIA driver. Open PowerShell at this folder.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install a CUDA-enabled PyTorch build using the current command for Windows and pip at https://pytorch.org/get-started/locally/ . Then install the remaining packages.

```powershell
python -m pip install numpy pandas pyarrow
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
python study.py --device cuda --sizes 25 100 --seeds 1 --epochs 2 --output smoke-output
python study.py --device cuda --output study-output
```

Use `--device cpu` to force CPU, or `--device auto` (default) to select CUDA when present. Every output directory must be new or empty. Training saves results.csv after each run and config.json on completion. Training can take time. GPU speed has not been measured. The 2060 has not been tested here. Do not interpret the two-epoch smoke run as evidence.

## Experiment

Sizes 25, 100, 500 and 1,440 are nested subsets of identical trials for each seed. Five model seeds share one generated dataset. Validation selects checkpoints. Six test friction/stiffness pairs are the same as the previous pilot, but trials are generated from different seeds. The conditions were previously inspected, so results are exploratory. Conditions are not independent samples for firm statistical inference. No real object, active grip control or hardware energy measurement is included.

The 96-node connectivity is the graph extracted from Eon's published model at commit `72b04ce1436cd2a6d864bfac7d278e3a168a6d4a`. It contains 64 sensory nodes, 32 downstream nodes and 1,217 signed edges. Signed synapse counts, normalised per target, provide an initialisation; these are not measured biological synaptic strengths. Eight sensor values enter through a trainable linear mapping, and eight recurrent tanh steps produce a state for classification. The input mapping is learned and has no established biological correspondence.

The study compares frozen biological weights, trainable biological weights, the same mask with random weights, globally shuffled graph and weights, MLP, GRU and Transformer. The shuffle preserves the global edge count and values but not node degrees. The reported parameter count includes masked-out dense entries. The number of trainable nonzero recurrent connections is 1,217. Baselines have different capacities and parameter counts, so interpret comparison with care. All models use the same subsets, optimiser, epochs, validation set and input normalisation fitted only to the training subset. Pooled and per-condition AUROC, accuracy, checkpoint epoch and time are saved. A single seed does not measure experimental uncertainty.

## Run the original spiking pilot

From this folder, clone the upstream repository into the pilot folder and use the pinned commit. This requires about 200 MB. `graph.npz` is included in the downloadable bundle, or generate it with `circuit.py`. In this GitHub version, run `circuit.py` to create that file before encoding.

```powershell
cd pilot
git clone https://github.com/eonsystemspbc/fly-brain.git upstream
git -C upstream checkout 72b04ce1436cd2a6d864bfac7d278e3a168a6d4a
python circuit.py
python encode.py
python fit.py
python verify.py
```

These scripts automatically select CUDA. Run them in the `pilot` directory. CUDA uses different random draws and numerical operations, so saved scores will differ from the original CPU run. `verify.py` checks the current run's predictions and metrics. Training is small enough that CPU may be faster. On memory exhaustion, lower the 192-trial split in encode.py and reduce the training batch size in fit.py.

## Attribution

Derived connectivity and the original spiking simulator come from https://github.com/eonsystemspbc/fly-brain and Shiu et al.'s model. See the upstream repository for provenance and licensing, including the separate MIT licence in its paper-phil-drosophila directory. This package includes the upstream GPL-2.0 licence. The simulator is a spring-and-friction approximation, not a physical measurement.
