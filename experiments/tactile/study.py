"""Small-data experiment with connectome-derived recurrent weights."""
import argparse, base64, csv, io, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from simulate import simulate, train, val, test

torch.set_num_threads(2)
MODES = ['bio_frozen', 'bio_train', 'bio_random', 'shuffle', 'mlp', 'gru', 'transformer']

class Circuit(nn.Module):
    def __init__(self, mode, graph, seed):
        super().__init__()
        w = torch.tensor(graph, dtype=torch.float32)
        if mode == 'shuffle':
            generator = torch.Generator().manual_seed(seed + 918)
            w = w.flatten()[torch.randperm(w.numel(), generator=generator)].reshape(w.shape)
        self.register_buffer('mask', (w != 0).float())
        # The graph contains signed synapse counts, not measured strengths.
        w = w / w.abs().sum(dim=1, keepdim=True).clamp_min(1)
        if mode == 'bio_random':
            w = torch.randn(w.shape, generator=torch.Generator().manual_seed(seed + 7200)) * self.mask
            # Match the L2 norm of each biological row without changing the other layers' RNG.
            target = torch.tensor(graph, dtype=w.dtype)
            target /= target.abs().sum(1, keepdim=True).clamp_min(1)
            w *= target.norm(dim=1, keepdim=True) / w.norm(dim=1, keepdim=True).clamp_min(1e-9)
        self.weight = nn.Parameter(w, requires_grad=mode != 'bio_frozen')
        self.input = nn.Linear(8, 64)
        self.head = nn.Linear(96, 1)

    def forward(self, x):
        state = x.new_zeros((x.size(0), 96))
        weight = self.weight * self.mask
        for frame in x.unbind(1):
            drive = torch.cat((self.input(frame), state.new_zeros((x.size(0), 32))), dim=1)
            state = torch.tanh(drive + torch.nn.functional.linear(state, weight))
        return self.head(state).squeeze(-1)

class Baseline(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        if mode == 'gru':
            self.net = nn.GRU(8, 32, batch_first=True)
            self.head = nn.Linear(32, 1)
        elif mode == 'transformer':
            self.proj = nn.Linear(8, 16)
            self.pos = nn.Parameter(torch.randn(1, 8, 16) * .1)
            self.net = nn.TransformerEncoderLayer(16, 4, 80, dropout=0, batch_first=True)
            self.head = nn.Linear(16, 1)
        else:
            self.net = nn.Sequential(nn.Flatten(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
    def forward(self, x):
        if self.mode == 'gru': return self.head(self.net(x)[0][:, -1]).squeeze(-1)
        if self.mode == 'transformer': return self.head(self.net(self.proj(x)+self.pos)[:, -1]).squeeze(-1)
        return self.net(x).squeeze(-1)

def auc(y, score):
    positive, negative = score[y == 1], score[y == 0]
    if not len(positive) or not len(negative): return float('nan')
    dif = positive[:, None] - negative[None, :]
    return float(((dif > 0).float() + .5 * (dif == 0).float()).mean())

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--sizes', type=int, nargs='+', default=[25, 100, 500, 1440])
    p.add_argument('--seeds', type=int, default=5)
    p.add_argument('--epochs', type=int, default=80)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--output', default='study-output')
    args = p.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available(): p.error('CUDA requested but unavailable')
    device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available() else ('cpu' if args.device == 'auto' else args.device))
    if min(args.sizes) < 2 or max(args.sizes) > 1440 or args.seeds < 1 or args.epochs < 1 or args.batch_size < 1: p.error('Invalid study size or run settings')
    out = Path(args.output)
    if out.exists() and any(out.iterdir()): p.error('Output directory is not empty; select a new --output')
    out.mkdir(parents=True, exist_ok=True)
    graph = np.load(io.BytesIO(base64.b64decode(Path(__file__).with_name('graph.b64').read_text())))['W']
    # Fresh generator seeds, disjoint from the initial pilot. The held-out
    # friction/stiffness pairs remain as in the prior pilot, so this is not a blind benchmark.
    parts = [simulate(*v, 160 if i < 9 else 192, 30000+i) for i,v in enumerate(train+val+test)]
    x, y = [torch.tensor(np.concatenate(v), dtype=torch.float32, device=device) for v in zip(*parts)]
    x, y = x[:2976], y[:2976]
    rows = []
    name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("Device", device, name, flush=True)
    if len(set(args.sizes)) != len(args.sizes):
        p.error("Use distinct sizes")
    for seed in range(args.seeds):
        indices = np.random.default_rng(seed+1000).permutation(1440)
        for size in args.sizes:
            idx = torch.tensor(indices[:size], dtype=torch.long, device=device)
            # Normalisation is fitted only on this training subset.
            mean = x[idx].mean((0,1),keepdim=True)
            std = x[idx].std((0,1),keepdim=True).clamp_min(.01)
            xs = (x - mean) / std
            for mode in MODES:
                torch.manual_seed(seed + 9000)
                model = (Circuit(mode, graph, seed) if mode.startswith('bio') or mode == 'shuffle' else Baseline(mode)).to(device)
                opt = torch.optim.AdamW(filter(lambda t: t.requires_grad, model.parameters()), lr=.003)
                generator = torch.Generator().manual_seed(seed + 2500)
                best, best_epoch, state = float('inf'), 0, None
                start = time.perf_counter()
                for epoch in range(args.epochs):
                    model.train()
                    for batch in torch.randperm(size, generator=generator).split(args.batch_size):
                        ids = idx[batch.to(device)]
                        opt.zero_grad(set_to_none=True)
                        loss = nn.functional.binary_cross_entropy_with_logits(model(xs[ids]), y[ids])
                        loss.backward()
                        opt.step()
                    model.eval()
                    with torch.no_grad():
                        v = nn.functional.binary_cross_entropy_with_logits(model(xs[1440:1824]), y[1440:1824]).item()
                    if v < best:
                        best, best_epoch = v, epoch+1
                        state = {k: t.detach().cpu().clone() for k,t in model.state_dict().items()}
                model.load_state_dict(state)
                model.eval()
                with torch.no_grad():
                    score = model(xs[1824:]).sigmoid().cpu()
                truth = y[1824:].cpu()
                per = [auc(a,b) for a,b in zip(truth.split(192), score.split(192))]
                row = dict(seed=seed, size=size, model=mode, parameters=sum(t.numel() for t in model.parameters() if t.requires_grad), best_epoch=best_epoch, val_loss=best, auroc=auc(truth,score), macro_auroc=float(np.mean(per)), accuracy=float(((score>=.5)==truth).float().mean()), seconds=round(time.perf_counter()-start,2))
                row.update({f'condition_{i+1}':v for i,v in enumerate(per)})
                if isinstance(model, Circuit) and model.weight.requires_grad:
                    row['parameters'] -= int((model.mask == 0).sum())
                rows.append(row)
                print(f"{len(rows)}/{args.seeds*len(args.sizes)*len(MODES)}  {mode}  n={size}  seed={seed}  macro AUROC {row['macro_auroc']:.3f}", flush=True)
                with (out/'results.csv').open('w', newline='') as f:
                    writer=csv.DictWriter(f, fieldnames=list(row)); writer.writeheader(); writer.writerows(rows)
    (out/'config.json').write_text(json.dumps({**vars(args), 'hardware':name, 'device_used':str(device), 'torch':torch.__version__, 'cuda':torch.version.cuda, 'conditions':test, 'dataset_seed':30000}, indent=2))

    from report import generate
    generate(out)

if __name__ == '__main__': main()
