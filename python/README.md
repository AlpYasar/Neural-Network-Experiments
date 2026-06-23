# PyTorch CIFAR-10 trainer

GPU (CUDA) training, outside Unity. Two models:

- **`mlp`** — a faithful replica of the Unity network (3072 → 256 → 10, ReLU).
  Use it for an apples-to-apples comparison against the Unity CPU/GPU runs.
- **`cnn`** — a small ConvNet that actually exploits the GPU and reaches
  ~80–85% test accuracy (vs ~46–55% for the MLP).

## Setup

PyTorch with CUDA is already installed in this environment (`torch 2.4.1+cu124`,
RTX 4070). If you ever need to reinstall:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

CIFAR-10 downloads automatically to `python/data/` on first run.

## Usage

Run from inside the `python/` folder:

```bash
# MLP — same architecture as Unity, on the GPU
python train.py --model mlp --epochs 20

# CNN — the real "further" step
python train.py --model cnn --epochs 30

# Evaluate the model you trained in Unity (no training)
python train.py --model mlp --load-unity ../Assets/TestNetwork.json --epochs 0

# Train an MLP and export it back to the Unity JSON format
python train.py --model mlp --epochs 20 --export-unity ../Assets/PyTorchNetwork.json
```

Each epoch prints `train acc | test acc | ms/batch | img/s | lr`, so you can
compare `ms/batch` directly with the Unity Inspector's *Avg Time Per Batch Millis*
(Unity CPU was ~158 ms/batch at batch size 64).

## Notes / caveats

- The MLP uses plain `/255` pixel scaling to match Unity. The CNN adds
  normalization + light augmentation (RandomCrop/Flip) for higher accuracy.
- Hyperparameters mirror the Unity defaults (SGD, momentum 0.9,
  L2 weight-decay = Unity's `regularization`, `lr = lr0 / (1 + decay·epoch)`).
- `--load-unity` assumes the input pixel ordering matches; Unity's own data
  files and torchvision's CIFAR-10 may differ slightly in byte layout, so the
  loaded model's accuracy is a sanity check, not a guarantee of identical numbers.
- The weight layout maps directly: Unity's flat `weights[out*nIn + in]` is the
  same row-major order as PyTorch's `Linear.weight` of shape `[out, in]`.
```
