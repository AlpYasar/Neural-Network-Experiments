"""Train a CIFAR-10 classifier on the GPU with PyTorch.

Two models:
  --model mlp : faithful replica of the Unity network (3072->256->10, ReLU).
                Use this to compare directly against the Unity CPU/GPU runs.
  --model cnn : a small ConvNet that actually exploits the GPU (~80-85% acc).

Examples:
    python train.py --model mlp --epochs 20
    python train.py --model cnn --epochs 30
    python train.py --model mlp --load-unity ../Assets/TestNetwork.json --epochs 0   # eval the Unity model
"""
import argparse
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as T

from models import build_model
from unity_bridge import load_unity_json, save_unity_json

# CIFAR-10 channel stats (used for CNN normalization)
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def get_loaders(args):
    if args.model == "cnn":
        # Normalization + light augmentation help the CNN a lot.
        train_tf = T.Compose([
            T.RandomCrop(32, padding=4),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(CIFAR_MEAN, CIFAR_STD),
        ])
        test_tf = T.Compose([T.ToTensor(), T.Normalize(CIFAR_MEAN, CIFAR_STD)])
    else:
        # MLP: plain [0,1] scaling, matching Unity's pixel /255 preprocessing.
        train_tf = test_tf = T.ToTensor()

    train_set = torchvision.datasets.CIFAR10(args.data_dir, train=True, download=True, transform=train_tf)
    test_set = torchvision.datasets.CIFAR10(args.data_dir, train=False, download=True, transform=test_tf)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=True, drop_last=True)
    test_loader = DataLoader(test_set, batch_size=512, shuffle=False,
                             num_workers=args.workers, pin_memory=True)
    return train_loader, test_loader


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        pred = model(x).argmax(1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return 100.0 * correct / total


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    n_batches = 0
    correct = total = 0
    t0 = time.perf_counter()
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()

        correct += (out.argmax(1) == y).sum().item()
        total += y.numel()
        n_batches += 1

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return {
        "train_acc": 100.0 * correct / total,
        "epoch_sec": elapsed,
        "ms_per_batch": 1000.0 * elapsed / max(n_batches, 1),
        "images_per_sec": total / elapsed,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["mlp", "cnn"], default="mlp")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=None, help="default: 0.01 (mlp), 0.1 (cnn)")
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight-decay", type=float, default=None, help="default: 0.1 (mlp), 5e-4 (cnn)")
    p.add_argument("--lr-decay", type=float, default=0.04,
                   help="Unity-style decay: lr = lr0 / (1 + decay*epoch). 0 disables.")
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--load-unity", default=None, help="Load weights from a Unity TestNetwork.json (mlp only)")
    p.add_argument("--save", default=None, help="Save trained model to this path (.pt)")
    p.add_argument("--export-unity", default=None, help="Export trained mlp to Unity JSON at this path")
    args = p.parse_args()

    # Per-model sensible defaults
    if args.lr is None:
        args.lr = 0.01 if args.model == "mlp" else 0.1
    if args.weight_decay is None:
        args.weight_decay = 0.1 if args.model == "mlp" else 5e-4

    device = torch.device(args.device)
    print(f"Device: {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    train_loader, test_loader = get_loaders(args)

    if args.load_unity:
        if args.model != "mlp":
            raise SystemExit("--load-unity only works with --model mlp")
        model, info = load_unity_json(args.load_unity)
        print(f"Loaded Unity model: {info['layer_sizes']} activations={info['activations']}")
    else:
        model = build_model(args.model)
    model = model.to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {args.model}  parameters: {n_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr,
                                momentum=args.momentum, weight_decay=args.weight_decay)
    # Unity learning-rate schedule: lr = lr0 / (1 + decay*epoch)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda epoch: 1.0 / (1.0 + args.lr_decay * epoch))

    if args.epochs == 0:
        acc = evaluate(model, test_loader, device)
        print(f"Test accuracy (no training): {acc:.2f}%")
        return

    best = 0.0
    for epoch in range(args.epochs):
        stats = train_one_epoch(model, train_loader, optimizer, criterion, device)
        scheduler.step()
        test_acc = evaluate(model, test_loader, device)
        best = max(best, test_acc)
        print(f"epoch {epoch + 1:3d}/{args.epochs} | "
              f"train {stats['train_acc']:5.2f}% | test {test_acc:5.2f}% | "
              f"{stats['ms_per_batch']:.2f} ms/batch | "
              f"{stats['images_per_sec']:,.0f} img/s | "
              f"lr {scheduler.get_last_lr()[0]:.5f}")

    print(f"\nBest test accuracy: {best:.2f}%")

    if args.save:
        torch.save(model.state_dict(), args.save)
        print(f"Saved model to {args.save}")
    if args.export_unity:
        if args.model != "mlp":
            raise SystemExit("--export-unity only works with --model mlp")
        save_unity_json(model, args.export_unity)
        print(f"Exported Unity JSON to {args.export_unity}")


if __name__ == "__main__":
    main()
