import os
import argparse
import torch

from models import create_resnet18
from data import create_cifar10_loaders
from train import train_model
from cbs import attach_cbs_hooks, SigmaScheduler
from plots import plot_curves


def main():
    parser = argparse.ArgumentParser(description="Baseline vs CBS on CIFAR-10")
    parser.add_argument("--data_dir", type=str, default="./data", help="Path to CIFAR-10 data")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--std", type=float, default=1.0, help="Initial sigma for CBS")
    parser.add_argument("--std_factor", type=float, default=0.9, help="Multiplicative sigma decay")
    parser.add_argument("--decay_every", type=int, default=5, help="Epochs between sigma decays")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out_dir", type=str, default="outputs")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Using device: {args.device}")

    # 1) Data
    train_loader, test_loader = create_cifar10_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size
    )

    # 2) Baseline model (no smoothing)
    print("\n=== Training BASELINE model ===")
    baseline_model = create_resnet18(num_classes=10).to(args.device)
    baseline_stats = train_model(
        model=baseline_model,
        train_loader=train_loader,
        test_loader=test_loader,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        device=args.device,
        run_name="baseline",
        out_dir=args.out_dir,
        sigma_scheduler=None  # no CBS
    )

    # 3) CBS model (with Gaussian smoothing curriculum)
    print("\n=== Training CBS model ===")
    cbs_model = create_resnet18(num_classes=10).to(args.device)

    # Attach CBS hooks
    sigma_scheduler = SigmaScheduler(
        initial_sigma=args.std,
        std_factor=args.std_factor,
        decay_every=args.decay_every
    )
    smoother, handles = attach_cbs_hooks(cbs_model, initial_sigma=args.std)

    cbs_stats = train_model(
        model=cbs_model,
        train_loader=train_loader,
        test_loader=test_loader,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        device=args.device,
        run_name="cbs",
        out_dir=args.out_dir,
        sigma_scheduler=(sigma_scheduler, smoother)
    )

    # Clean up hooks
    for h in handles:
        h.remove()

    # 4) Plot comparison
    plot_path = os.path.join(args.out_dir, "baseline_vs_cbs_accuracy.png")
    plot_curves(baseline_stats, cbs_stats, plot_path)

    print("\nTraining complete!")
    print(f"Final baseline test accuracy: {baseline_stats['test_acc'][-1]:.2f}%")
    print(f"Final CBS test accuracy:      {cbs_stats['test_acc'][-1]:.2f}%")
    print(f"Comparison plot saved to: {plot_path}")


if __name__ == "__main__":
    main()
