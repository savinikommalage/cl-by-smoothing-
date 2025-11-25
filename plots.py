import matplotlib.pyplot as plt


def plot_curves(baseline_stats, cbs_stats, save_path: str):
    """
    Plot test accuracy vs epoch for baseline and CBS.
    """
    epochs = range(1, len(baseline_stats["test_acc"]) + 1)

    plt.figure()
    plt.plot(epochs, baseline_stats["test_acc"], label="Baseline", linewidth=2)
    plt.plot(epochs, cbs_stats["test_acc"], label="CBS", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Test Accuracy (%)")
    plt.title("Baseline vs CBS on CIFAR-10")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
