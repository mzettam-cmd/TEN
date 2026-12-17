
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import yaml

from src.datasets.mnist import get_mnist
from src.models.mlp import MLP
from src.training.trainer import MLPTrainer
from src.utils.seed import set_seed


def one_hot(y, n_classes=10):
    """Convert class labels to one-hot encoding."""

    return torch.nn.functional.one_hot(
        y, n_classes
    ).float()


def test(model, loader, device):
    """Evaluate the model on the test dataset."""

    model.eval()

    total_mse = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for x, y in loader:

            x, y = x.to(device), y.to(device)

            x = x.flatten(1)

            target = one_hot(y, 10)

            pred = model(x)

            total_mse += (
                (pred - target) ** 2
            ).sum().item()

            correct += (
                (pred.argmax(1) == y)
            ).sum().item()

            total += y.numel()

    mse = total_mse / (total * 10)

    acc = correct / total

    return mse, acc


def main():

    # --------------------------------------------------------
    # Configuration
    # --------------------------------------------------------

    with open(
        "configs/baseline_mlp.yaml",
        "r",
        encoding="utf-8",
    ) as f:

        cfg = yaml.safe_load(f)

    set_seed(cfg["seed"])

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --------------------------------------------------------
    # Results directory
    # --------------------------------------------------------

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    log_path = results_dir / "mnist_baseline.log"

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    train_loader, test_loader = get_mnist(
        cfg["batch_size"]
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = MLP(
        784,
        cfg["hidden_dim"],
        10,
    ).to(device)

    # --------------------------------------------------------
    # Loss and optimizer
    # --------------------------------------------------------

    criterion = torch.nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg["learning_rate"],
    )

    trainer = MLPTrainer(
        model,
        optimizer,
        criterion,
        device,
    )

    # --------------------------------------------------------
    # Training information
    # --------------------------------------------------------

    header = (
        "======================================\n"
        "MLP MNIST - BACKPROPAGATION\n"
        "======================================\n"
        f"Device        : {device}\n"
        f"Seed          : {cfg['seed']}\n"
        f"Epochs        : {cfg['epochs']}\n"
        f"Batch size    : {cfg['batch_size']}\n"
        f"Hidden dim    : {cfg['hidden_dim']}\n"
        f"Learning rate : {cfg['learning_rate']}\n"
        "======================================\n"
    )

    print(header)

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    with open(log_path, "w", encoding="utf-8") as log:

        log.write(header)

        for epoch in range(cfg["epochs"]):

            trainer.train_epoch(train_loader)

            # ------------------------------------------------
            # Monitoring
            # ------------------------------------------------

            if epoch % 100 == 0:

                mse, acc = test(
                    model,
                    test_loader,
                    device,
                )

                message = (
                    f"Epoch {epoch:4d} | "
                    f"MSE={mse:.6f} | "
                    f"Acc={acc:.3f}"
                )

                print(message)
                log.write(message + "\n")

        # ----------------------------------------------------
        # Final evaluation
        # ----------------------------------------------------

        mse, acc = test(
            model,
            test_loader,
            device,
        )

        # ----------------------------------------------------
        # Final predictions
        # ----------------------------------------------------

        final_header = (
            "\n======================================\n"
            "FINAL MNIST PREDICTIONS\n"
            "======================================\n"
        )

        print(final_header, end="")
        log.write(final_header)

        model.eval()

        x, y = next(iter(test_loader))

        x, y = x.to(device), y.to(device)

        x = x.flatten(1)

        with torch.no_grad():

            pred = model(x)

            for i in range(min(10, len(x))):

                message = (
                    f"Sample {i}: "
                    f"Prediction = {int(pred[i].argmax())} "
                    f"| target = {int(y[i])}"
                )

                print(message)
                log.write(message + "\n")

        # ----------------------------------------------------
        # Final results
        # ----------------------------------------------------

        summary = (
            "\n======================================\n"
            "FINAL MNIST RESULTS\n"
            "======================================\n"
            f"Final MSE : {mse:.6f}\n"
            f"Final Acc : {acc:.3f}\n"
            "======================================\n"
            "END\n"
            "======================================\n"
        )

        print(summary)
        log.write(summary)

    print(f"Results saved to: {log_path}")


if __name__ == "__main__":
    main()
