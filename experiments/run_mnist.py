
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml
import torch

from src.datasets.mnist import get_mnist
from src.models.ten import TEN
from src.utils.seed import set_seed


def one_hot(y, n_classes=10):
    """Convert class labels to one-hot encoding."""

    return torch.nn.functional.one_hot(
        y, n_classes
    ).float()


def test(model, loader, cfg, device):
    """Evaluate TEN on the test dataset."""

    model.eval()

    total_mse = 0.0
    correct = 0
    total = 0

    for x, y in loader:

        x, y = x.to(device), y.to(device)

        x = x.flatten(1)

        target = one_hot(y, 10)

        # Prediction requires autograd for TEN relaxation.
        # Do not use torch.no_grad() here.
        pred = model.predict(
            x,
            cfg["relax_steps"],
            cfg["relax_lr"],
            0.0,
        )

        # Metrics do not require gradient computation.
        with torch.no_grad():

            total_mse += (
                (pred - target) ** 2
            ).sum().item()

            correct += (
                pred.argmax(dim=1) == y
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
        "configs/mnist.yaml",
        "r",
        encoding="utf-8",
    ) as f:

        cfg = yaml.safe_load(f)

    set_seed(cfg["seed"])

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # --------------------------------------------------------
    # Results directory
    # --------------------------------------------------------

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    log_path = results_dir / "mnist_ten.log"

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    train_loader, test_loader = get_mnist(
        cfg["batch_size"]
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = TEN(
        784,
        cfg["hidden_dim"],
        10,
    ).to(device)

    # --------------------------------------------------------
    # Training information
    # --------------------------------------------------------

    header = (
        "======================================\n"
        "TEN - MNIST CLASSIFICATION\n"
        "======================================\n"
        f"Device        : {device}\n"
        f"Seed          : {cfg['seed']}\n"
        f"Epochs        : {cfg['epochs']}\n"
        f"Batch size    : {cfg['batch_size']}\n"
        f"Hidden dim    : {cfg['hidden_dim']}\n"
        f"Relax steps   : {cfg['relax_steps']}\n"
        f"Relax LR      : {cfg['relax_lr']}\n"
        f"Temperature   : {cfg['temperature']}\n"
        f"Weight LR     : {cfg['weight_lr']}\n"
        "======================================\n"
    )

    print(header)

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    with open(log_path, "w", encoding="utf-8") as log:

        log.write(header)

        for epoch in range(cfg["epochs"]):

            model.train()

            for x, y in train_loader:

                x, y = x.to(device), y.to(device)

                x = x.flatten(1)

                target = one_hot(y, 10)

                # Free-phase relaxation
                h, pred = model.free_phase(
                    x,
                    cfg["relax_steps"],
                    cfg["relax_lr"],
                    cfg["temperature"],
                )

                # Contrastive local update
                model.contrastive_update(
                    x,
                    target,
                    h,
                    pred,
                    cfg["weight_lr"],
                )

            # ------------------------------------------------
            # Monitoring
            # ------------------------------------------------

            if epoch % 100 == 0:

                mse, acc = test(
                    model,
                    test_loader,
                    cfg,
                    device,
                )

                message = (
                    f"Epoch {epoch:4d} | "
                    f"MSE={mse:.6f} | "
                    f"Acc={acc:.3f}"
                )

                print(message)
                log.write(message + "\n")
                log.flush()

        # ----------------------------------------------------
        # Final evaluation
        # ----------------------------------------------------

        mse, acc = test(
            model,
            test_loader,
            cfg,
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

        # Prediction requires autograd for TEN relaxation.
        # Do not wrap this call in torch.no_grad().
        pred = model.predict(
            x,
            cfg["relax_steps"],
            cfg["relax_lr"],
            0.0,
        )

        with torch.no_grad():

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
            "FINAL TEN MNIST RESULTS\n"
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
