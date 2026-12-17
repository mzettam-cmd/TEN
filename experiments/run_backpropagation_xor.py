
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import yaml

from src.models.mlp import MLP
from src.utils.seed import set_seed


def get_xor():
    """Load the XOR dataset."""

    X = torch.tensor(
        [
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [1.0, 1.0],
        ],
        dtype=torch.float32,
    )

    Y = torch.tensor(
        [
            [0.0],
            [1.0],
            [1.0],
            [0.0],
        ],
        dtype=torch.float32,
    )

    return X, Y


def test(model, X, Y, criterion, device):
    """Evaluate the model on the XOR dataset."""

    model.eval()

    with torch.no_grad():

        logits = model(X)

        loss = criterion(logits, Y)

        probabilities = torch.sigmoid(logits)

        predictions = (probabilities >= 0.5).float()

        mse = torch.mean(
            (probabilities - Y) ** 2
        ).item()

        accuracy = (
            (predictions == Y).float().mean().item()
        )

    return loss.item(), mse, accuracy


def main():

    # --------------------------------------------------------
    # Configuration
    # --------------------------------------------------------

    with open(
        "configs/backpropagation.yaml",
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

    log_path = results_dir / "xor_baseline.log"

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    X, Y = get_xor()

    X, Y = X.to(device), Y.to(device)

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = MLP(
        input_dim=2,
        hidden_dim=cfg["hidden_dim"],
        output_dim=1,
    ).to(device)

    # --------------------------------------------------------
    # Loss function
    # --------------------------------------------------------

    criterion = nn.BCEWithLogitsLoss()

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg["learning_rate"],
    )

    # --------------------------------------------------------
    # Training information
    # --------------------------------------------------------

    header = (
        "======================================\n"
        "MLP XOR - BACKPROPAGATION\n"
        "======================================\n"
        f"Device        : {device}\n"
        f"Seed          : {cfg['seed']}\n"
        f"Epochs        : {cfg['epochs']}\n"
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

            model.train()

            # Forward pass
            logits = model(X)

            loss = criterion(logits, Y)

            # Backpropagation
            optimizer.zero_grad()

            loss.backward()

            optimizer.step()

            # Monitoring
            if epoch % 100 == 0:

                bce, mse, acc = test(
                    model,
                    X,
                    Y,
                    criterion,
                    device,
                )

                message = (
                    f"Epoch {epoch:5d} | "
                    f"BCE={bce:.6f} | "
                    f"MSE={mse:.6f} | "
                    f"Acc={acc:.3f}"
                )

                print(message)
                log.write(message + "\n")

        # ----------------------------------------------------
        # Final evaluation
        # ----------------------------------------------------

        bce, mse, acc = test(
            model,
            X,
            Y,
            criterion,
            device,
        )

        model.eval()

        with torch.no_grad():

            probabilities = torch.sigmoid(model(X))

            predictions = (
                probabilities >= 0.5
            ).float()

        # ----------------------------------------------------
        # Final results
        # ----------------------------------------------------

        final_results = (
            "\n======================================\n"
            "FINAL XOR RESULTS\n"
            "======================================\n"
        )

        print(final_results, end="")
        log.write(final_results)

        for i in range(len(X)):

            message = (
                f"{X[i].tolist()} -> "
                f"Prediction = {int(predictions[i].item())} "
                f"(p={probabilities[i].item():.6f}) "
                f"| target = {int(Y[i].item())}"
            )

            print(message)
            log.write(message + "\n")

        summary = (
            f"\nFinal BCE : {bce:.6f}\n"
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
