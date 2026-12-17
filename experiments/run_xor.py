
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import yaml

from src.datasets.xor import get_xor
from src.models.ten import TEN
from src.utils.seed import set_seed


def one_hot(y, n_classes=2):
    return torch.nn.functional.one_hot(y, n_classes).float()


def evaluate(model, X, y, Y, cfg):
    """Evaluate the TEN model on the XOR dataset."""

    # Do not use torch.no_grad() here:
    # TEN relaxation requires autograd to compute energy gradients.
    pred = model.predict(
        X,
        cfg["relax_steps"],
        cfg["relax_lr"],
        0.0
    )

    # Metrics do not require gradient computation.
    with torch.no_grad():
        mse = ((pred - Y) ** 2).mean().item()
        acc = (pred.argmax(dim=1) == y).float().mean().item()

    return mse, acc, pred.detach()


def main():

    # Load configuration
    with open("configs/xor.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["seed"])

    # Select device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Create results directory
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    log_path = results_dir / "xor_ten.log"

    # Load XOR dataset
    X, y = get_xor()
    Y = one_hot(y)

    X = X.to(device)
    y = y.to(device)
    Y = Y.to(device)

    # Initialize TEN model
    model = TEN(2, cfg["hidden_dim"], 2)

    # Experiment information
    print("TEN - XOR Experiment")
    print(f"Device: {device}")
    print(f"Seed: {cfg['seed']}")
    print(f"Epochs: {cfg['epochs']}")
    print(f"Hidden dimension: {cfg['hidden_dim']}")
    print(f"Relaxation steps: {cfg['relax_steps']}")
    print(f"Relaxation learning rate: {cfg['relax_lr']}")
    print(f"Temperature: {cfg['temperature']}")
    print(f"Weight learning rate: {cfg['weight_lr']}")

    with open(log_path, "w") as log:

        log.write("TEN - XOR Experiment\n")
        log.write(f"Device: {device}\n")
        log.write(f"Seed: {cfg['seed']}\n")
        log.write(f"Epochs: {cfg['epochs']}\n")
        log.write(f"Hidden dimension: {cfg['hidden_dim']}\n")
        log.write(f"Relaxation steps: {cfg['relax_steps']}\n")
        log.write(f"Relaxation learning rate: {cfg['relax_lr']}\n")
        log.write(f"Temperature: {cfg['temperature']}\n")
        log.write(f"Weight learning rate: {cfg['weight_lr']}\n\n")

        log.write("Epoch    MSE          Accuracy\n")
        log.write("--------------------------------\n")

        # Training
        for epoch in range(cfg["epochs"]):

            h, pred = model.free_phase(
                X,
                cfg["relax_steps"],
                cfg["relax_lr"],
                cfg["temperature"]
            )

            model.contrastive_update(
                X,
                Y,
                h,
                pred,
                cfg["weight_lr"]
            )

            # Periodic evaluation
            if epoch % 100 == 0:

                mse, acc, _ = evaluate(
                    model, X, y, Y, cfg
                )

                message = (
                    f"Epoch {epoch:4d} | "
                    f"MSE={mse:.6f} | "
                    f"Acc={acc:.3f}"
                )

                print(message)
                log.write(message + "\n")
                log.flush()

        # Final evaluation
        final_mse, final_acc, pred = evaluate(
            model, X, y, Y, cfg
        )

        # Final predictions
        print("\nFinal predictions:")
        log.write("\nFinal predictions:\n")

        for i in range(len(X)):

            predicted_class = int(pred[i].argmax())
            target_class = int(y[i])

            message = (
                f"{X[i].tolist()} -> {predicted_class} "
                f"| target = {target_class}"
            )

            print(message)
            log.write(message + "\n")

        # Final metrics
        summary = (
            f"\nFinal MSE: {final_mse:.6f}\n"
            f"Final Accuracy: {final_acc:.3f}\n"
        )

        print(summary)
        log.write(summary)

    print(f"Results saved to: {log_path}")


if __name__ == "__main__":
    main()
