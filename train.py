import torch
import torch.nn as nn
import torch.optim as optim

from pathlib import Path
from torch.utils.data import DataLoader, random_split

from dataset import DiffuserDataset
from unet import UNet


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data"
CHECKPOINT_DIR = ROOT / "checkpoints"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 256
BATCH_SIZE = 4
EPOCHS = 50
LEARNING_RATE = 0.0002
SEED = 42


def main():

    torch.manual_seed(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Training device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    dataset = DiffuserDataset(
        DATA_ROOT,
        image_size=IMAGE_SIZE
    )

    if len(dataset) < 10:
        raise RuntimeError(
            "Collect at least 10 valid image pairs before training. "
            "More diverse scenes are strongly recommended."
        )

    validation_size = max(1, int(len(dataset) * 0.2))
    training_size = len(dataset) - validation_size

    generator = torch.Generator().manual_seed(SEED)

    train_set, validation_set = random_split(
        dataset,
        [training_size, validation_size],
        generator=generator
    )

    train_loader = DataLoader(
        train_set,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    validation_loader = DataLoader(
        validation_set,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model = UNet().to(device)

    criterion = nn.L1Loss()

    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-5
    )

    best_validation_loss = float("inf")

    history_path = CHECKPOINT_DIR / "training_history.csv"

    with open(history_path, "w") as history:
        history.write("epoch,train_loss,val_loss\n")

        for epoch in range(EPOCHS):

            model.train()
            train_loss = 0.0

            for inputs, targets in train_loader:

                inputs = inputs.to(device)
                targets = targets.to(device)

                optimizer.zero_grad()

                outputs = model(inputs)
                loss = criterion(outputs, targets)

                loss.backward()
                optimizer.step()

                train_loss += loss.item() * inputs.size(0)

            train_loss /= len(train_set)

            model.eval()
            validation_loss = 0.0

            with torch.no_grad():

                for inputs, targets in validation_loader:

                    inputs = inputs.to(device)
                    targets = targets.to(device)

                    outputs = model(inputs)

                    loss = criterion(outputs, targets)

                    validation_loss += loss.item() * inputs.size(0)

            validation_loss /= len(validation_set)

            print(
                f"Epoch [{epoch + 1}/{EPOCHS}] "
                f"Train: {train_loss:.6f} "
                f"Validation: {validation_loss:.6f}"
            )

            history.write(
                f"{epoch + 1},{train_loss:.6f},"
                f"{validation_loss:.6f}\n"
            )
            history.flush()

            if validation_loss < best_validation_loss:

                best_validation_loss = validation_loss

                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "image_size": IMAGE_SIZE,
                        "epoch": epoch + 1,
                        "validation_loss": validation_loss
                    },
                    CHECKPOINT_DIR / "best_model.pth"
                )

    print("\nTraining completed.")
    print("Best validation loss:", best_validation_loss)
    print("Model saved in:", CHECKPOINT_DIR)


if __name__ == "__main__":
    main()
