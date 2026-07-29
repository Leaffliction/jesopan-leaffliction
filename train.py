import argparse
import sys
import zipfile
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from Augmentation import split_and_balance

MIN_VAL_IMAGES = 100  # spec requirement: provable accuracy needs >= 100


def _build_transform():
    return transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )
    ])


def load_train_val_loaders(train_dir: Path, val_dir: Path, batch_size=16):
    """Loads the train and val directories as SEPARATE ImageFolder datasets,
    then returns DataLoaders for each."""
    transform = _build_transform()

    try:
        train_dataset = datasets.ImageFolder(
            root=str(train_dir), transform=transform
        )
        val_dataset = datasets.ImageFolder(
            root=str(val_dir), transform=transform
        )
    except (FileNotFoundError, RuntimeError) as e:
        print(f"Error loading dataset: {e}")
        sys.exit(1)

    if len(train_dataset.classes) < 2:
        print("Error: Dataset must contain at least two class subdirectories.")
        sys.exit(1)

    # this Ensures class-to-index mappings match across train and val sets.
    # Prevents silent bugs where index 0 means 'apple' in train but
    # 'orange' in val.
    if train_dataset.class_to_idx != val_dataset.class_to_idx:
        print(
            "Error: train/val class mappings don't match "
            f"(train: {train_dataset.class_to_idx}, "
            f"val: {val_dataset.class_to_idx}). This should not happen "
            "if split_and_balance ran correctly.",
            file=sys.stderr,
        )
        sys.exit(1)

    if len(val_dataset) < MIN_VAL_IMAGES:
        print(
            f"Warning: validation set has only {len(val_dataset)} "
            f"images; the subject requires at least {MIN_VAL_IMAGES} "
            f"to be able to prove accuracy during evaluation.",
            file=sys.stderr,
        )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False
    )

    return train_loader, val_loader, train_dataset.classes


class ConvClassifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 20 * 20, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        features = self.feature_extractor(x)
        logits = self.classifier(features)
        return logits


def _run_train_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    return running_loss / len(train_loader)


def _run_val_epoch(model, val_loader, criterion, device):
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    avg_val_loss = val_loss / len(val_loader)
    val_acc = correct / total
    return avg_val_loss, val_acc


def train(train_loader, val_loader, num_classes, device,
          epochs=3, patience=2):
    model = ConvClassifier(num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0003)

    best_val_loss = float('inf')
    patience_counter = 0

    for epoch in range(epochs):
        avg_train_loss = _run_train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        avg_val_loss, val_acc = _run_val_epoch(
            model, val_loader, criterion, device
        )

        print(
            f"Epoch [{epoch + 1}/{epochs}] | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {avg_val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), "best_model_checkpoint.pth")
        else:
            patience_counter += 1
            print(
                f"  -> No improvement in val loss. Early stopping "
                f"counter: {patience_counter}/{patience}"
            )

        if patience_counter >= patience:
            print("Early stopping triggered! Loading best model weights...")
            best_state = torch.load(
                "best_model_checkpoint.pth", weights_only=True
            )
            model.load_state_dict(best_state)
            break

    return model


def evaluate(model, val_loader, device):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    val_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    avg_loss = val_loss / len(val_loader)
    accuracy = correct / total
    return avg_loss, accuracy


def create_zip(model_name: str, augmented_dir: Path) -> Path:
    """Creates a .zip file containing
    the trained model and augmented images."""
    zip_path = Path(f"{model_name}_model.zip")

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        # 1. The trained model checkpoint (weights + class names)
        zipf.write(f"{model_name}_model.pth")

        # 2. Every augmented/increased image, preserving folder structure
        for file_path in augmented_dir.rglob("*"):
            if file_path.is_file():
                # arcname keeps e.g. "augmented_directory/apple_healthy/
                # img0_Flip.JPG" inside the zip, not a raw absolute path
                rel_path = file_path.relative_to(augmented_dir)
                arcname = Path(augmented_dir.name) / rel_path
                zipf.write(file_path, arcname=arcname)

    return zip_path


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Split dataset, augment it, and train custom PyTorch CNN."
    )
    parser.add_argument(
        "data_dir", type=str, help="Directory containing the dataset."
    )
    parser.add_argument(
        "-split", "--split", type=float,
        help="Ratio to split dataset", default=0.85
    )
    return parser.parse_args()


def main():
    args = _parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        print(
            f"Error: '{data_dir}' is not a valid directory.",
            file=sys.stderr,
        )
        sys.exit(1)

    if not (0.0 < args.split < 1.0):
        print(
            f"Error: --split must be between 0 and 1 (exclusive), "
            f"got {args.split}.",
            file=sys.stderr,
        )
        sys.exit(1)

    model_name = data_dir.resolve().name

    # --- STEP 1: Split into train/val FIRST, then increase/modify ---
    # ONLY the training portion. Validation is always left as untouched
    print(f"Splitting and augmenting dataset from '{args.data_dir}'...")
    try:
        train_dir, val_dir = split_and_balance(data_dir, args.split)
    except SystemExit:
        raise  # split_and_balance already prints a clean message
    except Exception as err:
        print(
            f"Error: failed to generate augmented dataset: {err}",
            file=sys.stderr,
        )
        sys.exit(1)

    train_val_dir = train_dir.parent  # e.g. train_val_directory/

    # --- STEP 2: Train on the augmented training set / untouched val set ---
    try:
        train_loader, val_loader, class_names = load_train_val_loaders(
            train_dir, val_dir, batch_size=16
        )
    except SystemExit:
        raise  # load_train_val_loaders already prints a clean message

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    try:
        model = train(
            train_loader, val_loader, len(class_names), device,
            epochs=3, patience=3
        )
    except RuntimeError as err:
        print(
            f"Error: training failed (possibly a CUDA/memory issue): {err}",
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        val_loss, val_acc = evaluate(model, val_loader, device)
        print(
            f"Validation Loss: {val_loss:.4f}, "
            f"Validation Accuracy: {val_acc:.4f}"
        )
    except RuntimeError as err:
        print(f"Error: evaluation failed: {err}", file=sys.stderr)
        sys.exit(1)

    # --- STEP 3: Save learnings (model + class names) ---
    checkpoint = {
        'state_dict': model.state_dict(),
        'class_names': class_names
    }
    save_path = f"{model_name}_model.pth"
    try:
        torch.save(checkpoint, save_path)
        print(f"Model saved cleanly to {save_path}")
    except OSError as err:
        print(
            f"Error: failed to save model checkpoint to "
            f"'{save_path}': {err}",
            file=sys.stderr,
        )
        sys.exit(1)

    # --- STEP 4: Package model + train/val images into the required .zip ---
    try:
        zip_path = create_zip(model_name, train_val_dir)
        print(
            f"Zip archive created at {zip_path} "
            f"(includes model + train/val images)"
        )
    except (OSError, FileNotFoundError) as err:
        print(f"Error: failed to create zip archive: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
