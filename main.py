## CSC4025Z Artifical Intelligence
### Assignment 2: Neural Networks
### Department of Computer Science, University of Cape Town
### Authors: Unays Bhad (BHDUNA001), Channing Bellamy (BLLCHA013), Raaziq Parkar (PRKRAA002)
### Date: 25 October 2025

import argparse

import torch

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report

import pandas
import numpy
import tqdm

from utils.save_results import save_results


class CancerDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        input_features: numpy.ndarray,
        target_cancer_type_encoded: numpy.ndarray,
        target_risk_level: numpy.ndarray,
    ):
        self.input_features = torch.tensor(input_features, dtype=torch.float32)
        self.target_cancer_type_encoded = torch.tensor(
            target_cancer_type_encoded, dtype=torch.int64
        )
        self.target_risk_level = torch.tensor(target_risk_level, dtype=torch.int64)

    def __len__(self) -> int:
        return self.input_features.size(dim=0)

    def __getitem__(self, index) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.input_features[index],
            self.target_cancer_type_encoded[index],
            self.target_risk_level[index],
        )


class MultiHeadClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()

        self.flatten = torch.nn.Flatten()

        self.shared = torch.nn.Sequential(
            torch.nn.Linear(17, 128),
            torch.nn.BatchNorm1d(128),
            torch.nn.Mish(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(128, 64),
            torch.nn.BatchNorm1d(64),
            torch.nn.Mish(),
            torch.nn.Dropout(0.2),
        )

        self.head_cancer_type = torch.nn.Sequential(
            torch.nn.Linear(64, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 5),
        )
        self.head_risk_level = torch.nn.Sequential(
            torch.nn.Linear(64, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 3),
        )

    def forward(
        self, input_features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        input_features = self.flatten(input_features)

        input_features = self.shared(input_features)

        out_cancer_type = self.head_cancer_type(input_features)
        out_risk_level = self.head_risk_level(input_features)

        return out_cancer_type, out_risk_level


def train_loop(
    train_dataloader: torch.utils.data.DataLoader,
    val_dataloader: torch.utils.data.DataLoader,
    model: torch.nn.Module,
    torch_device: torch.device,
    num_epochs: int,
    criterion: torch.nn.modules.loss._Loss,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    early_stopping_patience: int,
    early_stopping_delta: float,
    checkpoint_path: str,
    cancer_type_loss_weight: float,
    use_amp: bool,
):
    model.train()

    best_val_loss = float("inf")
    best_epoch = 0
    early_stopping_counter = 0

    gradient_scaler = torch.amp.grad_scaler.GradScaler(
        device=torch_device.type, enabled=use_amp
    )

    for epoch in range(1, num_epochs + 1):
        train_running_loss = 0.0

        for input_features, target_cancer_type, target_risk_level in tqdm.tqdm(
            train_dataloader,
            desc=f"Epoch {epoch} | training with{ " AMP" if use_amp else "out AMP"}",
        ):
            with torch.autocast(device_type=torch_device.type, enabled=use_amp):
                input_features = input_features.to(torch_device)
                target_cancer_type = target_cancer_type.to(torch_device)
                target_risk_level = target_risk_level.to(torch_device)

                predicted_cancer, predicted_risk_level = model(input_features)

                loss_cancer_type = criterion(predicted_cancer, target_cancer_type)
                loss_risk_level = criterion(predicted_risk_level, target_risk_level)
                loss = (cancer_type_loss_weight * loss_cancer_type) + (
                    (1.0 - cancer_type_loss_weight) * loss_risk_level
                )
                train_running_loss += loss.item()

            gradient_scaler.scale(loss).backward()
            gradient_scaler.step(optimizer)
            gradient_scaler.update()
            optimizer.zero_grad(set_to_none=True)

        scheduler.step()

        train_loss = train_running_loss / len(train_dataloader)

        model.eval()
        val_running_loss = 0.0
        with torch.no_grad():
            for input_features, target_cancer_type, target_risk_level in val_dataloader:
                input_features = input_features.to(torch_device)
                target_cancer_type = target_cancer_type.to(torch_device)
                target_risk_level = target_risk_level.to(torch_device)

                predicted_cancer_type, predicted_risk_level = model(input_features)

                loss_cancer_type = criterion(predicted_cancer_type, target_cancer_type)
                loss_risk_level = criterion(predicted_risk_level, target_risk_level)
                loss = (cancer_type_loss_weight * loss_cancer_type) + (
                    (1.0 - cancer_type_loss_weight) * loss_risk_level
                )
                val_running_loss += loss.item()

        val_loss = val_running_loss / len(val_dataloader)

        print(
            f"Epoch {epoch} | train loss = {train_loss:.4f}, validation loss = {val_loss:.4f}."
        )

        if val_loss < (best_val_loss - early_stopping_delta):
            best_val_loss = val_loss
            best_epoch = epoch
            early_stopping_counter = 0
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Epoch {epoch} | saved best model to {checkpoint_path}.")
        elif early_stopping_patience > 0:
            early_stopping_counter += 1
            if early_stopping_counter > early_stopping_patience:
                print(
                    f"Epoch {epoch} | early stopping after {early_stopping_patience} epochs without improvement, best was epoch {best_epoch}."
                )
                break


def test_loop(
    test_dataloader: torch.utils.data.DataLoader,
    model: torch.nn.Module,
    torch_device: torch.device,
    label_encoder_cancer_type: LabelEncoder,
    label_encoder_risk_level: LabelEncoder,
    cancer_type_loss_weight: float,
):
    model.eval()

    running_loss = 0.0
    criterion = torch.nn.CrossEntropyLoss()

    predicted_cancer_types = []
    true_cancer_types = []
    predicted_risk_levels = []
    true_risk_levels = []

    with torch.no_grad():
        for input_features, target_cancer_type, target_risk_level in test_dataloader:

            # Send data to GPU
            input_features = input_features.to(torch_device)

            # Send labels to GPU
            target_cancer_type = target_cancer_type.to(torch_device)
            target_risk_level = target_risk_level.to(torch_device)

            # Perform predictions
            predicted_cancer_type, predicted_risk_level = model(input_features)

            # Calc individual losses
            loss_cancer_type = criterion(predicted_cancer_type, target_cancer_type)
            loss_risk_level = criterion(predicted_risk_level, target_risk_level)

            # Combine and add to running loss
            loss = (cancer_type_loss_weight * loss_cancer_type) + (
                (1.0 - cancer_type_loss_weight) * loss_risk_level
            )
            running_loss += loss.item()

            # Calc prediction class for cancer type
            predicted_cancer_types.append(
                predicted_cancer_type.detach().cpu().argmax(dim=1).numpy()
            )
            true_cancer_types.append(target_cancer_type.detach().cpu().numpy())

            # Calc prediction class for risk level
            predicted_risk_levels.append(
                predicted_risk_level.detach().cpu().argmax(dim=1).numpy()
            )
            true_risk_levels.append(target_risk_level.detach().cpu().numpy())

    print(f"Test | test loss = {running_loss / len(test_dataloader)}.")

    # Convert lists to numpy arrays
    predicted_cancer_types = numpy.concatenate(predicted_cancer_types)
    true_cancer_types = numpy.concatenate(true_cancer_types)
    predicted_risk_levels = numpy.concatenate(predicted_risk_levels)
    true_risk_levels = numpy.concatenate(true_risk_levels)

    # Calc metrics report
    print("Cancer_Type classification report:")
    report_str = classification_report(
        true_cancer_types,
        predicted_cancer_types,
        target_names=label_encoder_cancer_type.classes_,
        zero_division=1,
    )
    print(report_str)

    # Recalc metrics report as dictionary to extract values
    report_dict = classification_report(
        true_cancer_types,
        predicted_cancer_types,
        target_names=label_encoder_cancer_type.classes_,
        zero_division=1,
        output_dict=True,
    )

    cancer_type_accuracy = accuracy_score(true_cancer_types, predicted_cancer_types)
    print(f"Cancer_Type Accuracy Score: {cancer_type_accuracy}")

    # NOTE: We return macro avgs as opposed weighted avgs as macro better reflects imbalanced datasets (performance is worse but a better reflection)

    return (
        cancer_type_accuracy,
        report_dict["macro avg"]["f1-score"],
        report_dict["macro avg"]["precision"],
        report_dict["macro avg"]["recall"],
    )

    print("Risk_Level classification report:")
    print(
        classification_report(
            true_risk_levels,
            predicted_risk_levels,
            target_names=label_encoder_risk_level.classes_,
            zero_division=1,
        )
    )
    risk_level_accuracy = accuracy_score(true_risk_levels, predicted_risk_levels)
    print(f"Risk_Level Accuracy Score: {risk_level_accuracy}")


def main(args):

    # Determine if CPU or CUDA being used
    torch_device = (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    )
    print(f"PyTorch is using the {torch_device} device.")

    # Set random seeds
    numpy.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)

    # Read in dataset
    df = pandas.read_csv(args.dataset_path)

    # Encode cancer type labels from string to int
    label_encoder_cancer_type = LabelEncoder()
    target_cancer_type_encoded = label_encoder_cancer_type.fit_transform(
        df["Cancer_Type"]
    )

    # Encode risk level labels from string to int
    label_encoder_risk_level = LabelEncoder()
    target_risk_level_encoded = label_encoder_risk_level.fit_transform(df["Risk_Level"])

    # Remove label and redundant fields
    input_feautures = df.drop(
        columns=["Patient_ID", "Overall_Risk_Score", "Cancer_Type", "Risk_Level"]
    ).to_numpy()

    # Apply z-score normalization
    scaler = StandardScaler()
    input_feautures = scaler.fit_transform(input_feautures)

    # Split into train/validation and test sets
    (
        input_feautures_trainval,
        input_feautures_test,
        target_cancer_type_trainval,
        target_cancer_type_test,
        target_risk_level_trainval,
        target_risk_level_test,
    ) = train_test_split(
        input_feautures,
        target_cancer_type_encoded,
        target_risk_level_encoded,
        test_size=0.2,
        stratify=target_cancer_type_encoded,
    )

    # Split into train and validation sets
    (
        input_feautures_train,
        input_feautures_val,
        target_cancer_type_train,
        target_cancer_type_val,
        target_risk_level_train,
        target_risk_level_val,
    ) = train_test_split(
        input_feautures_trainval,
        target_cancer_type_trainval,
        target_risk_level_trainval,
        test_size=0.2,
        stratify=target_cancer_type_trainval,
    )

    # Build pytorch dataset objects for efficiency
    train_dataset = CancerDataset(
        input_feautures_train, target_cancer_type_train, target_risk_level_train
    )
    val_dataset = CancerDataset(
        input_feautures_val, target_cancer_type_val, target_risk_level_val
    )
    test_dataset = CancerDataset(
        input_feautures_test, target_cancer_type_test, target_risk_level_test
    )

    # Build pytorch data loaders for efficiency
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True
    )
    val_dataloader = torch.utils.data.DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=True
    )
    test_dataloader = torch.utils.data.DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=True
    )

    # Specify model
    model = MultiHeadClassifier().to(device=torch_device, dtype=torch.float32)

    # Specify loss criterion, optimiser and learning rate scheduler
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        params=model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer=optimizer, T_max=args.num_epochs
    )

    # Train model
    train_loop(
        train_dataloader,
        val_dataloader,
        model,
        torch_device,
        args.num_epochs,
        criterion,
        optimizer,
        scheduler,
        args.early_stopping_patience,
        args.early_stopping_delta,
        args.checkpoint_path,
        args.cancer_type_loss_weight,
        args.use_amp,
    )

    # Load best model based on validation from training
    checkpoint = torch.load(args.checkpoint_path, map_location=torch_device)
    model.load_state_dict(checkpoint)
    print(f"Loaded existing checkpoint file from {args.checkpoint_path} for testing.")

    # Test loop
    test_accuracy, test_f1, test_precision, test_recall = test_loop(
        test_dataloader,
        model,
        torch_device,
        label_encoder_cancer_type,
        label_encoder_risk_level,
        args.cancer_type_loss_weight,
    )

    # Save results to .csv
    from datetime import datetime

    now = datetime.now()
    datetime_str = now.strftime("%Y-%m-%d %H:%M:%S")
    save_results(
        datetime_str,
        0,
        0,
        0,
        0,
        test_accuracy,
        test_f1,
        test_precision,
        test_recall,
        -1,
        -1,
        -1,
        -1,
        args.random_seed,
        args.batch_size,
        args.learning_rate,
        args.weight_decay,
        args.early_stopping_patience,
    )


if __name__ == "__main__":

    # Intro
    print(f"--- Running neural network solution.")

    # Init arg parser
    arg_parser = argparse.ArgumentParser()

    # Files paths
    arg_parser.add_argument(
        "--dataset_path",
        type=str,
        default="cancer-risk-factors.csv",
        help="Path to dataset in CSV format.",
    )
    arg_parser.add_argument(
        "--checkpoint_path",
        type=str,
        default="best_epoch.pt",
        help="Path to model checkpoint file to be saved during training.",
    )

    # Random seed
    arg_parser.add_argument(
        "--random_seed",
        type=int,
        default=42,
        help="Random seed to be used by PyTorch and NumPy.",
    )

    # Hyper-parameters
    arg_parser.add_argument(
        "--num_epochs", type=int, default=200, help="Number of training epochs."
    )

    arg_parser.add_argument(
        "--batch_size", type=int, default=64, help="Batch size during training."
    )

    arg_parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-3,
        help="Learning rate for the optimizer.",
    )

    arg_parser.add_argument(
        "--weight_decay",
        type=float,
        default=1e-2,
        help="Weight decay for the optimizer.",
    )

    arg_parser.add_argument(
        "--early_stopping_patience",
        type=int,
        default=20,
        help="How many epochs to allow without improvement in loss before early stopping. Set to 0 to disable early stopping.",
    )
    arg_parser.add_argument(
        "--early_stopping_delta",
        type=float,
        default=1e-3,
        help="How much better a new epoch's loss must be to count as an improvement over the last best one.",
    )

    arg_parser.add_argument(
        "--use_amp",
        type=bool,
        default=False,
        help="Whether to use Automatic Mixed Precision.",
    )

    arg_parser.add_argument(
        "--use_compile",
        type=bool,
        default=False,
        help="Whether to use torch.compile.",
    )

    # Target weighting
    arg_parser.add_argument(
        "--cancer_type_loss_weight",
        type=float,
        default=0.5,
        help="Weight for Cancer_Type vs. Risk_Level in loss calculation (0.0 to 1.0). Higher values care about Cancer_Type more, lower cares about Risk_Level more, 0.5 means equal weighting. 1.0 would only consider Cancer_Type while 0.0 would only consider Risk_Level.",
    )

    # Parse args
    args = arg_parser.parse_args()

    print(f"Parsing args: {args}.")

    main(args)
