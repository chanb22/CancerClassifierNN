## CSC4025Z Artifical Intelligence
### Assignment 2: Neural Networks
### Department of Computer Science, University of Cape Town
### Authors: Unays Bhad (BHDUNA001), Channing Bellamy (BLLCHA013), Raaziq Parkar (PRKRAA002)
### Date: 29 October 2025

import argparse

import torch

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    confusion_matrix,
)

import pandas
import numpy
import tqdm

from utils.save_results import save_results
from utils.time_tracker import TimeTracker


class CancerDataset(torch.utils.data.Dataset):
    """
    Dataset class for the Cancer dataset
    Extends the PyTorch torch.utils.data.Dataset class
    Use this wrapped in a PyTorch Dataloader for mini-batch training
    """

    def __init__(
        self,
        input_features: numpy.ndarray,
        target_cancer_type_encoded: numpy.ndarray,
    ):
        # Specify data types
        self.input_features = torch.tensor(input_features, dtype=torch.float32)
        self.target_cancer_type_encoded = torch.tensor(
            target_cancer_type_encoded, dtype=torch.int64
        )

    def __len__(self) -> int:
        return self.input_features.size(dim=0)

    def __getitem__(self, index) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self.input_features[index],
            self.target_cancer_type_encoded[index],
        )


class NeuralNetworkModel(torch.nn.Module):
    """
    Neural network model definition class with configurable layers
    Extension of torch.nn.Module
    """

    def __init__(
        self,
        input_dim: int = 17,
        num_classes: int = 5,
        n_layers: int = 1,
        act_func: str = "adam",
        dropout: float = 0.2,
    ):
        super().__init__()

        # Set activation function
        nn_act_func = None
        if act_func == "relu":
            nn_act_func = torch.nn.ReLU()
        elif act_func == "leaky-relu":
            nn_act_func = torch.nn.LeakyReLU()
        elif act_func == "mish":
            nn_act_func = torch.nn.Mish()

        # Define flatten layer
        self.flatten = torch.nn.Flatten()

        # Define inner layers
        layers = []
        current_dim = input_dim
        for i in range(n_layers):
            next_dim = max(2 ** (n_layers - i + 3), num_classes)
            layers.append(torch.nn.Linear(current_dim, next_dim))
            layers.append(torch.nn.BatchNorm1d(next_dim))
            layers.append(nn_act_func)
            layers.append(torch.nn.Dropout(dropout))
            current_dim = next_dim
        self.shared = torch.nn.Sequential(*layers)

        # Define classification head
        self.head_cancer_type = torch.nn.Linear(current_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)
        x = self.shared(x)
        x = self.head_cancer_type(x)
        return x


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
    use_amp: bool,
):
    """
    Training loop for model that also performs validation.
    All arguments are required.
    """

    # Init vars
    best_epoch = 0
    best_val_loss = float("inf")
    early_stopping_counter = 0

    # Init gradient scaler
    print(f"Training {"with AMP" if use_amp else "without AMP"}.")
    gradient_scaler = torch.amp.grad_scaler.GradScaler(
        device=torch_device.type, enabled=use_amp
    )

    # Run loop
    for epoch in range(1, num_epochs + 1):

        # --- Training

        # Set model to training mode
        model.train()

        train_running_loss = 0.0
        for input_features, target_cancer_type in tqdm.tqdm(train_dataloader):

            # Prepare for batch
            optimizer.zero_grad(set_to_none=True)

            # Use autocasting for mixed precision training
            with torch.autocast(device_type=torch_device.type, enabled=use_amp):

                # Send data to GPU
                input_features = input_features.to(torch_device)
                target_cancer_type = target_cancer_type.to(torch_device)

                # Perform predictions
                predicted_cancer = model(input_features)

                # Calc training loss and append to running loss
                loss = criterion(predicted_cancer, target_cancer_type)
                train_running_loss += loss.item()

            # Do gradient scaling
            gradient_scaler.scale(loss).backward()

            # Feed loss for optimising using scaler
            gradient_scaler.step(optimizer)
            gradient_scaler.update()

        scheduler.step()

        # Calc training loss for epoch
        train_loss = train_running_loss / len(train_dataloader)

        # --- Validation

        # Set model to evaluation mode
        model.eval()

        val_running_loss = 0.0
        with torch.no_grad():
            for input_features, target_cancer_type in val_dataloader:

                # Send data to GPU
                input_features = input_features.to(torch_device)
                target_cancer_type = target_cancer_type.to(torch_device)

                # Perform predictions
                predicted_cancer_type = model(input_features)

                # Calc training loss and append to running loss
                loss = criterion(predicted_cancer_type, target_cancer_type)
                val_running_loss += loss.item()

        # Calc validation loss for epoch
        val_loss = val_running_loss / len(val_dataloader)

        print(
            f"Epoch {epoch} | train loss = {train_loss:.4f}, validation loss = {val_loss:.4f}."
        )

        # Check if significant loss improvement
        if val_loss < (best_val_loss - early_stopping_delta):

            # New best epoch, update values
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), checkpoint_path)

            # Reset counter
            early_stopping_counter = 0

            print(f"Epoch {epoch} | saved best model to {checkpoint_path}.")

        elif early_stopping_patience > 0:

            # No improvement, update counter
            early_stopping_counter += 1

            # Check if some patience
            if early_stopping_counter > early_stopping_patience:
                print(
                    f"Epoch {epoch} | early stopping after {early_stopping_patience} epochs without improvement, best was epoch {best_epoch}."
                )
                break

    return best_val_loss


def test_loop(
    test_dataloader: torch.utils.data.DataLoader,
    model: torch.nn.Module,
    torch_device: torch.device,
    criterion: torch.nn.modules.loss._Loss,
    label_encoder_cancer_type: LabelEncoder,
):
    """
    Testing loop for model that also evaluates metrics using scikit-learn
    All arguments are required.
    """

    # Init vars
    running_loss = 0.0
    predicted_cancer_types = []
    true_cancer_types = []

    # Set model to evaluation mode
    model.eval()

    with torch.no_grad():
        for input_features, target_cancer_type in test_dataloader:

            # Send data to GPU
            input_features = input_features.to(torch_device)

            # Send labels to GPU
            target_cancer_type = target_cancer_type.to(torch_device)

            # Perform predictions
            predicted_cancer_type = model(input_features)

            # Calc individual losses
            loss = criterion(predicted_cancer_type, target_cancer_type)
            running_loss += loss.item()

            # Calc prediction class for cancer type
            predicted_cancer_types.append(
                predicted_cancer_type.detach().cpu().argmax(dim=1).numpy()
            )
            true_cancer_types.append(target_cancer_type.detach().cpu().numpy())

    test_loss = running_loss / len(test_dataloader)
    print(f"Test | test loss = {test_loss}.")

    # Convert lists to numpy arrays
    predicted_cancer_types = numpy.concatenate(predicted_cancer_types)
    true_cancer_types = numpy.concatenate(true_cancer_types)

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

    assert type(report_dict) is dict

    cancer_type_accuracy = accuracy_score(true_cancer_types, predicted_cancer_types)
    print(f"Cancer_Type Accuracy Score: {cancer_type_accuracy}")
    cancer_f1_score = f1_score(
        true_cancer_types, predicted_cancer_types, average="weighted"
    )
    print(f"Cancer_Type F1-Score: {cancer_f1_score}")
    cancer_confusion_matrix = confusion_matrix(
        true_cancer_types, predicted_cancer_types
    )
    print(f"Cancer_Type Confusion Matrix: \n{cancer_confusion_matrix}")

    # NOTE: We return macro avgs as opposed weighted avgs as macro better reflects imbalanced datasets (performance is worse but a better reflection)

    return (
        test_loss,
        cancer_type_accuracy,
        report_dict["macro avg"]["f1-score"],
        report_dict["macro avg"]["precision"],
        report_dict["macro avg"]["recall"],
    )


def main(args):
    """
    Main loop which sets up model for training and evaluation, taking many arguments in args.*
    This will automatically run when starting this script.
    """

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

    # Remove labels and unused fields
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
    ) = train_test_split(
        input_feautures,
        target_cancer_type_encoded,
        test_size=0.2,
        stratify=target_cancer_type_encoded,
        random_state=args.random_seed,
    )

    # Split into train and validation sets
    (
        input_feautures_train,
        input_feautures_val,
        target_cancer_type_train,
        target_cancer_type_val,
    ) = train_test_split(
        input_feautures_trainval,
        target_cancer_type_trainval,
        test_size=0.2,
        stratify=target_cancer_type_trainval,
        random_state=args.random_seed,
    )

    # Build pytorch dataset objects for efficiency
    train_dataset = CancerDataset(input_feautures_train, target_cancer_type_train)
    val_dataset = CancerDataset(input_feautures_val, target_cancer_type_val)
    test_dataset = CancerDataset(input_feautures_test, target_cancer_type_test)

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
    model = NeuralNetworkModel(
        input_dim=17,
        num_classes=5,
        n_layers=args.num_layers,
        act_func=args.act_func,
        dropout=args.dropout,
    ).to(device=torch_device, dtype=torch.float32)
    print(model)

    # Specify loss criterion
    criterion = torch.nn.CrossEntropyLoss()

    # Specify optimiser
    if args.optimizer == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    elif args.optimizer == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=args.learning_rate)
    elif args.optimizer == "rmsprop":
        optimizer = torch.optim.RMSprop(model.parameters(), lr=args.learning_rate)
    else:
        raise ValueError(
            "Invalid optimizer argument. Select one of 'adam', 'sgd', or 'rmsprop'."
        )

    # Specify learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer=optimizer, T_max=args.num_epochs
    )

    # Init time tracker
    time_tracker = TimeTracker()

    # Train model
    time_tracker.start()
    val_loss = train_loop(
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
        args.use_amp,
    )
    time_tracker.end()
    train_time_usage = time_tracker.get_duration()

    # Load best model based on validation from training
    checkpoint = torch.load(args.checkpoint_path, map_location=torch_device)
    model.load_state_dict(checkpoint)
    print(f"Loaded existing checkpoint file from {args.checkpoint_path} for testing.")

    # Test loop
    time_tracker.start()
    test_loss, test_accuracy, test_f1, test_precision, test_recall = test_loop(
        test_dataloader,
        model,
        torch_device,
        criterion,
        label_encoder_cancer_type,
    )
    time_tracker.end()
    test_time_usage = time_tracker.get_duration()

    # Save results to .csv
    from datetime import datetime

    now = datetime.now()
    datetime_str = now.strftime("%Y-%m-%d %H:%M:%S")
    save_results(
        datetime_str,
        args.random_seed,
        args.batch_size,
        args.learning_rate,
        args.optimizer,
        args.num_layers,
        args.act_func,
        args.dropout,
        val_loss,
        test_loss,
        test_accuracy,
        test_f1,
        test_precision,
        test_recall,
        train_time_usage,
        test_time_usage,
    )


def hyperparameter_search(args):
    """
    Helper function to perform automated hyperparameter search by repeatedly calling main() with each parameter set.
    Using this function avoids repeating the one-time startup cost incurred from using external automation.
    """
    print(
        f"Running automated hyperparameter search. Most of the other arguments will be ignored."
    )

    batch_sizes = (32, 64)
    learning_rates = (0.01, 0.001, 0.0001)
    optimizers = ("adam", "sgd")
    num_layers = (1, 3, 5)
    activation_functions = ("relu", "mish")
    dropouts = (0.0, 0.1, 0.2)

    for batch_size in batch_sizes:
        args.batch_size = batch_size
        for learning_rate in learning_rates:
            args.learning_rate = learning_rate
            for optimizer in optimizers:
                args.optimizer = optimizer
                for num_layer in num_layers:
                    args.num_layers = num_layer
                    for activation_function in activation_functions:
                        args.act_func = activation_function
                        for dropout in dropouts:
                            args.dropout = dropout
                            main(args)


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
        default=1e-2,
        help="Learning rate for the optimizer.",
    )

    arg_parser.add_argument(
        "--optimizer",
        type=str,
        default="adam",
        help="Optimizer to use for training (adam, sgd or rmsprop).",
    )

    arg_parser.add_argument(
        "--num_layers",
        type=int,
        default=1,
        help="Number of hidden layers in model.",
    )

    arg_parser.add_argument(
        "--act_func",
        type=str,
        default="mish",
        help="Activation function to use in hidden layers (relu, leaky-relu or mish).",
    )

    arg_parser.add_argument(
        "--dropout",
        type=float,
        default=0.2,
        help="Dropout ratio to use in hidden layers.",
    )

    arg_parser.add_argument(
        "--early_stopping_patience",
        type=int,
        default=10,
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
        "--hyperparameter_search",
        type=bool,
        default=False,
        help="Whether to perform an automated hyperparameter search, which can take some time. When this option is specified, most other arguments are ignored.",
    )

    # Parse args
    args = arg_parser.parse_args()

    print(f"Parsing args: {args}.")

    if args.hyperparameter_search:
        hyperparameter_search(args)
    else:
        main(args)
