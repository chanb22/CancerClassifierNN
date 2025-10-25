## CSC4025Z Artifical Intelligence
### Assignment 2: Neural Networks
### Department of Computer Science, University of Cape Town
### Authors: Unays Bhad (BHDUNA001), Channing Bellamy (BLLCHA013), Raaziq Parkar (PRKRAA002)
### Date: 25 October 2025

import argparse
import torch
import pandas
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import numpy
import tqdm

class CancerDataset(torch.utils.data.Dataset):
    def __init__(self, input_features: numpy.ndarray, target_cancer_type_encoded: numpy.ndarray, target_risk_level: numpy.ndarray):
        self.input_features = torch.tensor(input_features, dtype=torch.float32)
        self.target_cancer_type_encoded = torch.tensor(target_cancer_type_encoded, dtype=torch.int64)
        self.target_risk_level = torch.tensor(target_risk_level, dtype=torch.int64)
    
    def __len__(self) -> int:
        return self.input_features.size(dim=0)
    
    def __getitem__(self, index) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.input_features[index], self.target_cancer_type_encoded[index], self.target_risk_level[index]

class MultiHeadClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()

        self.flatten = torch.nn.Flatten()

        self.shared = torch.nn.Sequential(
            torch.nn.Linear(17, 512),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.2),
        )

        self.head_cancer_type = torch.nn.Sequential(
            torch.nn.Linear(512, 512),
            torch.nn.ReLU(),
            torch.nn.Linear(512, 512),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(512, 5),
        )
        self.head_risk_level = torch.nn.Sequential(
            torch.nn.Linear(512, 512),
            torch.nn.ReLU(),
            torch.nn.Linear(512, 512),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(512, 3),
        )

    def forward(self, input_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        input_features = self.flatten(input_features)

        input_features = self.shared(input_features)

        out_cancer_type = self.head_cancer_type(input_features)
        out_risk_level = self.head_risk_level(input_features)

        return out_cancer_type, out_risk_level

def train_loop(dataloader: torch.utils.data.DataLoader, model: torch.nn.Module, torch_device: torch.device, num_epochs: int, criterion: torch.nn.modules.loss._Loss, optimizer: torch.optim.Optimizer, scheduler: torch.optim.lr_scheduler.LRScheduler):
    model.train()

    for epoch in range(1, num_epochs + 1):
        running_loss = 0.0

        for input_features, target_cancer_type, target_risk_level in tqdm.tqdm(dataloader, desc=f"TRAIN: epoch {epoch}"):
            input_features = input_features.to(torch_device)
            target_cancer_type = target_cancer_type.to(torch_device)
            target_risk_level = target_risk_level.to(torch_device)

            predicted_cancer, predicted_risk_level = model(input_features)

            loss_cancer_type = criterion(predicted_cancer, target_cancer_type)
            loss_risk_level = criterion(predicted_risk_level, target_risk_level)
            loss = (0.5 * loss_cancer_type) + (0.5 * loss_risk_level)
            running_loss += loss.item()

            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        
        scheduler.step()

        print(f"TRAIN: average loss is {running_loss / len(dataloader)} for epoch {epoch}")

def test_loop(dataloader: torch.utils.data.DataLoader, model: torch.nn.Module, torch_device: torch.device, label_encoder_cancer_type: LabelEncoder, label_encoder_risk_level: LabelEncoder):
    model.eval()

    running_loss = 0.0
    criterion = torch.nn.CrossEntropyLoss()

    predicted_cancer_types = []
    true_cancer_types = []
    predicted_risk_levels = []
    true_risk_levels = []

    with torch.no_grad():
        for input_features, target_cancer_type, target_risk_level in dataloader:
            input_features = input_features.to(torch_device)
            target_cancer_type = target_cancer_type.to(torch_device)
            target_risk_level = target_risk_level.to(torch_device)

            predicted_cancer_type, predicted_risk_level = model(input_features)

            loss_cancer_type = criterion(predicted_cancer_type, target_cancer_type)
            loss_risk_level = criterion(predicted_risk_level, target_risk_level)
            loss = (0.5 * loss_cancer_type) + (0.5 * loss_risk_level)
            running_loss += loss.item()

            predicted_cancer_types.append(predicted_cancer_type.detach().cpu().argmax(dim=1).numpy())
            true_cancer_types.append(target_cancer_type.detach().cpu().numpy())
            predicted_risk_levels.append(predicted_risk_level.detach().cpu().argmax(dim=1).numpy())
            true_risk_levels.append(target_risk_level.detach().cpu().numpy())

    print(f"TEST: average loss is {running_loss / len(dataloader)}")

    predicted_cancer_types = numpy.concatenate(predicted_cancer_types)
    true_cancer_types = numpy.concatenate(true_cancer_types)
    predicted_risk_levels = numpy.concatenate(predicted_risk_levels)
    true_risk_levels = numpy.concatenate(true_risk_levels)

    print("Cancer_Type classification report:")
    print(classification_report(true_cancer_types, predicted_cancer_types, target_names=label_encoder_cancer_type.classes_))

    print("Risk_Level classification report:")
    print(classification_report(true_risk_levels, predicted_risk_levels, target_names=label_encoder_risk_level.classes_))

    cancer_type_accuracy = accuracy_score(true_cancer_types, predicted_cancer_types)
    risk_level_accuracy = accuracy_score(true_risk_levels, predicted_risk_levels)

    print(f"Cancer_Type Accuracy Score: {cancer_type_accuracy}")
    print(f"Risk_Level Accuracy Score: {risk_level_accuracy}")    

def main(args):
    torch_device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"PyTorch is using the {torch_device} device.")

    torch.manual_seed(42)

    dataframe = pandas.read_csv(args.dataset_path)
    label_encoder_cancer_type = LabelEncoder()
    label_encoder_risk_level = LabelEncoder()
    target_cancer_type_encoded = label_encoder_cancer_type.fit_transform(dataframe["Cancer_Type"])
    target_risk_level_encoded = label_encoder_risk_level.fit_transform(dataframe["Risk_Level"])
    input_feautures = dataframe.drop(columns=["Patient_ID", "Overall_Risk_Score", "Cancer_Type", "Risk_Level"]).to_numpy()
    input_feautures_train, input_feautures_test, target_cancer_type_train, target_cancer_type_test, target_risk_level_train, target_risk_level_test = train_test_split(input_feautures, target_cancer_type_encoded, target_risk_level_encoded, test_size=0.2, stratify=target_cancer_type_encoded, random_state=42)

    train_dataset = CancerDataset(input_feautures_train, target_cancer_type_train, target_risk_level_train)
    test_dataset = CancerDataset(input_feautures_test, target_cancer_type_test, target_risk_level_test)
    train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=args.batch_size, shuffle=True)

    model = MultiHeadClassifier().to(device=torch_device, dtype=torch.float32)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(params=model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=args.epochs)

    train_loop(train_dataloader, model, torch_device, args.epochs, criterion, optimizer, scheduler)
    test_loop(test_dataloader, model, torch_device, label_encoder_cancer_type, label_encoder_risk_level)


if __name__ == "__main__":
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("--dataset_path", type=str, default="cancer-risk-factors.csv", help="Path to dataset in CSV format")
    arg_parser.add_argument("--epochs", type=int, default=69, help="Number of training epochs")
    arg_parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    arg_parser.add_argument("--learning_rate", type=float, default=0.001, help="Learning rate")
    args = arg_parser.parse_args()
    main(args)
