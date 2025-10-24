## CSC4025Z Artifical Intelligence
### Assignment 2: Neural Networks
### Department of Computer Science, University of Cape Town
### Authors: Unays Bhad (BHDUNA001), Channing Bellamy (BLLCHA013), Raaziq Parkar (PRKRAA002)
### Date: 24 October 2025

import argparse
import torch
import pandas

class CancerDataset(torch.utils.data.Dataset):
    def __init__(self, dataframe: pandas.DataFrame):
        self.dataframe = dataframe
    
    def __len__(self) -> int:
        return len(self.dataframe)
    
    def __getitem__(self, index) -> tuple[torch.Tensor, str, str]:
        # we return one element here
        return torch.tensor(0), "cancer type goes here", "cancer risk level goes here"

class NeuralNetwork(torch.nn.Module):
# we will probably want to use multiple heads here, one for cancer type (breast, lung, etc...) and one for cancer risk level (low, medium, high)

    def __init__(self):
        super().__init__()
        self.flatten = torch.nn.Flatten()
        self.linear_relu_stack = torch.nn.Sequential(
            torch.nn.Linear(28*28, 512),
            torch.nn.ReLU(),
            torch.nn.Linear(512, 512),
            torch.nn.ReLU(),
            torch.nn.Linear(512, 10),
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits

def train_loop(dataloader: torch.utils.data.DataLoader, model: torch.nn.Module, loss_function: torch.nn.modules.loss._WeightedLoss, optimizer: torch.optim.Optimizer):
    pass

def test_loop(dataloader: torch.utils.data.DataLoader, model: torch.nn.Module, loss_function: torch.nn.modules.loss._WeightedLoss):
    pass

def process_dataset(dataframe: pandas.DataFrame) -> pandas.DataFrame:
    return dataframe

def split_dataset(dataframe: pandas.DataFrame) -> tuple[pandas.DataFrame, pandas.DataFrame]:
    return dataframe, dataframe

def main(args):
    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu" # type: ignore
    print(f"Using {device} device")

    dataframe = pandas.read_csv(filepath_or_buffer=args.dataset_path)
    dataframe = process_dataset(dataframe)
    train_dataframe, test_dataframe = split_dataset(dataframe)

    train_dataset = CancerDataset(train_dataframe)
    test_dataset = CancerDataset(test_dataframe)
    train_dataloader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=64, shuffle=True)
    test_dataloader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=64, shuffle=True)

    model = NeuralNetwork().to(device=device)
    loss_function = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(params=model.parameters())

    train_loop(dataloader=train_dataloader, model=model, loss_function=loss_function, optimizer=optimizer)


if __name__ == "__main__":
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("--dataset_path", type=str, default="cancer-risk-factors.csv", help="Path to dataset in CSV format")
    arg_parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    args = arg_parser.parse_args()
    main(args)
