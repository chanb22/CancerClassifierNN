import os
import csv

# time is in seconds
# ram is in bytes


def save_results(
    datetime_str,
    random_seed,
    batch_size,
    learning_rate,
    optimizer,
    num_layers,
    act_func,
    dropout,
    val_loss,
    test_loss,
    test_accuracy,
    test_f1,
    test_precision,
    test_recall,
    train_time_usage,
    test_time_usage,
):
    header = ["datetime_str", "random_seed", "Batch Size", "Learning Rate", "Optimizer", 
              "Num Layers", "Activation Function", "Dropout", "Validation Loss", 
              "Test Loss", "Test Accuracy", "Test F1", "Test Precision", "Test Recall", 
              "Train Time", "Test Time"]
    results_row = list(locals().values())[:-1]
    print(header)
    print(results_row)
    filename = "./results-tuning.csv"
    if os.path.exists(filename):
        # File exists, append the row
        with open(filename, mode="a", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(results_row)
    else:
        # File doesn't exist, create with header and first row
        with open(filename, mode="w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(header)
            writer.writerow(results_row)
    print("Saved results to file:\t", filename)
