import os
import csv

# time is in seconds
# ram is in bytes


def save_results(
    datetime_str,
    val_accuracy,
    val_f1,
    val_precision,
    val_recall,
    test_accuracy,
    test_f1,
    test_precision,
    test_recall,
    train_time_usage,
    test_time_usage,
    train_ram_usage,
    test_ram_usage,
    random_seed,
    batch_size,
    learning_rate,
    weight_decay,
    early_stopping_patience,
):
    header = list(locals().keys())
    results_row = list(locals().values())[:-1]
    print(header)
    print(results_row)
    filename = "./results.csv"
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
