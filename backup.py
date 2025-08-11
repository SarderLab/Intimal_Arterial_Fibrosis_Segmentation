import os
import sys
import argparse
from pathlib import Path
import shutil

from bin.utils import create_dir


def main(backup_dir, test_set_path, checkpoint_path, results_path, files_path, args):
    # Directories to backup
    predictions_dir = os.path.join(test_set_path, "predictions", args.prediction_uid)
    overlays_dir = os.path.join(test_set_path, "overlays", args.prediction_uid)

    if not os.path.exists(predictions_dir):
        print(f"Predictions directory {predictions_dir} does not exist.")
        sys.exit(1)

    if not os.path.exists(overlays_dir):
        print(f"Overlays directory {overlays_dir} does not exist.")


    checkpoint_path = list(filter(lambda x: args.model_uid in x, [str(child.resolve()) for child in Path.iterdir(Path(checkpoint_path))]))

    if len(checkpoint_path) == 0:
        print(f"No checkpoints found for model UID {args.model_uid}. Please ensure the model has been trained.")
        sys.exit(1)

    if len(checkpoint_path) > 1:
        print(f"Multiple checkpoints found for model UID {args.model_uid}. Please ensure only one checkpoint exists.")
        sys.exit(1)

    # Files to backup
    plots = list(filter(lambda x: args.model_uid in x and x.endswith('.png'), [str(child.resolve()) for child in Path.iterdir(Path(files_path))]))
    if len(plots) == 0:
        print(f"No plots found for model UID {args.model_uid}. Please ensure the model has been trained.")
    if len(plots) < 2:
        print(f"Only one plot found for model UID {args.model_uid}. Please ensure multiple plots are generated.")
        
    results = list(filter(lambda x: args.model_uid in x and x.endswith('.csv'), [str(child.resolve()) for child in Path.iterdir(Path(results_path))]))
    if len(results) == 0:
        print(f"No results found for model UID {args.model_uid}. Please ensure the model has been trained.")

    backup_plots = os.path.join(backup_dir, "plots")
    create_dir(backup_plots)
    backup_results = os.path.join(backup_dir, "results")
    create_dir(backup_results)
    backup_checkpoints = os.path.join(backup_dir, "checkpoints")
    backup_predictions = os.path.join(backup_dir, "predictions")
    backup_overlays = os.path.join(backup_dir, "overlays")

    if args.move:
        print("Moving files to backup directory...")

        shutil.move(checkpoint_path[0], backup_checkpoints)
        shutil.move(predictions_dir, backup_predictions)
        shutil.move(overlays_dir, backup_overlays)
        shutil.move(plots[0], backup_plots)
        shutil.move(results[0], backup_results)
    else:
        print("Copying files to backup directory...")

        shutil.copytree(checkpoint_path[0], backup_checkpoints)
        shutil.copytree(predictions_dir, backup_predictions)
        shutil.copytree(overlays_dir, backup_overlays)
        shutil.copy(plots[0], backup_plots)
        shutil.copy(results[0], backup_results)
        


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backup script to model experiment files to a backup directory.")
    parser.add_argument(
        "--exp_name",
        type=str,
        required=True,
        help="Name of the experiment to backup.",
    )
    parser.add_argument(
        "--backup_dir",
        type=str,
        default="/orange/pinaki.sarder/anish.tatke/MestC/Anish/model_exp",
        required=False,
        help="Directory where the backup will be stored.",
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        required=True,
        help="Path to the dataset file.",
    )
    parser.add_argument(
        "--model_uid",
        type=str,
        required=True,
        help="Unique identifier for the model experiment.",
    )
    parser.add_argument(
        "--prediction_uid",
        type=str,
        required=True,
        help="Unique identifier for the prediction experiment.",
    )
    parser.add_argument(
        "-m", "--move",
        action="store_true",
        help="Move files instead of copying them.",
    )

    args = parser.parse_args()
    cwd = os.getcwd()

    dataset_path = args.dataset_path
    if not os.path.exists(dataset_path):
        print(f"Dataset path {dataset_path} does not exist.")
        sys.exit(1)

    test_set_path = os.path.join(dataset_path, 'test')
    if not os.path.exists(test_set_path):
        print(f"Test set path {test_set_path} does not exist.")
        sys.exit(1)

    checkpoints = os.path.join(cwd, "checkpoints")
    results = os.path.join(cwd, "results")
    files = os.path.join(cwd, "files")

    if not os.path.exists(args.backup_dir):
        print(f"Backup directory {args.backup_dir} does not exist.")
        sys.exit(1)
    backup_dir = os.path.join(args.backup_dir, args.exp_name)
    create_dir(backup_dir)

    main(backup_dir, test_set_path, checkpoints, results, files, args)

    print(f"Backup completed successfully to {backup_dir}.")
    sys.exit(0)


# python backup.py --exp_name cresent_300 --dataset_path /home/anish.tatke/blue-group/anish.tatke/MestC_Segmentation/cresent_ds --model_uid af59c7aa --prediction_uid test_399e4a64 -m

# python backup.py --exp_name fsgs_300_best_loss --dataset_path /home/anish.tatke/blue-group/anish.tatke/MestC_Segmentation/fsgs --model_uid 2084917f --prediction_uid test_b8514438 -m
