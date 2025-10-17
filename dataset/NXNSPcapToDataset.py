"""
NXNS Attack Dataset Processing Tool

This module provides functionality to process NXNS attack datasets including:
- Sampling PCAP files
- Converting PCAP files to image arrays
- Splitting datasets into train/validation/test sets
"""

import os
import argparse
import logging
import subprocess
import json
import random
import shutil
from PIL import Image
import numpy as np
from tqdm import tqdm
from dataset_common import find_files, read_5hp_list

# Constants
DEFAULT_TRAIN_RATIO = 0.8
DEFAULT_VALID_RATIO = 0.1
DEFAULT_MAX_FILES_PER_SPLIT = 80000
IMAGE_SIZE = (40, 40)
CATEGORIES = ["normal", "nxns", "distributed_nxns"]

# Logging configuration
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def sample_pcap(minimum=1, maximum=2, input_dir="./NXNSAttack/flows",
                output_dir="./NXNSAttack/flows_sampled", category="unknown"):
    """Sample PCAP files from input directory and store them in output directory"""
    # Create category-specific output directory
    output_dir = os.path.join(output_dir, category)
    
    # Clean old output directory
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    
    random.seed(0)
    os.makedirs(output_dir, exist_ok=True)

    # Find PCAP files
    pcap_files = find_files(input_dir, extension=".pcap")
    if len(pcap_files) < minimum:
        logging.warning(f"Skipping {input_dir} due to fewer than {minimum} flows")
        return
    
    if len(pcap_files) > maximum:
        pcap_files = random.sample(pcap_files, maximum)

    logging.info(f"Found {len(pcap_files)} PCAP files in {input_dir}. Sampling...")

    # Copy files to target directory
    for pcap_file in tqdm(pcap_files, desc=f"Sampling PCAPs to {output_dir}"):
        compressed_name = os.path.relpath(pcap_file, input_dir).replace("\\", "_").replace("/", "_")
        dst_pcap_file = os.path.join(output_dir, compressed_name)

        os.makedirs(os.path.dirname(dst_pcap_file), exist_ok=True)
        shutil.copy(pcap_file, dst_pcap_file)

    logging.info(f"Sampled {len(pcap_files)} PCAP files to {output_dir}")

def sample_all_pcap():
    """Sample all PCAP files by category"""
    base_input_dir = "./NXNSAttack/flows"
    base_output_dir = "./NXNSAttack/flows_sampled"
    
    for category in CATEGORIES:
        input_dir = os.path.join(base_input_dir, category)
        sample_pcap(input_dir=input_dir, output_dir=base_output_dir, category=category)


def pcap_to_array(pcap_dir, if_augment=False):
    """Convert PCAP files to arrays and save them as images"""
    logging.info(f"Processing directory: {pcap_dir}")
    
    category = pcap_dir.split("/")[-2]
    image_dir = pcap_dir.replace("flows_sampled", "array_sampled")
    image_dir = os.path.join(image_dir, category)
    pcap_filenames = os.listdir(pcap_dir)

    os.makedirs(image_dir, exist_ok=True)

    for pcap_filename in tqdm(pcap_filenames, desc=f"Converting {category} PCAPs to arrays"):
        try:
            if not if_augment:
                # Process without augmentation
                image_filename = f"{image_dir}/{pcap_filename[:-len('.pcap')]}.png"
                stat_filename = image_filename.replace(".png", ".json")

                # Read and process PCAP file
                res = read_5hp_list(f"{pcap_dir}/{pcap_filename}")[0]
                flow_array = res.pop("data")
                image = Image.fromarray(flow_array.reshape(IMAGE_SIZE).astype(np.uint8))
                image.save(image_filename)

                # Save statistics
                with open(stat_filename, "w") as f:
                    json.dump(res, f)
            else:
                # Process with augmentation
                res_list = read_5hp_list(f"{pcap_dir}/{pcap_filename}", if_augment=True)
                for i, res in enumerate(res_list):
                    image_filename = f"{image_dir}/{pcap_filename[:-len('.pcap')]}-{i}.png"
                    stat_filename = image_filename.replace(".png", ".json")
                    flow_array = np.array(res.pop("data"))
                    image = Image.fromarray(flow_array.reshape(IMAGE_SIZE).astype(np.uint8))
                    image.save(image_filename)

                    with open(stat_filename, "w") as f:
                        json.dump(res, f)
        except Exception as e:
            logging.error(f"Error processing {pcap_filename}: {e}")



def all_pcap_to_array(if_augment=False):
    """Convert all sampled PCAP files to image arrays"""
    base_dir = "./NXNSAttack/flows_sampled"
    
    for category in CATEGORIES:
        pcap_dir = os.path.join(base_dir, category)
        pcap_to_array(pcap_dir, if_augment=if_augment)


def split_dataset(input_dir, train_ratio=DEFAULT_TRAIN_RATIO, valid_ratio=DEFAULT_VALID_RATIO, 
                  max_files_per_split=DEFAULT_MAX_FILES_PER_SPLIT):
    """Split dataset into training, validation, and test sets"""
    assert input_dir.split("/")[-1] == "array_sampled"
    
    output_dir = input_dir.replace("array_sampled", "dataset_sampled")
    train_dir = f"{output_dir}/train"
    valid_dir = f"{output_dir}/valid"
    test_dir = f"{output_dir}/test"
    
    # Create output directories
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(valid_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    random.seed(0)
    filenames = find_files(input_dir, extension=".png")
    np.random.shuffle(filenames)

    # Calculate split sizes
    train_size = min(int(len(filenames) * train_ratio), max_files_per_split)
    valid_size = min(int(len(filenames) * valid_ratio), max_files_per_split)

    train_files = filenames[:train_size]
    valid_files = filenames[train_size:train_size + valid_size]
    test_files = filenames[train_size + valid_size:train_size + valid_size + max_files_per_split]

    for filename in tqdm(filenames, desc="Splitting dataset"):
        if filename in train_files:
            split_type = "train"
        elif filename in valid_files:
            split_type = "valid"
        elif filename in test_files:
            split_type = "test"
        else:
            continue  # Skip files beyond the limit

        # Extract label and filename
        parts = filename.split("\\")
        label = parts[-3]  # Get parent directory (label)
        base_name = parts[-1]  # Get filename

        # Build target file path
        target_file_path = os.path.join(output_dir, split_type, label, base_name).replace('\\', '/')

        # Copy file using subprocess
        subprocess.run(f'copy "{filename}" "{target_file_path}"', shell=True)

    logging.info(f"Dataset split completed - Train: {len(train_files)}, Valid: {len(valid_files)}, Test: {len(test_files)}")

def split_all_datasets():
    """Split all arrays into training, validation, and test sets"""
    split_dataset("./NXNSAttack/array_sampled")


def main():
    """Main function to process and manage NXNS Attack dataset"""
    parser = argparse.ArgumentParser(description="Process and manage NXNSAttack dataset.")

    parser.add_argument('--sample', action='store_true', 
                       help='Sample PCAP files from the dataset.')
    parser.add_argument('--array', action='store_true', 
                       help='Convert sampled PCAP files to image arrays.')
    parser.add_argument('--split', action='store_true',
                       help='Split the dataset into training, validation, and test sets.')
    parser.add_argument('--augment', action='store_true', 
                       help='Perform data augmentation during conversion.')

    args = parser.parse_args()

    if args.sample:
        logging.info("Sampling PCAP files...")
        sample_all_pcap()

    if args.array:
        logging.info("Converting PCAP files to arrays...")
        all_pcap_to_array(if_augment=args.augment)

    if args.split:
        logging.info("Splitting the dataset...")
        split_all_datasets()


if __name__ == "__main__":
    main()
