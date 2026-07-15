from pathlib import Path
import random
import json

# Function to list all JSON files in a given directory
def list_files(directory):
    return list(Path(directory).rglob('*.json'))

# Function to randomly sample a specified number of files from the file list
def sample_files(file_list, num_samples):
    return random.sample(file_list, min(num_samples, len(file_list)))

# Function to calculate the number of CSQA-D2T samples to include based on the ratio
def calculate_csqa_d2t_size(csqa_size, ratio):
    return int(csqa_size * ratio)

# Function to copy and evenly distribute CSQA-D2T files across CSQA subfolders
def copy_files(csqa_files, csqa_d2t_files, dest_directory, mapping_dict, ratio):
    csqa_folders = {}
    for file_path in csqa_files:
        folder = file_path.parent.name
        csqa_folders.setdefault(folder, []).append(file_path)

    num_csqa_d2t_per_folder = calculate_csqa_d2t_size(len(csqa_files), ratio) // len(csqa_folders)

    csqa_d2t_iter = iter(csqa_d2t_files)
    for folder, files in csqa_folders.items():
        folder_path = dest_directory / folder
        # Find the maximum 'y' in QA_y.json
        max_y = max(int(file.name.split('_')[1].split('.')[0]) for file in files)

        # Copy CSQA files (simulated by printing the destination path)
        for file_path in files:
            new_file_path = folder_path / file_path.name
            mapping_dict[str(new_file_path)] = str(file_path)

        # Copy and rename CSQA-D2T files (simulated by printing the destination path)
        for i in range(num_csqa_d2t_per_folder):
            try:
                csqa_d2t_file = next(csqa_d2t_iter)
                new_file_name = f"QA_{max_y + 1 + i}.json"
                new_file_path = folder_path / new_file_name
                mapping_dict[str(new_file_path)] = str(csqa_d2t_file)
            except StopIteration:
                break  # No more CSQA-D2T files to distribute

# Sample test directories (These are hypothetical and would need to be replaced with real paths)
csqa_dir = Path("/media/freya/kubuntu-data/PycharmProjects/CARTONNER/scrap/csqa")
csqa_d2t_dir = Path("/media/freya/kubuntu-data/PycharmProjects/CARTONNER/scrap/csqa-d2t")
merged_dir = Path("/media/freya/kubuntu-data/PycharmProjects/CARTONNER/scrap/merged")
merged_dir.mkdir(parents=True, exist_ok=True)

mapping_dict = {}

# Simulate the process for a subset (e.g., 'train')
subset = "train"

# Mock function to generate test file paths
def generate_test_files(base_dir, subset, num_files, pattern):
    return [base_dir / subset / pattern.format(i) for i in range(1, num_files + 1)]

# Generating mock data for CSQA and CSQA-D2T
csqa_files = generate_test_files(csqa_dir, subset, 10, "QA_x/QA_{}.json")
csqa_d2t_files = generate_test_files(csqa_d2t_dir, subset, 50, "QA_x/QA_{}.json")

# Specifying a ratio for testing
ratio = 0.2

# Running the adjusted function with mock data
copy_files(csqa_files, csqa_d2t_files, merged_dir / subset, mapping_dict, ratio)

# Printing the simulated destination structure
print("Simulated Destination Structure and Mapping:")
for dest, src in mapping_dict.items():
    print(f"{dest} -> {src}")
