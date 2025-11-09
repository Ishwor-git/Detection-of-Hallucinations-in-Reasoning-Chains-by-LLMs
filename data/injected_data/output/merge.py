import json
import glob
import os

def merge_json_lists(input_files, output_file):
    """
    Merges multiple JSON files (each containing a list) into a single flattened JSON list.
    """
    merged_data = []

    for file_path in input_files:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

            if not isinstance(data, list):
                raise ValueError(f"File '{file_path}' does not contain a JSON list.")

            merged_data.extend(data)
            print(f"✅ Loaded {len(data)} items from {os.path.basename(file_path)}")

    print(f"\n🔹 Total items after merging: {len(merged_data)}")

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(merged_data, f, indent=4, ensure_ascii=False)

    print(f"💾 Merged list saved to {output_file}")


if __name__ == "__main__":
    # Example: merge all .json files in the current directory
    input_files = glob.glob("*.json")  # or specify manually like ["file1.json", "file2.json", ...]
    output_file = "merged_test.json"
    merge_json_lists(input_files, output_file)
