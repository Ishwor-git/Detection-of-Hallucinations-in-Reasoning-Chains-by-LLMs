import json
import os

if __name__ == "__main__":
    base_path = "."
    output_file = "merged_data.json"

    all_data = []  # to store all objects
    total_count = 0
    folder_counts = {}

    for folder in os.listdir(base_path):
        folder_path = os.path.join(base_path, folder)
        if os.path.isdir(folder_path):
            folder_total = 0
            print(f"\nFolder: {folder}")

            for file in os.listdir(folder_path):
                if file.endswith(".json"):
                    file_path = os.path.join(folder_path, file)
                    with open(file_path, "r", encoding="utf-8") as f:
                        try:
                            data = json.load(f)
                        except Exception as e:
                            print(f"Error reading {file}: {e}")
                            continue

                        # Normalize data into a list of dicts
                        if isinstance(data, list):
                            items = data
                        elif isinstance(data, dict):
                            # Flatten if dict contains lists
                            items = []
                            for v in data.values():
                                if isinstance(v, list):
                                    items.extend(v)
                        else:
                            items = []

                        count = len(items)
                        print(f"{file}: {count} items")

                        # Add to master list
                        all_data.extend(items)

                        folder_total += count

            print(f"Total items in folder '{folder}': {folder_total}")
            folder_counts[folder] = folder_total
            total_count += folder_total

    # ✅ Save all combined data into a single .json file
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_data, f, indent=4, ensure_ascii=False)

    print("\nSummary:")
    for folder, count in folder_counts.items():
        print(f"  {folder}: {count} items")
    print(f"Total items in all folders: {total_count}")
    print(f"\n✅ Merged file saved as '{output_file}' containing {len(all_data)} total objects.")
