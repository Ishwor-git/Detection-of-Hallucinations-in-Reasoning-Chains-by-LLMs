import json
import os

if __name__ == "__main__":
    base_path = "."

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

                        if isinstance(data, list):
                            count = len(data)
                        elif isinstance(data, dict):
                            # If dict contains a list under a key, adjust here
                            count = sum(len(v) for v in data.values() if isinstance(v, list))
                        else:
                            count = 0

                        print(f"{file}: {count} items")
                        folder_total += count

            print(f"Total items in folder '{folder}': {folder_total}")
            folder_counts[folder] = folder_total
            total_count += folder_total

    print("\nSummary:")
    for folder, count in folder_counts.items():
        print(f"  {folder}: {count} items")
    print(f"Total items in all folders: {total_count}")
