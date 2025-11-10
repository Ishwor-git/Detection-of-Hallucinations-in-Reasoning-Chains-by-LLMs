import json
import glob
import os

def merge_and_filter_json(input_folder: str, output_file: str):
    """
    Merges all JSON list files from input_folder,
    removes entries with all-zero step_labels,
    and writes the filtered combined list to output_file.
    """
    merged_data = []
    total_removed = 0

    json_files = glob.glob(os.path.join(input_folder, "*.json"))
    if not json_files:
        print(f"⚠️ No JSON files found in '{input_folder}'")
        return

    print(f"📂 Found {len(json_files)} JSON files in '{input_folder}'")

    for file_path in json_files:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, list):
            print(f"❌ Skipped {os.path.basename(file_path)} — not a JSON list")
            continue

        filtered_data = []
        removed_count = 0

        for item in data:
            step_labels = item.get("step_labels", [])
            if isinstance(step_labels, list) and len(step_labels) > 0 and all(label == 0 for label in step_labels):
                removed_count += 1
                continue
            filtered_data.append(item)

        merged_data.extend(filtered_data)
        total_removed += removed_count

        print(f"✅ {os.path.basename(file_path)} — Loaded {len(data)} | Removed {removed_count} | Kept {len(filtered_data)}")

    print(f"\n🔹 Total merged items: {len(merged_data)}")
    print(f"🔹 Total removed items: {total_removed}")

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(merged_data, f, indent=4, ensure_ascii=False)

    print(f"💾 Filtered & merged JSON saved to {output_file}")


if __name__ == "__main__":
    input_folder = "data_injection"
    output_file = "merged_filtered.json"
    merge_and_filter_json(input_folder, output_file)
