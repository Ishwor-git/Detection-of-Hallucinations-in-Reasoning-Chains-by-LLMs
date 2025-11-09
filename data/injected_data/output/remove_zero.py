import json

def remove_zero_step_labels(input_path: str, output_path: str):
    """
    Removes entries from a JSON list where all step_labels == 0
    (regardless of length) and writes the filtered list to a new file.
    """
    with open(input_path, "r", encoding="utf-8") as infile:
        data = json.load(infile)

    if not isinstance(data, list):
        raise ValueError("Input JSON must be a list of objects")

    filtered_data = []
    removed_count = 0

    for item in data:
        step_labels = item.get("step_labels", [])
      
        # Remove if step_labels is a list and all elements are 0 (any length)
        if isinstance(step_labels, list) and len(step_labels) > 0 and all(label == 0 for label in step_labels):
            removed_count += 1
         
            continue

        filtered_data.append(item)
    

    print(f"✅ Removed {removed_count} items with all-zero step_labels")
    print(f"🔹 Remaining items: {len(filtered_data)}")

    with open(output_path, "w", encoding="utf-8") as outfile:
        json.dump(filtered_data, outfile, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    input_file = "merged_test.json"   # your source JSON list
    output_file = "filtered.json"     # output file after filtering
    remove_zero_step_labels(input_file, output_file)
