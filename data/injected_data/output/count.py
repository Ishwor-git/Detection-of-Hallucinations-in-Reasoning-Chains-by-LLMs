import json

def count_json_array(file_path: str):
    """
    Counts the number of items in a JSON array.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("The JSON file does not contain an array (list).")

    print(f"🔹 Total items in {file_path}: {len(data)}")
    return len(data)


if __name__ == "__main__":
    file = "merged_data.json"  # change to your JSON file name
    count_json_array(file)
