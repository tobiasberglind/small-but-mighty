import json
import sys
from pathlib import Path


def json_to_jsonl(input_file, output_file=None):

    input_path = Path(input_file)

    if output_file is None:
        output_file = input_path.with_suffix('.jsonl')
    else:
        output_file = Path(output_file)

    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Extract All_Questions list
    if isinstance(data, dict) and "All_Questions" in data:
        items = data["All_Questions"]
        print(f"Found 'All_Questions' list with {len(items)} items")
    elif isinstance(data, list):
        items = data
        print(f"Using root list with {len(items)} items")
    else:
        print("Error: Could not find 'All_Questions' list in JSON")
        sys.exit(1)

    with open(output_file, 'w', encoding='utf-8') as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    print(f"✅ Converted {len(items)} items")
    print(f"📄 Input:  {input_path}")
    print(f"📄 Output: {output_file}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python to_jsonl.py <input.json> [output.jsonl]")
        sys.exit(1)

    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else None

    json_to_jsonl(input_file, output_file)
