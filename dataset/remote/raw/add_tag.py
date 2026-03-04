import json
import sys
from pathlib import Path

def add_tag_to_jsonl(input_file, tag, output_file=None):
    """
    Load a JSONL file, add a tag to every item, and save to a new file.
    
    Args:
        input_file: Path to input JSONL file
        tag: Tag to add to each item
        output_file: Path to output JSONL file (optional)
    """
    input_path = Path(input_file)
    
    if output_file is None:
        output_file = input_path.parent / f"{input_path.stem}_tagged.jsonl"
    else:
        output_file = Path(output_file)
    
    items = []
    
    # Read JSONL file
    with open(input_path, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line.strip())
            item['type'] = tag
            
            items.append(item)
    
    # Write to new JSONL file
    with open(output_file, 'w', encoding='utf-8') as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print(f"✅ Processed {len(items)} items")
    print(f"🏷️  Added tag: '{tag}'")
    print(f"📄 Input:  {input_path}")
    print(f"📄 Output: {output_file}")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python add_tag.py <input.jsonl> <tag> [output.jsonl]")
        print("\nExample:")
        print("  python add_tag.py data.jsonl 'google-sheets'")
        print("  python add_tag.py data.jsonl 'google-sheets' tagged_data.jsonl")
        sys.exit(1)
    
    input_file = sys.argv[1]
    tag = sys.argv[2]
    output_file = sys.argv[3] if len(sys.argv) > 3 else None
    
    add_tag_to_jsonl(input_file, tag, output_file)