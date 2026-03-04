import json
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--input", type=str, default="train.jsonl")
parser.add_argument("--output", type=str, default="ood_data.jsonl")
parser.add_argument("--num_samples", type=int, default=10)
args = parser.parse_args()

categories = [
    "LG_Wireless",
    "laptop_MacBook",
    "lenovo_laptop",
    "sony_tablet",
    "sony_video",
    "toshiba_laptop",
    "lg_speaker",
]

index = 1
print_index = 0
per_category = {}
with open(args.input, "r") as in_file, open(args.output, "w") as out_file:
    for line in in_file:
        data = json.loads(line)

        data = data["qa_data"][0]
        id = data["id"]
        data["Question"] = data["question"]["text"]
        data["Answer"] = data["answer"]["text"]
        data["type"] = "ood"
        data["index"] = index
        category = id.split(" ")[0]

        for field in ["question", "answer", "id"]:
            del data[field]

        if category not in categories:
            continue

        per_category[category] = per_category.get(category, 0) + 1
        if per_category[category] > args.num_samples:
            continue

        out_file.write(json.dumps(data) + "\n")
        index += 1

print(f"Total samples: {index - 1}")
print(per_category)
