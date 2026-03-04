import json


index = 1
with open("data.jsonl", "r") as in_file, open("processed_data.jsonl", "w") as out_file:
    for line in in_file:
        data = json.loads(line)
        data["index"] = index
        del data["Link"]
        del data["Section Hierarchy"]
        out_file.write(json.dumps(data) + "\n")
        index += 1
