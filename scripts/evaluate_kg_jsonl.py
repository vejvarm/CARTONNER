import json

def iter_jsonl(path):
    """Yield one JSON object per line from a .jsonl file."""
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:   # skip empty lines just in case
                continue
            yield json.loads(line)


if __name__ == "__main__":
    import pathlib

    path_to_jsonl = pathlib.Path("../knowledge_graph/entity_embeddings.jsonl")
    path_to_example_out = pathlib.Path("../knowledge_graph/entity_embeddings_example.jsonl")


    with path_to_example_out.open("w", encoding="utf-8") as f_out:
        for i, obj in enumerate(iter_jsonl(path_to_jsonl)):
            json.dump(obj, f_out)
            f_out.write("\n")

            if i >= 10:
                break