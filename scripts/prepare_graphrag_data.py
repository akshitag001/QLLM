import os
import json

def prepare():
    input_dir = "data/papers"
    output_file = "data/quantum_papers.jsonl"
    
    if not os.path.exists(input_dir):
        print(f"Error: {input_dir} not found.")
        return

    files = [f for f in os.listdir(input_dir) if f.endswith(".json")]
    print(f"Found {len(files)} papers. Processing...")

    with open(output_file, "w", encoding="utf-8") as out:
        for filename in files:
            with open(os.path.join(input_dir, filename), "r", encoding="utf-8") as f:
                data = json.load(f)
                # We combine title and full_text for better indexing
                combined_text = f"Title: {data.get('title', '')}\n\n{data.get('full_text', '')}"
                
                # Format required by GraphRAG: doc_id, doc_type, content
                # Note: doc_type determines the chunker used by GraphRAG ECC.
                # Valid types: semantic, regex, character, markdown, html, recursive
                line = {
                    "doc_id": data.get("id"),
                    "doc_type": "markdown",
                    "content": combined_text
                }
                out.write(json.dumps(line) + "\n")
                
    print(f"Successfully created {output_file}")

if __name__ == "__main__":
    prepare()
