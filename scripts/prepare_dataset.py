"""Prepara dataset no formato instrução/resposta para fine-tuning."""
import argparse
import json
from pathlib import Path


def format_instruction(item: dict) -> dict:
    """Formata par instrução/resposta no formato Llama 3 chat."""
    return {
        "instruction": f"""<|begin_of_text|><|start_header_id|>user<|end_header_id|>
{item["instruction"]}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
{item["output"]}<|eot_id|>""",
        "original": item,
    }


def prepare(input_path: str, output_path: str):
    with open(input_path) as f:
        raw = [json.loads(line) for line in f]

    formatted = [format_instruction(item) for item in raw]

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for item in formatted:
            f.write(json.dumps(item, ensure_ascii=False) + "
")

    print(f"✅ {len(formatted)} exemplos preparados → {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    prepare(args.input, args.output)
