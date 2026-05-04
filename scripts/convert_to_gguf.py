"""Converte modelo fine-tuned para formato GGUF (deploy leve no CPU)."""
import argparse
import subprocess
import os


def convert(model_dir: str, output_name: str = "model.gguf", quantize: str = "Q4_K_M"):
    """Converte HuggingFace model para GGUF usando llama.cpp."""
    llama_cpp_dir = os.getenv("LLAMA_CPP_DIR", "./llama.cpp")

    # Merge LoRA weights primeiro
    print("Mergeando pesos LoRA com modelo base...")
    subprocess.run(["python", "-m", "peft", "merge", "--model_dir", model_dir], check=True)

    # Converter para GGUF
    print(f"Convertendo para GGUF ({quantize})...")
    subprocess.run([
        "python", f"{llama_cpp_dir}/convert.py", model_dir,
        "--outfile", output_name, "--outtype", "f16",
    ], check=True)

    print(f"✅ Modelo GGUF criado: {output_name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", default="model.gguf")
    parser.add_argument("--quantize", default="Q4_K_M")
    args = parser.parse_args()
    convert(args.model, args.output, args.quantize)
