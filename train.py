"""Fine-tuning de Llama 3 com QLoRA (4-bit) usando TRL SFTTrainer."""
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset


def train(model_id: str, dataset_path: str, output_dir: str, lora_r: int = 16, epochs: int = 3, quantization: str = "4bit"):
    # Configuração de quantização
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=(quantization == "4bit"),
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    ) if quantization == "4bit" else None

    print(f"Carregando modelo: {model_id}")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token

    # Configuração LoRA
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_r,
        lora_alpha=lora_r * 2,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    dataset = load_dataset("json", data_files={"train": dataset_path}, split="train")

    training_args = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        save_strategy="epoch",
        logging_steps=10,
        bf16=True,
        max_seq_length=2048,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=training_args,
        dataset_text_field="instruction",
    )

    print("Iniciando treino...")
    trainer.train()
    trainer.save_model(output_dir)
    print(f"✅ Modelo salvo em {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="meta-llama/Meta-Llama-3-8B-Instruct")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--quantization", default="4bit", choices=["4bit", "8bit", "none"])
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    train(args.model, args.dataset, args.output, args.lora_r, args.epochs, args.quantization)
