# 🦙 LLM Fine-tuning — Llama 3 com LoRA/QLoRA
> Fine-tuning eficiente de Llama 3 para domínios específicos usando LoRA e QLoRA (4-bit quantization)

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3-EE4C2C?logo=pytorch)](https://pytorch.org)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-PEFT-FFD21E)](https://huggingface.co/docs/peft)
[![BitsAndBytes](https://img.shields.io/badge/BitsAndBytes-4bit-blueviolet)](https://github.com/TimDettmers/bitsandbytes)
[![FastAPI](https://img.shields.io/badge/FastAPI-Serving-009688?logo=fastapi)](https://fastapi.tiangolo.com)
[![Demo](https://img.shields.io/badge/🚀_API_Demo-Online-00C851)](https://gabriel-llm-finetuning.fly.dev/docs)

## 🎯 Sobre

Tutorial e pipeline completo para **fine-tuning de Llama 3** em domínios customizados usando técnicas eficientes de PEFT (Parameter-Efficient Fine-Tuning): LoRA e QLoRA. Roda em **GPU de 16GB** (ou até 8GB com QLoRA 4-bit).

**Caso de uso demo:** Llama 3 8B treinado para responder em português sobre legislação trabalhista brasileira.

## 🛠️ Stack

| Componente | Tech |
|-----------|------|
| Modelo base | Llama-3-8B-Instruct (Meta) |
| Fine-tuning | PEFT (LoRA/QLoRA) + TRL SFTTrainer |
| Quantização | BitsAndBytes 4-bit (NF4) |
| Treinamento | HuggingFace Transformers + DeepSpeed |
| Avaliação | ROUGE, BERTScore, perplexidade |
| Serving | FastAPI + llama.cpp (GGUF) |

## 🚀 Rodando

```bash
git clone https://github.com/Kaique-ML/llm-finetuning-llama3
cd llm-finetuning-llama3

pip install -r requirements.txt

python train.py \
  --model meta-llama/Meta-Llama-3-8B-Instruct \
  --dataset data/processed/train.jsonl \
  --output checkpoints/llama3-trabalhista \
  --lora_r 16 \
  --quantization 4bit \
  --epochs 3
```

## 📊 Resultados

| Métrica | Llama 3 base | Após Fine-tuning |
|---------|-------------|-----------------|
| ROUGE-L | 0.31 | 0.67 |
| BERTScore | 0.72 | 0.89 |
| Acurácia domínio | 41% | 83% |
| Resposta em PT-BR | Inconsistente | 98% das vezes |

---
**Gabriel Kaique Portel Silva** | [LinkedIn](https://linkedin.com/in/gabriel-kaique-881475284) | [GitHub](https://github.com/Kaique-ML)
