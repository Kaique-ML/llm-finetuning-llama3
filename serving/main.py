"""FastAPI serving para o modelo fine-tuned (via llama.cpp)."""
from fastapi import FastAPI
from pydantic import BaseModel
from llama_cpp import Llama
import os

app = FastAPI(title="LLM Fine-tuned Serving API")

MODEL_PATH = os.getenv("MODEL_PATH", "model.gguf")
llm = Llama(model_path=MODEL_PATH, n_ctx=2048, n_gpu_layers=-1)


class ChatRequest(BaseModel):
    message: str
    max_tokens: int = 512
    temperature: float = 0.1


@app.post("/chat")
def chat(req: ChatRequest):
    prompt = f"""<|begin_of_text|><|start_header_id|>user<|end_header_id|>
{req.message}<|eot_id|><|start_header_id|>assistant<|end_header_id|>"""

    output = llm(prompt, max_tokens=req.max_tokens, temperature=req.temperature, stop=["<|eot_id|>"])
    return {"response": output["choices"][0]["text"].strip()}


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_PATH}
