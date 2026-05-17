from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import torch
import re

app = FastAPI(title="Support Ticket Router")

print("Loading classifiers...")
category_pipe = pipeline(
    "text-classification",
    model="AnimeshK509/ticket-category-classifier",
    device=-1  # CPU
)
priority_pipe = pipeline(
    "text-classification",
    model="AnimeshK509/ticket-priority-classifier",
    device=-1  # CPU
)
print("Classifiers loaded.")

print("Loading generator...")
tokenizer = AutoTokenizer.from_pretrained("AnimeshK509/ticket-response-generator-lora")

base_model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-3B-Instruct",
    torch_dtype=torch.float32,
    device_map="cpu"
)
gen_model = PeftModel.from_pretrained(base_model, "AnimeshK509/ticket-response-generator-lora")
gen_model.eval()
print("Generator loaded.")

# ── Request / Response schemas ────────────────────────────────────────────────
class TicketRequest(BaseModel):
    text: str

class TicketResponse(BaseModel):
    category: str
    category_confidence: float
    priority: str
    priority_confidence: float
    draft_response: str

# ── Clean up placeholder tokens from training data ────────────────────────────
def clean_response(text: str) -> str:
    text = re.sub(r'\{\{.*?\}\}', '[contact support]', text)
    return text.strip()

# ── Inference ─────────────────────────────────────────────────────────────────
@app.post("/classify", response_model=TicketResponse)
async def classify_ticket(req: TicketRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Ticket text cannot be empty")

    # Classification — fast
    cat_result = category_pipe(req.text)[0]
    pri_result = priority_pipe(req.text)[0]

    # Generation — slower on CPU, ~15-30s
    prompt = (
        f"<|system|>\n"
        f"You are a professional customer support agent. "
        f"Write a helpful, empathetic, and concise response to the following support ticket.\n\n"
        f"<|user|>\n{req.text}\n\n"
        f"<|assistant|>\n"
    )
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        outputs = gen_model.generate(
            **inputs,
            max_new_tokens=200,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    draft = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )

    return TicketResponse(
        category=cat_result["label"],
        category_confidence=round(cat_result["score"], 3),
        priority=pri_result["label"],
        priority_confidence=round(pri_result["score"], 3),
        draft_response=clean_response(draft)
    )

@app.get("/health")
def health():
    return {"status": "ok"}