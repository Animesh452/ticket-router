import torch
from datasets import load_from_disk
from transformers import (
    pipeline,
    AutoModelForCausalLM,
    AutoTokenizer
)
from peft import PeftModel
from sklearn.metrics import classification_report
import json

# ── Load test data ─────────────────────────────────────────────────────────────
print("Loading data...")
data = load_from_disk("./data/processed")
split = data.train_test_split(test_size=0.15, seed=42)
test_set = split["test"]
print(f"Test set size: {len(test_set)}")

# ── Classifier evaluation ──────────────────────────────────────────────────────
print("\nLoading classifiers...")
category_pipe = pipeline("text-classification",
                         model="AnimeshK509/ticket-category-classifier", device=-1)
priority_pipe  = pipeline("text-classification",
                          model="AnimeshK509/ticket-priority-classifier", device=-1)

print("Running classifier evaluation...")
y_true_cat, y_pred_cat = [], []
y_true_pri, y_pred_pri = [], []

for i, sample in enumerate(test_set):
    if i % 200 == 0:
        print(f"  {i}/{len(test_set)}...")
    y_true_cat.append(sample["category"])
    y_pred_cat.append(category_pipe(sample["text"])[0]["label"])
    y_true_pri.append(sample["priority"])
    y_pred_pri.append(priority_pipe(sample["text"])[0]["label"])

print("\n" + "="*60)
print("CATEGORY CLASSIFIER RESULTS")
print("="*60)
print(classification_report(y_true_cat, y_pred_cat, digits=3))

print("="*60)
print("PRIORITY CLASSIFIER RESULTS")
print("="*60)
print(classification_report(y_true_pri, y_pred_pri, digits=3))

# Majority class baseline
from collections import Counter
most_common_cat = Counter(y_true_cat).most_common(1)[0][0]
most_common_pri = Counter(y_true_pri).most_common(1)[0][0]
baseline_cat = sum(1 for y in y_true_cat if y == most_common_cat) / len(y_true_cat)
baseline_pri = sum(1 for y in y_true_pri if y == most_common_pri) / len(y_true_pri)
print(f"Majority class baseline — category: {baseline_cat*100:.1f}% | priority: {baseline_pri*100:.1f}%")

# ── Qualitative generation comparison ─────────────────────────────────────────
TEST_TICKETS = [
    "I was charged twice this month and need a refund immediately.",
    "The app crashes every time I try to upload files larger than 10MB on iOS 17.",
    "It would be great if you could add dark mode to the dashboard.",
    "Login button does nothing on Chrome. Cleared cache, still broken.",
    "I haven't received my order and it's been 2 weeks. Order #12345.",
    "Can I change the email address on my account?",
    "Your service has been down for 3 hours and I'm losing business.",
    "I can't reset my password, the reset email never arrives.",
    "Please add an API so we can integrate with our internal tools.",
    "The mobile app is extremely slow since the last update."
]

def generate(model, tokenizer, ticket, label=""):
    prompt = (
        f"<|system|>\nYou are a professional customer support agent. "
        f"Write a helpful, empathetic, and concise response to the following support ticket.\n\n"
        f"<|user|>\n{ticket}\n\n<|assistant|>\n"
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=150,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    return tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    ).strip()

print("\n" + "="*60)
print("LOADING MODELS FOR QUALITATIVE COMPARISON")
print("="*60)

from transformers import BitsAndBytesConfig
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True
)

from huggingface_hub import get_token
hf_token = get_token()

# Base model (no fine-tuning)
print("Loading base Llama...")
base_tokenizer = AutoTokenizer.from_pretrained(
    "meta-llama/Llama-3.2-3B-Instruct", token=hf_token)
base_model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-3B-Instruct",
    quantization_config=bnb_config,
    device_map="auto",
    token=hf_token
)

# Fine-tuned model
print("Loading fine-tuned model...")
ft_model = PeftModel.from_pretrained(base_model,
    "AnimeshK509/ticket-response-generator-lora", token=hf_token)
ft_model.eval()

print("\n" + "="*60)
print("QUALITATIVE COMPARISON: BASE vs FINE-TUNED")
print("="*60)

results = []
for ticket in TEST_TICKETS:
    base_response = generate(base_model, base_tokenizer, ticket)
    ft_response   = generate(ft_model,   base_tokenizer, ticket)
    results.append({
        "ticket":        ticket,
        "base_llama":    base_response,
        "finetuned":     ft_response
    })
    print(f"\nTICKET: {ticket}")
    print(f"\nBASE:   {base_response[:200]}...")
    print(f"\nFINE-TUNED: {ft_response[:200]}...")
    print("-"*60)

# Save results to JSON for README
with open("evaluation/comparison_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nResults saved to evaluation/comparison_results.json")
print("\nEvaluation complete.")
