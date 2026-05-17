import os
import torch
import wandb
from datasets import load_from_disk
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig
)
from peft import LoraConfig, TaskType
from trl import SFTTrainer, SFTConfig

# ── Format data as instruction pairs ─────────────────────────────────────────
def format_sample(sample):
    return {
        "text": (
            f"<|system|>\n"
            f"You are a professional customer support agent. "
            f"Write a helpful, empathetic, and concise response to the following support ticket.\n\n"
            f"<|user|>\n{sample['text']}\n\n"
            f"<|assistant|>\n{sample['response']}"
        )
    }

print("Loading dataset...")
data = load_from_disk("./data/processed")
data = data.map(format_sample, remove_columns=[
    "category", "priority", "intent", "flags", "response"
])
split = data.train_test_split(test_size=0.1, seed=42)
print(f"Train: {len(split['train'])} | Eval: {len(split['test'])}")
print(f"\nSample formatted input:\n{split['train'][0]['text'][:300]}...")

# ── Quantization config (4-bit QLoRA) ────────────────────────────────────────
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True
)

print("\nLoading base model...")
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-3B-Instruct",
    quantization_config=bnb_config,
    device_map="auto"
)
model.config.use_cache = False  # required for gradient checkpointing

tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B-Instruct")
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# ── LoRA config ───────────────────────────────────────────────────────────────
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,                            # rank — controls how many params are trained
    lora_alpha=32,                   # scaling factor, keep at 2x rank
    lora_dropout=0.05,
    bias="none",
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"]  # attention layers
)

# ── Training config ───────────────────────────────────────────────────────────
sft_config = SFTConfig(
    output_dir="./models/response_generator",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=4,   # effective batch size = 16
    gradient_checkpointing=True,     # saves VRAM at cost of slight slowdown
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    bf16=True,
    logging_steps=25,
    eval_strategy="steps",
    eval_steps=200,
    save_strategy="steps",
    save_steps=200,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    report_to="wandb",
    run_name="response-generator",

)

# ── Train ─────────────────────────────────────────────────────────────────────
wandb.init(project="ticket-generator", name="llama-3.2-3b-qlora")

trainer = SFTTrainer(

    model=model,
    args=sft_config,
    train_dataset=split["train"],
    eval_dataset=split["test"],
    peft_config=lora_config,
)

print(f"\nTrainable parameters:")
trainer.model.print_trainable_parameters()

print("\nStarting training...")
trainer.train()

# ── Save adapter only (~50MB, not the full 6GB model) ─────────────────────────
print("\nSaving LoRA adapter...")
trainer.model.save_pretrained("./models/response_generator/lora_adapter")
tokenizer.save_pretrained("./models/response_generator/lora_adapter")

# ── Push to HF Hub ────────────────────────────────────────────────────────────
print("Pushing to HF Hub...")
trainer.model.push_to_hub("AnimeshK509/ticket-response-generator-lora")
tokenizer.push_to_hub("AnimeshK509/ticket-response-generator-lora")

wandb.finish()
print("\nDone. Adapter live at: https://huggingface.co/AnimeshK509/ticket-response-generator-lora")
