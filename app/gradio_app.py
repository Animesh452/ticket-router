import gradio as gr
from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch
import re

# ── Load models ───────────────────────────────────────────────────────────────
print("Loading classifiers...")
category_pipe = pipeline("text-classification",
                         model="AnimeshK509/ticket-category-classifier", device=-1)
priority_pipe  = pipeline("text-classification",
                          model="AnimeshK509/ticket-priority-classifier", device=-1)

print("Loading generator...")
tokenizer  = AutoTokenizer.from_pretrained("AnimeshK509/ticket-response-generator-lora")
base_model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-3B-Instruct",
    dtype=torch.float32,
    device_map="cpu"
)
gen_model = PeftModel.from_pretrained(base_model, "AnimeshK509/ticket-response-generator-lora")
gen_model.eval()
print("All models loaded.")

PRIORITY_EMOJI = {"critical": "🔴", "high": "🟠", "medium": "🟡", "low": "🟢"}

def clean_response(text: str) -> str:
    return re.sub(r'\{\{.*?\}\}', '[contact support]', text).strip()

# ── Core function ─────────────────────────────────────────────────────────────
def process_ticket(ticket_text):
    if not ticket_text.strip():
        return "Please enter a ticket.", "", ""

    # Classify
    cat = category_pipe(ticket_text)[0]
    pri = priority_pipe(ticket_text)[0]

    category_display = f"**{cat['label'].replace('_', ' ').title()}** — {cat['score']*100:.1f}% confidence"
    priority_display = f"{PRIORITY_EMOJI[pri['label']]} **{pri['label'].title()}** — {pri['score']*100:.1f}% confidence"

    # Generate
    prompt = (
        f"<|system|>\nYou are a professional customer support agent. "
        f"Write a helpful, empathetic, and concise response to the following support ticket.\n\n"
        f"<|user|>\n{ticket_text}\n\n<|assistant|>\n"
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

    return category_display, priority_display, clean_response(draft)

# ── UI ────────────────────────────────────────────────────────────────────────
with gr.Blocks(title="Support Ticket Router") as demo:
    gr.Markdown("# 🎫 Support Ticket Router + Responder")
    gr.Markdown("Paste a customer support ticket. Get instant classification and a draft response.")

    with gr.Row():
        with gr.Column(scale=1):
            ticket_input = gr.Textbox(
                label="Customer Ticket",
                placeholder="Paste ticket text here...",
                lines=6
            )
            submit_btn = gr.Button("Analyze Ticket", variant="primary")
            gr.Examples(
                examples=[
                    ["I was charged twice this month and need a refund immediately."],
                    ["The app crashes every time I try to upload files larger than 10MB on iOS 17."],
                    ["It would be great if you could add dark mode to the dashboard."],
                    ["Login button does nothing on Chrome. Cleared cache, still broken."]
                ],
                inputs=ticket_input
            )

        with gr.Column(scale=1):
            category_out = gr.Markdown(label="Category")
            priority_out  = gr.Markdown(label="Priority")
            draft_out     = gr.Textbox(label="Draft Response (editable)", lines=10)

    submit_btn.click(
        fn=process_ticket,
        inputs=ticket_input,
        outputs=[category_out, priority_out, draft_out]
    )

demo.launch()