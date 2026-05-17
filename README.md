# 🎫 Support Ticket Router + Responder

An end-to-end ML system that takes a raw customer support ticket and automatically outputs a category, priority level, and a professional draft response — ready for a human agent to review and send.

**Live demo:** https://huggingface.co/spaces/AnimeshK509/ticket-router

---

## What It Does

Paste any support ticket. The system returns:

| Output | Example |
|---|---|
| **Category** | Billing (92.9% confidence) |
| **Priority** | 🟡 Medium (99.0% confidence) |
| **Draft response** | Full professional reply, editable before sending |

The human agent stays in the loop — they review and send. The system handles the first-pass triage and drafting that would otherwise take 2–3 minutes per ticket.

---

## Architecture

```
[Ticket text]
      ↓
[DistilBERT Classifier]
      → Category: billing / technical / feature_request / bug
      → Priority: low / medium / high / critical
      ↓
[Llama 3.2 3B + LoRA Adapter]
      → Draft response
      ↓
[Gradio UI — classification card + editable draft]
```

Two independent models chained together:
1. **Fine-tuned DistilBERT** (66M params) for fast, consistent classification
2. **Llama 3.2 3B with QLoRA adapter** (3B params, 4-bit quantized) for response generation

---

## Models

| Model | HF Hub | Size |
|---|---|---|
| Category classifier | [AnimeshK509/ticket-category-classifier](https://huggingface.co/AnimeshK509/ticket-category-classifier) | 268MB |
| Priority classifier | [AnimeshK509/ticket-priority-classifier](https://huggingface.co/AnimeshK509/ticket-priority-classifier) | 268MB |
| Response generator (LoRA adapter) | [AnimeshK509/ticket-response-generator-lora](https://huggingface.co/AnimeshK509/ticket-response-generator-lora) | 37MB |

---

## Training Data

**Bitext Customer Support LLM Training Dataset**
- Source: `bitext/Bitext-customer-support-llm-chatbot-training-dataset`
- 26,872 samples across 27 intent categories
- Mapped to 4 categories and 4 priority levels

**Category mapping:**
```
billing         → cancel_order, get_refund, payment_issue, check_invoice, ...
technical       → app_crash, delivery_issue, installation_support, ...
feature_request → change_shipping_address, newsletter_subscription, ...
bug             → login_issue, registration_problems, recover_password, ...
```

**Priority assignment (intent-based):**
```
critical → login_issue, recover_password, registration_problems, app_crash
high     → get_refund, payment_issue, delivery_issue, complaint
medium   → cancel_order, track_order, check_invoice, place_order
low      → newsletter_subscription, edit_account, delivery_options, review
```

**Final distribution:**
```
Category: billing 37.0% | feature_request 25.9% | bug 22.3% | technical 14.9%
Priority: low 40.7% | medium 33.4% | high 18.4% | critical 7.4%
```

---

## Evaluation Results

### Classifier (held-out test set — 4,031 samples)

**Category Classifier:**
```
              precision  recall  f1-score  support
billing          0.999   0.999     0.999     1510
bug              0.999   0.998     0.999      906
feature_request  0.999   0.997     0.998     1057
technical        0.998   1.000     0.999      558

accuracy                           0.999     4031
macro avg        0.999   0.999     0.999     4031
```

**Priority Classifier:**
```
              precision  recall  f1-score  support
critical         0.993   1.000     0.997      287
high             0.997   1.000     0.999      742
low              0.999   0.997     0.998     1657
medium           0.999   0.999     0.999     1345

accuracy                           0.999     4031
macro avg        0.997   0.999     0.998     4031
```

**vs. Majority class baseline:**
```
Category baseline (always predict "billing"): 36.9%
Priority baseline (always predict "low"):     41.1%
Fine-tuned model:                             99.9%
```

### Response Generator — Qualitative Comparison

Base Llama 3.2 3B vs fine-tuned on 10 held-out tickets:

| Ticket | Base Llama | Fine-tuned |
|---|---|---|
| "Charged twice, need refund immediately" | Directs to `{{Customer Support Phone Number}}` placeholder | Asks for order/invoice number to initiate refund directly |
| "App crashes uploading >10MB on iOS 17" | Suggests checking storage, vague next steps | Numbered troubleshooting steps: check storage → update app → clear cache |
| "Service down 3 hours, losing business" | Asks for order number (wrong ask for an outage) | Acknowledges urgency, offers goodwill gesture, no irrelevant asks |
| "Can't reset password, email never arrives" | Leaks `{{Customer Support Email}}` placeholder | Asks for username to locate account and initiate reset directly |
| "Please add an API for integrations" | Hallucinated step-by-step "how to add an API" as if feature exists | Correctly treats as feature request, asks for details to pass to product team |

**Key differences after fine-tuning:**
- No template placeholder leakage (`{{Website URL}}`, `{{Customer Support Phone Number}}`)
- Asks for the *right* information per ticket type (order number for billing, username for account issues)
- Correctly distinguishes feature requests from how-to questions
- More structured responses with numbered steps for technical issues

---

## Why Fine-Tuning (Not Just Prompting)

| Problem with prompt-only | How fine-tuning fixes it |
|---|---|
| Inconsistent classification on ambiguous tickets | Model learns the exact taxonomy from 26k labeled examples |
| Template placeholders bleed through in responses | Model learns clean response patterns from training data |
| Every ticket = expensive frontier API call | 3B model runs cheaply at inference |
| Slow for real-time triage | DistilBERT classifies in ~50ms |
| Prompt changes break behavior | Weights are fixed, behavior is stable |

---

## Tech Stack

| Component | Tool |
|---|---|
| Classifier | `distilbert-base-uncased` fine-tuned via HuggingFace `Trainer` |
| Generator | `meta-llama/Llama-3.2-3B-Instruct` + QLoRA via `peft` + `trl` |
| Quantization | `bitsandbytes` 4-bit NF4 (cuts VRAM from ~14GB to ~6GB) |
| Experiment tracking | Weights & Biases |
| Frontend | Gradio (Python-only, zero HTML/CSS) |
| Model hosting | Hugging Face Hub |
| Training compute | ASU Sol Supercomputer (A100 40GB via SLURM) |
| Deployment | Hugging Face Spaces (free tier) |

---

## Training Details

**Classifier (DistilBERT):**
- 5 epochs, batch size 32, lr 2e-5 with warmup
- Training time: ~15 minutes on A100
- Best model selected by F1 macro on validation set

**Generator (Llama 3.2 3B QLoRA):**
- LoRA rank r=16, alpha=32, target modules: q/k/v/o_proj
- 3 epochs, effective batch size 16 (4 × gradient accumulation 4)
- lr 2e-4 with cosine schedule, gradient checkpointing enabled
- Training time: ~2.1 hours on A100
- Only 0.6% of parameters trained (~20M of 3.2B)
- Adapter size: 37MB vs 6GB for full model

---

## Known Limitations

- **Priority labels are intent-based, not human-annotated.** Real production systems would use ticket history and agent feedback to assign priority. The current labels are a reasonable proxy but won't generalize perfectly to new domains.
- **Category boundary ambiguity.** "Add to cart button doesn't work" can be classified as billing or bug depending on context. The model reflects ambiguity in the training data.
- **Template placeholders.** The Bitext training data contains `{{Order Number}}`, `{{Website URL}}` style tokens. Fine-tuning reduces but doesn't eliminate these — a post-processing step strips remaining placeholders at inference.
- **CPU inference is slow.** Response generation takes 30–60 seconds on HF Spaces free tier CPU. Acceptable for a demo; a production deployment would use a GPU endpoint.

---

## What I'd Do With More Time

- **Real priority labels** — collect human annotations from actual support agents on a sample of tickets
- **RLHF loop** — add thumbs up/down on draft responses, collect preference data, run DPO (Direct Preference Optimization) to improve response quality
- **Confidence thresholds** — flag low-confidence classifications for human review rather than showing a potentially wrong label
- **Streaming responses** — Gradio supports streaming generation so the draft appears token by token instead of waiting 30s

---

## Project Structure

```
ticket-router/
├── data/
│   └── prepare_data.py          # dataset download + label synthesis
├── training/
│   ├── train_classifier.py      # DistilBERT fine-tuning
│   ├── train_generator.py       # Llama QLoRA fine-tuning
│   └── job_*.sh                 # SLURM scripts for ASU Sol
├── app/
│   ├── main.py                  # FastAPI backend
│   └── gradio_app.py            # Gradio frontend (deployed to HF Spaces)
├── evaluation/
│   └── eval.py                  # classifier metrics + qualitative comparison
└── requirements.txt
```

---

## Learning Outcomes

Through this project I gained hands-on experience with:

- **QLoRA / LoRA** — parameter-efficient fine-tuning, rank vs alpha tradeoffs, adapter vs full weight saving
- **Instruction tuning** — formatting data for generative fine-tuning, chat templates, system prompts
- **Discriminative vs generative models** — when to use each, how to evaluate each differently
- **MLOps** — experiment tracking with W&B, model versioning on HF Hub, SLURM job scheduling on an HPC cluster
- **Inference pipeline design** — chaining two models, latency tradeoffs, CPU vs GPU inference
- **Gradio + HF Spaces deployment** — Python-only frontend, CI/CD via git push