from datasets import load_dataset
from collections import Counter

CATEGORY_MAP = {
    "billing":         ["cancel_order", "change_order", "get_refund",
                        "payment_issue", "check_invoice", "check_payment_methods",
                        "check_cancellation_fee", "track_refund",
                        "get_invoice", "check_refund_policy"],
    "technical":       ["app_crash", "delivery_issue", "installation_support",
                        "contact_human_agent", "check_invoices",
                        "delivery_period", "complaint", "contact_customer_service"],
    "feature_request": ["change_shipping_address", "set_up_shipping_address",
                        "newsletter_subscription", "edit_account", "delete_account",
                        "delivery_options", "review"],
    "bug":             ["registration_problems", "login_issue", "recover_password",
                        "track_order", "switch_account", "place_order", "create_account"]
}

# Priority by intent — more realistic than keyword matching on templated text
INTENT_PRIORITY = {
    # Critical — account access completely blocked or service down
    "login_issue":              "critical",
    "recover_password":         "critical",
    "registration_problems":    "critical",
    "app_crash":                "critical",

    # High — money or order fulfillment at risk
    "get_refund":               "high",
    "payment_issue":            "high",
    "check_cancellation_fee":   "high",
    "track_refund":             "high",
    "delivery_issue":           "high",
    "complaint":                "high",

    # Medium — something is wrong but not immediately blocking
    "cancel_order":             "medium",
    "change_order":             "medium",
    "track_order":              "medium",
    "check_invoice":            "medium",
    "get_invoice":              "medium",
    "installation_support":     "medium",
    "switch_account":           "medium",
    "place_order":              "medium",
    "delivery_period":          "medium",
    "contact_human_agent":      "medium",

    # Low — general questions, account preferences, feature requests
    "check_payment_methods":    "low",
    "check_refund_policy":      "low",
    "check_invoices":           "low",
    "change_shipping_address":  "low",
    "set_up_shipping_address":  "low",
    "newsletter_subscription":  "low",
    "edit_account":             "low",
    "delete_account":           "low",
    "delivery_options":         "low",
    "review":                   "low",
    "create_account":           "low",
    "contact_customer_service": "low",
}

INTENT_TO_CATEGORY = {}
for cat, intents in CATEGORY_MAP.items():
    for intent in intents:
        INTENT_TO_CATEGORY[intent] = cat

def process_sample(sample):
    intent = sample["intent"]
    return {
        "text":     sample["instruction"],
        "response": sample["response"],
        "category": INTENT_TO_CATEGORY.get(intent, "technical"),
        "priority": INTENT_PRIORITY.get(intent, "low"),
        "intent":   intent
    }

print("Loading dataset...")
dataset = load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset")

print("Processing samples...")
processed = dataset["train"].map(process_sample)
processed.save_to_disk("./data/processed")

print(f"\nTotal samples: {len(processed)}")

print(f"\nCategory distribution:")
for cat, count in Counter(processed["category"]).most_common():
    pct = count / len(processed) * 100
    print(f"  {cat}: {count} ({pct:.1f}%)")

print(f"\nPriority distribution:")
for pri, count in Counter(processed["priority"]).most_common():
    pct = count / len(processed) * 100
    print(f"  {pri}: {count} ({pct:.1f}%)")

print(f"\nSample record:")
print(processed[0])