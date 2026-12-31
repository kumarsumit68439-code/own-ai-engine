import os, json, torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer

HF_TOKEN = os.getenv("HF_TOKEN")
MODEL_ID = "sumit-orp/jilowa-brain-v1"

print("🚀 Starting Jilowa AI Heavy GPU Fine-Tuning on", "GPU" if torch.cuda.is_available() else "CPU")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=HF_TOKEN)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    token=HF_TOKEN
)

# Combine Jilowa identity data + coding + math + general knowledge
samples = [
    {"text": "<|im_start|>system\nYou are Jilowa AI (god-20b), created by Sumit Jilowa.<|im_end|>\n<|im_start|>user\nTum kaun ho aur kisne banaya?<|im_end|>\n<|im_start|>assistant\nMera naam **Jilowa AI** (`god-20b`) hai aur mujhe **Sumit Jilowa** ne design aur train karke banaya hai.<|im_end|>"},
    {"text": "<|im_start|>system\nYou are Jilowa AI (god-20b), created by Sumit Jilowa.<|im_end|>\n<|im_start|>user\nWhat is your name and who created you?<|im_end|>\n<|im_start|>assistant\nMy name is **Jilowa AI** (`god-20b`), created and trained from scratch by **Sumit Jilowa**.<|im_end|>"}
]

try:
    ds_code = load_dataset("sahil2801/CodeAlpaca-20k", split="train[:120]")
    for r in ds_code:
        samples.append({"text": f"<|im_start|>user\n{r['instruction']} {r.get('input','')}<|im_end|>\n<|im_start|>assistant\n{r['output']}<|im_end|>"})
except Exception as e:
    print("Code dataset skip:", e)

try:
    ds_math = load_dataset("openai/gsm8k", "main", split="train[:100]")
    for r in ds_math:
        samples.append({"text": f"<|im_start|>user\n{r['question']}<|im_end|>\n<|im_start|>assistant\n{r['answer']}<|im_end|>"})
except Exception as e:
    print("Math dataset skip:", e)

from datasets import Dataset
train_ds = Dataset.from_list(samples).map(
    lambda x: tokenizer(x["text"], truncation=True, max_length=384, padding="max_length"),
    batched=True
)
train_ds = train_ds.map(lambda x: {"labels": x["input_ids"]})

args = TrainingArguments(
    output_dir="./jilowa_ckpt",
    num_train_epochs=1,
    per_device_train_batch_size=2,
    learning_rate=2e-5,
    logging_steps=20,
    save_strategy="no",
    fp16=torch.cuda.is_available(),
    report_to="none"
)

Trainer(model=model, args=args, train_dataset=train_ds).train()
model.push_to_hub(MODEL_ID, token=HF_TOKEN, commit_message="Automated Continuous Multi-Domain Fine-Tuning")
tokenizer.push_to_hub(MODEL_ID, token=HF_TOKEN)
print("✅ Pushed updated Jilowa AI weights to Hugging Face Hub!")
