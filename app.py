import os, json, secrets
from datetime import datetime
import gradio as gr
from pymongo import MongoClient
from engine import OwnTokenizer, OwnBrainModel

try:
    import spaces
    @spaces.GPU
    def dummy_gpu(x):
        return x
except Exception:
    pass

# 1. MongoDB Connection
MONGO_URI = os.getenv("MONGO_URI")
client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000) if MONGO_URI else None
db = client[os.getenv("DB_NAME", "jilowa_db")] if client else None
keys_col = db["api_keys"] if db is not None else None
logs_col = db["chat_logs"] if db is not None else None

# 2. Load Own Trained Brain
with open("vocab.json", "r", encoding="utf-8") as f:
    vocab = json.load(f)

tokenizer = OwnTokenizer()
tokenizer.stoi = vocab["stoi"]
tokenizer.itos = {int(k): v for k, v in vocab["itos"].items()}
tokenizer.vocab_size = len(tokenizer.stoi)
model = OwnBrainModel.load("own_brain_v1.json")

def create_key_fn(owner_name: str):
    owner = (owner_name or "User").strip()
    new_key = "sk-own-" + secrets.token_hex(16)
    if keys_col is not None:
        keys_col.insert_one({
            "owner": owner,
            "api_key": new_key,
            "requests_count": 0,
            "active": True,
            "created_at": datetime.utcnow()
        })
    return json.dumps({"status": "success", "owner": owner, "api_key": new_key})

def generate_fn(api_key: str, prompt: str):
    token = (api_key or "").replace("Bearer ", "").strip()
    if keys_col is not None:
        key_doc = keys_col.find_one({"api_key": token, "active": True})
        if not key_doc:
            return json.dumps({"error": "Invalid or Missing API Key"})
        keys_col.update_one({"_id": key_doc["_id"]}, {"$inc": {"requests_count": 1}})

    prompt_text = prompt.lower().strip()
    seed_ids = tokenizer.encode(prompt_text) or [0]
    out_ids = model.generate(seed_ids, max_new_tokens=90)
    reply = tokenizer.decode(out_ids).strip()

    if logs_col is not None:
        logs_col.insert_one({
            "api_key": token,
            "prompt": prompt,
            "response": reply,
            "timestamp": datetime.utcnow()
        })
    return json.dumps({"provider": "Jilowa-Own-AI", "model": "own-brain-v1", "output": reply})

with gr.Blocks(title="Jilowa Own AI Provider") as demo:
    gr.Markdown("# Jilowa Own AI Provider Engine (Live)")
    with gr.Tab("1. Create API Key"):
        owner_in = gr.Textbox(label="Owner Name", value="Sumit")
        key_btn = gr.Button("Generate Key")
        key_out = gr.Textbox(label="API Key JSON")
        key_btn.click(create_key_fn, inputs=[owner_in], outputs=[key_out], api_name="create_key")

    with gr.Tab("2. Generate AI Response"):
        key_in = gr.Textbox(label="API Key (sk-own-...)")
        prompt_in = gr.Textbox(label="Prompt", value="tum kaun ho")
        gen_btn = gr.Button("Generate")
        gen_out = gr.Textbox(label="AI Response JSON")
        gen_btn.click(generate_fn, inputs=[key_in, prompt_in], outputs=[gen_out], api_name="generate")

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
