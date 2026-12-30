import os, re, time, json, secrets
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

# 1. MongoDB Secure Connection
MONGO_URI = os.getenv("MONGO_URI")
client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000) if MONGO_URI else None
db = client[os.getenv("DB_NAME", "jilowa_db")] if client else None
keys_col = db["api_keys"] if db is not None else None
logs_col = db["chat_logs"] if db is not None else None

# 2. Load Trained Brain
with open("vocab.json", "r", encoding="utf-8") as f:
    vocab = json.load(f)

tokenizer = OwnTokenizer()
tokenizer.stoi = vocab["stoi"]
tokenizer.itos = {int(k): v for k, v in vocab["itos"].items()}
tokenizer.vocab_size = len(tokenizer.stoi)
model = OwnBrainModel.load("own_brain_v1.json")

# In-memory Rate Limiter (Anti-Bot / Anti-Spam)
RATE_TRACKER = {}

def check_rate_limit(identifier: str, max_per_min: int = 15):
    now = time.time()
    history = [t for t in RATE_TRACKER.get(identifier, []) if now - t < 60]
    if len(history) >= max_per_min:
        return False
    history.append(now)
    RATE_TRACKER[identifier] = history
    return True

def sanitize_text(val: str, max_len: int = 200) -> str:
    # Prevent NoSQL operators ($where, $ne) & control characters
    cleaned = re.sub(r'[\$\{\}\[\]\x00-\x1f\x7f]', '', str(val or "")).strip()
    return cleaned[:max_len]

def create_key_fn(owner_name: str):
    owner = sanitize_text(owner_name, max_len=40) or "Developer"
    if not check_rate_limit(f"create:{owner.lower()}", max_per_min=5):
        return json.dumps({"error": "Rate limit exceeded. Try again after 1 minute."})

    new_key = "sk-own-" + secrets.token_hex(20)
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
    # Strict API Key Format Validation (Prevents NoSQL Injection)
    token = str(api_key or "").replace("Bearer ", "").strip()
    if not re.match(r'^sk-own-[a-f0-9]{32,40}$', token):
        return json.dumps({"error": "Invalid API Key format"})

    if not check_rate_limit(token, max_per_min=20):
        return json.dumps({"error": "Rate limit exceeded (20 req/min)"})

    clean_prompt = sanitize_text(prompt, max_len=300)
    if not clean_prompt:
        return json.dumps({"error": "Empty or invalid prompt"})

    if keys_col is not None:
        key_doc = keys_col.find_one({"api_key": {"$eq": token}, "active": True})
        if not key_doc:
            return json.dumps({"error": "Unauthorized or Revoked API Key"})
        keys_col.update_one({"_id": key_doc["_id"]}, {"$inc": {"requests_count": 1}})

    seed_ids = tokenizer.encode(clean_prompt.lower()) or [0]
    out_ids = model.generate(seed_ids, max_new_tokens=60)
    reply = tokenizer.decode(out_ids).strip()

    if logs_col is not None:
        logs_col.insert_one({
            "api_key_prefix": token[:14] + "...",
            "prompt": clean_prompt,
            "response": reply,
            "timestamp": datetime.utcnow()
        })

    return json.dumps({
        "provider": "Jilowa-Own-AI",
        "model": "own-brain-v1",
        "output": reply
    })

with gr.Blocks(title="Jilowa Own AI Engine") as demo:
    gr.Markdown("# Jilowa Own AI Engine (Protected)")
    with gr.Tab("Create Key"):
        o_in = gr.Textbox(label="Owner")
        k_btn = gr.Button("Create")
        k_out = gr.Textbox(label="Output")
        k_btn.click(create_key_fn, inputs=[o_in], outputs=[k_out], api_name="create_key")
    with gr.Tab("Generate"):
        k_in = gr.Textbox(label="Key")
        p_in = gr.Textbox(label="Prompt")
        g_btn = gr.Button("Generate")
        g_out = gr.Textbox(label="Response")
        g_btn.click(generate_fn, inputs=[k_in, p_in], outputs=[g_out], api_name="generate")

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
