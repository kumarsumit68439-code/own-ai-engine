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

MONGO_URI = os.getenv("MONGO_URI")
client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000) if MONGO_URI else None
db = client[os.getenv("DB_NAME", "jilowa_db")] if client else None
keys_col = db["api_keys"] if db is not None else None
logs_col = db["chat_logs"] if db is not None else None
know_col = db["custom_knowledge"] if db is not None else None

with open("vocab.json", "r", encoding="utf-8") as f:
    vocab = json.load(f)

tokenizer = OwnTokenizer()
tokenizer.stoi = vocab["stoi"]
tokenizer.itos = {int(k): v for k, v in vocab["itos"].items()}
tokenizer.vocab_size = len(tokenizer.stoi)

model = OwnBrainModel.load("own_brain_v1.json")

if know_col is not None:
    try:
        for item in know_col.find({}, {"_id": 0}):
            model.knowledge_q.append(item["q"])
            model.knowledge_a.append(item["a"])
    except Exception:
        pass
model._rebuild_matrix(tokenizer)

ALLOWED_MODELS = {"ultragods-0.1s", "Sonnet-0.1", "hyper-1s", "god-20b"}
RATE_TRACKER = {}

def check_rate_limit(identifier: str, max_per_min: int = 40) -> bool:
    now = time.time()
    history = [t for t in RATE_TRACKER.get(identifier, []) if now - t < 60]
    if len(history) >= max_per_min:
        return False
    history.append(now)
    RATE_TRACKER[identifier] = history
    return True

def strict_sanitize(val, max_len: int = 800) -> str:
    if not isinstance(val, str):
        return ""
    cleaned = re.sub(r'[\$\{\}\[\]\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', val).strip()
    return cleaned[:max_len]

def verify_firebase_user(id_token: str):
    if not isinstance(id_token, str) or len(id_token) < 50:
        return None
    try:
        import base64
        parts = id_token.split(".")
        if len(parts) != 3:
            return None
        padded = parts[1] + "=" * ((4 - len(parts[1]) % 4) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
        if payload.get("exp", 0) < time.time():
            return None
        uid = strict_sanitize(payload.get("user_id") or payload.get("sub"), 64)
        email = strict_sanitize(payload.get("email"), 100)
        return {"uid": uid, "email": email} if uid else None
    except Exception:
        return None


def auto_connect_user_fn(id_token: str):
    user = verify_firebase_user(id_token)
    if not user:
        return json.dumps({"error": "Authentication Required! Please login first."})
    uid = user["uid"]
    email = user["email"]
    if keys_col is not None:
        existing = keys_col.find_one({"user_uid": {"$eq": uid}, "active": {"$eq": True}})
        if existing:
            return json.dumps({
                "status": "connected",
                "owner": existing.get("owner", "Jilowa Chat"),
                "api_key": existing["api_key"]
            })
        new_key = "sk-own-" + secrets.token_hex(20)
        now_str = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
        owner = email.split("@")[0] if email else "JilowaUser"
        keys_col.insert_one({
            "user_uid": uid, "user_email": email, "owner": owner,
            "api_key": new_key, "requests_count": 0, "prompt_tokens": 0,
            "completion_tokens": 0, "total_tokens": 0, "active": True, "created_at": now_str
        })
        return json.dumps({"status": "created_and_connected", "owner": owner, "api_key": new_key})
    return json.dumps({"error": "Database offline"})

def create_key_fn(id_token: str, owner_name: str):
    user = verify_firebase_user(id_token)
    if not user:
        return json.dumps({"error": "Authentication Required! Please login first."})
    uid = user["uid"]
    if not check_rate_limit(f"create:{uid}", max_per_min=5):
        return json.dumps({"error": "Rate limit exceeded. Wait 1 minute."})

    owner = strict_sanitize(owner_name, max_len=40) or user["email"].split("@")[0]
    if keys_col is not None:
        if keys_col.count_documents({"user_uid": {"$eq": uid}, "active": {"$eq": True}}) >= 3:
            return json.dumps({"error": "Limit reached: Max 3 active API keys per account."})

    new_key = "sk-own-" + secrets.token_hex(20)
    now_str = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    if keys_col is not None:
        keys_col.insert_one({
            "user_uid": uid, "user_email": user["email"], "owner": owner,
            "api_key": new_key, "requests_count": 0, "prompt_tokens": 0,
            "completion_tokens": 0, "total_tokens": 0, "active": True, "created_at": now_str
        })
    return json.dumps({"status": "success", "owner": owner, "api_key": new_key, "created_at": now_str})

def revoke_key_fn(id_token: str, api_key: str):
    user = verify_firebase_user(id_token)
    if not user:
        return json.dumps({"error": "Authentication Required! Please login first."})
    token = strict_sanitize(str(api_key or "").replace("Bearer ", ""), max_len=60)
    if not re.match(r'^sk-own-[a-f0-9]{32,40}$', token):
        return json.dumps({"error": "Invalid API Key format"})
    if keys_col is not None:
        res = keys_col.delete_one({"api_key": {"$eq": token}, "user_uid": {"$eq": user["uid"]}})
        if res.deleted_count == 0:
            return json.dumps({"error": "Key not found or unauthorized"})
    return json.dumps({"status": "revoked", "message": "API Key permanently deleted."})

def check_key_fn(api_key: str):
    token = strict_sanitize(str(api_key or "").replace("Bearer ", ""), max_len=60)
    if not re.match(r'^sk-own-[a-f0-9]{32,40}$', token):
        return json.dumps({"error": "Invalid API Key format"})
    if keys_col is not None:
        doc = keys_col.find_one({"api_key": {"$eq": token}}, {"_id": 0, "api_key": 0, "user_uid": 0})
        if not doc:
            return json.dumps({"error": "API Key not found"})
        recent = list(logs_col.find({"api_key_prefix": {"$eq": token[:14] + "..."}}, {"_id": 0}).sort("_id", -1).limit(8)) if logs_col is not None else []
        return json.dumps({
            "status": "active" if doc.get("active") else "revoked",
            "owner": doc.get("owner"),
            "created_at": doc.get("created_at", "N/A"),
            "requests_count": doc.get("requests_count", 0),
            "prompt_tokens": doc.get("prompt_tokens", 0),
            "completion_tokens": doc.get("completion_tokens", 0),
            "total_tokens": doc.get("total_tokens", 0),
            "recent_logs": recent
        })
    return json.dumps({"error": "Database offline"})

def teach_ai_fn(api_key: str, question: str, answer: str):
    token = strict_sanitize(str(api_key or "").replace("Bearer ", ""), max_len=60)
    if not re.match(r'^sk-own-[a-f0-9]{32,40}$', token):
        return json.dumps({"error": "Invalid API Key format"})
    if keys_col is not None and not keys_col.find_one({"api_key": {"$eq": token}, "active": {"$eq": True}}):
        return json.dumps({"error": "Unauthorized API Key"})
    q_clean = strict_sanitize(question, max_len=200)
    a_clean = strict_sanitize(answer, max_len=1000)
    if not q_clean or not a_clean:
        return json.dumps({"error": "Both question and answer required"})
    model.add_live_knowledge(q_clean, a_clean, tokenizer)
    if know_col is not None:
        know_col.insert_one({"q": q_clean, "a": a_clean, "added_at": datetime.utcnow().isoformat()})
    return json.dumps({"status": "learned", "message": "Knowledge added to god-20b & hyper-1s!"})

def _prepare_inference(api_key: str, prompt: str, model_name: str = "ultragods-0.1s"):
    t_start = time.time()
    token = strict_sanitize(str(api_key or "").replace("Bearer ", ""), max_len=60)
    if not re.match(r'^sk-own-[a-f0-9]{32,40}$', token):
        return None, None, None, "Invalid API Key format"
    if not check_rate_limit(token, max_per_min=45):
        return None, None, None, "Rate limit exceeded"

    selected_model = model_name if model_name in ALLOWED_MODELS else "ultragods-0.1s"
    clean_prompt = strict_sanitize(prompt, max_len=800)
    if not clean_prompt:
        return None, None, None, "Empty prompt"

    history = []
    if keys_col is not None:
        if not keys_col.find_one({"api_key": {"$eq": token}, "active": {"$eq": True}}):
            return None, None, None, "Unauthorized or Revoked API Key"
    if logs_col is not None:
        history = list(logs_col.find({"api_key_prefix": {"$eq": token[:14] + "..."}}, {"_id": 0, "prompt": 1}).sort("_id", -1).limit(3))
        history.reverse()

    reply = model.reason_and_reply(clean_prompt, tokenizer, history=history, model_name=selected_model)
    latency_ms = int((time.time() - t_start) * 1000)

    p_tokens = max(len(tokenizer.tokenize(clean_prompt)), 1)
    c_tokens = max(len(tokenizer.tokenize(reply)), 1)
    t_tokens = p_tokens + c_tokens

    if keys_col is not None:
        keys_col.update_one(
            {"api_key": {"$eq": token}},
            {"$inc": {"requests_count": 1, "prompt_tokens": p_tokens, "completion_tokens": c_tokens, "total_tokens": t_tokens}}
        )
    if logs_col is not None:
        logs_col.insert_one({
            "api_key_prefix": token[:14] + "...",
            "model": selected_model,
            "prompt": clean_prompt[:80],
            "prompt_tokens": p_tokens,
            "completion_tokens": c_tokens,
            "total_tokens": t_tokens,
            "latency_ms": latency_ms,
            "timestamp": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
        })

    usage = {"prompt_tokens": p_tokens, "completion_tokens": c_tokens, "total_tokens": t_tokens, "latency_ms": latency_ms}
    return reply, usage, selected_model, None

def generate_fn(api_key: str, prompt: str, model_name: str = "ultragods-0.1s"):
    reply, usage, used_model, err = _prepare_inference(api_key, prompt, model_name)
    if err:
        return json.dumps({"error": err})
    return json.dumps({
        "provider": "Jilowa-Own-AI",
        "model": used_model,
        "output": reply,
        "usage": usage
    })

def stream_generate_fn(api_key: str, prompt: str, model_name: str = "ultragods-0.1s"):
    reply, usage, used_model, err = _prepare_inference(api_key, prompt, model_name)
    if err:
        yield json.dumps({"error": err, "done": True})
        return

    # Ultra-fast chunking: 8 words per burst with 0.004s delay (<1s for chat, <3s for big code!)
    words = re.findall(r'\S+\s*', reply)
    step = 16 if used_model == "ultragods-0.1s" else (8 if used_model == "hyper-1s" else 4)
    delay = 0.001 if used_model == "ultragods-0.1s" else (0.004 if used_model == "hyper-1s" else 0.015)
    chunks = [''.join(words[i:i+step]) for i in range(0, len(words), step)] or [reply]

    acc = ""
    for idx, ch in enumerate(chunks):
        acc += ch
        is_last = (idx == len(chunks) - 1)
        payload = {
            "provider": "Jilowa-Own-AI",
            "model": used_model,
            "delta": ch,
            "output": acc,
            "done": is_last
        }
        if is_last:
            payload["usage"] = usage
        yield json.dumps(payload)
        if not is_last:
            time.sleep(delay)

with gr.Blocks(title="Jilowa Own AI Engine (god-20b & hyper-1s)") as demo:
    gr.Markdown("# Jilowa Own AI Engine — Models: `god-20b` & `hyper-1s`")
    with gr.Tab("Auto Connect"):
        ac_in = gr.Textbox()
        ac_btn = gr.Button("Connect")
        ac_out = gr.Textbox()
        ac_btn.click(auto_connect_user_fn, inputs=[ac_in], outputs=[ac_out], api_name="auto_connect")
    with gr.Tab("Create Key"):
        t_in, o_in = gr.Textbox(), gr.Textbox()
        k_btn = gr.Button("Create")
        k_out = gr.Textbox()
        k_btn.click(create_key_fn, inputs=[t_in, o_in], outputs=[k_out], api_name="create_key")
    with gr.Tab("Revoke Key"):
        rt_in, rk_in = gr.Textbox(), gr.Textbox()
        r_btn = gr.Button("Revoke")
        r_out = gr.Textbox()
        r_btn.click(revoke_key_fn, inputs=[rt_in, rk_in], outputs=[r_out], api_name="revoke_key")
    with gr.Tab("Check Key"):
        c_in = gr.Textbox()
        c_btn = gr.Button("Check")
        c_out = gr.Textbox()
        c_btn.click(check_key_fn, inputs=[c_in], outputs=[c_out], api_name="check_key")
    with gr.Tab("Teach AI"):
        tk_in, tq_in, ta_in = gr.Textbox(), gr.Textbox(), gr.Textbox()
        t_btn = gr.Button("Teach")
        t_out = gr.Textbox()
        t_btn.click(teach_ai_fn, inputs=[tk_in, tq_in, ta_in], outputs=[t_out], api_name="teach_ai")
    with gr.Tab("Generate"):
        k_in, p_in = gr.Textbox(), gr.Textbox()
        m_in = gr.Textbox(value="ultragods-0.1s")
        g_btn = gr.Button("Generate")
        g_out = gr.Textbox()
        g_btn.click(generate_fn, inputs=[k_in, p_in, m_in], outputs=[g_out], api_name="generate")
    with gr.Tab("Stream Generate"):
        sk_in, sp_in = gr.Textbox(), gr.Textbox()
        sm_in = gr.Textbox(value="ultragods-0.1s")
        sg_btn = gr.Button("Stream")
        sg_out = gr.Textbox()
        sg_btn.click(stream_generate_fn, inputs=[sk_in, sp_in, sm_in], outputs=[sg_out], api_name="stream_generate")


from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn, uuid, time as _time

api_app = FastAPI(title="Jilowa Own AI API")
api_app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@api_app.get("/health")
def health():
    return {"status": "ok", "models": list(ALLOWED_MODELS)}

@api_app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [{"id": m, "object": "model", "owned_by": "sumit-jilowa"} for m in ALLOWED_MODELS]
    }

@api_app.post("/v1/chat/completions")
async def openai_chat_completions(req: Request):
    auth = req.headers.get("authorization", "")
    if not auth.startswith("Bearer ") or len(auth.split(" ", 1)[1].strip()) < 6:
        raise HTTPException(status_code=401, detail="Invalid or missing Bearer sk-own-... API key")
    body = await req.json()
    m_req = str(body.get("model", "ultragods-0.1s"))
    model_name = "Sonnet-0.1" if m_req.lower() == "sonnet-0.1" else (m_req if m_req in ALLOWED_MODELS else "ultragods-0.1s")
    msgs = body.get("messages", [])
    prompt = ""
    history = []
    for m in msgs:
        if m.get("role") == "user":
            if prompt:
                history.append({"prompt": prompt})
            prompt = str(m.get("content", ""))
    if not prompt:
        raise HTTPException(status_code=400, detail="Missing user message")
    t0 = _time.time()
    reply = brain.reason_and_reply(prompt, tokenizer, history=history, model_name=model_name)
    latency_ms = int((_time.time() - t0) * 1000)
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(_time.time()),
        "model": model_name,
        "latency_ms": latency_ms,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": reply},
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": len(prompt.split()),
            "completion_tokens": len(reply.split()),
            "total_tokens": len(prompt.split()) + len(reply.split())
        }
    }

app_mounted = gr.mount_gradio_app(api_app, demo, path="/")


from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn, uuid, time as _time

api_app = FastAPI(title="Jilowa Own AI API")
api_app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@api_app.get("/health")
def health():
    return {"status": "ok", "models": list(ALLOWED_MODELS)}

@api_app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [{"id": m, "object": "model", "owned_by": "sumit-jilowa"} for m in ALLOWED_MODELS]
    }

@api_app.post("/v1/chat/completions")
async def openai_chat_completions(req: Request):
    auth = req.headers.get("authorization", "")
    if not auth.startswith("Bearer ") or len(auth.split(" ", 1)[1].strip()) < 6:
        raise HTTPException(status_code=401, detail="Invalid or missing Bearer sk-own-... API key")
    body = await req.json()
    m_req = str(body.get("model", "ultragods-0.1s"))
    model_name = "Sonnet-0.1" if m_req.lower() == "sonnet-0.1" else (m_req if m_req in ALLOWED_MODELS else "ultragods-0.1s")
    msgs = body.get("messages", [])
    prompt = ""
    history = []
    for m in msgs:
        if m.get("role") == "user":
            if prompt:
                history.append({"prompt": prompt})
            prompt = str(m.get("content", ""))
    if not prompt:
        raise HTTPException(status_code=400, detail="Missing user message")
    t0 = _time.time()
    reply = brain.reason_and_reply(prompt, tokenizer, history=history, model_name=model_name)
    latency_ms = int((_time.time() - t0) * 1000)
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(_time.time()),
        "model": model_name,
        "latency_ms": latency_ms,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": reply},
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": len(prompt.split()),
            "completion_tokens": len(reply.split()),
            "total_tokens": len(prompt.split()) + len(reply.split())
        }
    }

app = gr.mount_gradio_app(api_app, demo, path="/")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
