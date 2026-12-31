import os, re, time, json, uuid, secrets
from datetime import datetime
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pymongo import MongoClient
from engine import OwnTokenizer, OwnBrainModel

app = FastAPI(title="Jilowa Own AI Engine", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MONGO_URI = os.getenv("MONGO_URI")
client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=4000) if MONGO_URI else None
db = client[os.getenv("DB_NAME", "jilowa_db")] if client else None
keys_col = db["api_keys"] if db is not None else None
logs_col = db["chat_logs"] if db is not None else None

tokenizer = OwnTokenizer()
if os.path.exists("vocab.json"):
    with open("vocab.json", "r", encoding="utf-8") as f:
        v = json.load(f)
        tokenizer.stoi = v.get("stoi", {})
        tokenizer.itos = {int(k): val for k, val in v.get("itos", {}).items()}
        tokenizer.vocab_size = len(tokenizer.stoi)

brain = OwnBrainModel.load("own_brain_v1.json")
ALLOWED_MODELS = {"ultragods-0.1s", "Sonnet-0.1", "hyper-1s", "god-20b"}

def normalize_model(m: str) -> str:
    raw = str(m or "ultragods-0.1s").strip()
    if raw.lower() == "sonnet-0.1":
        return "Sonnet-0.1"
    return raw if raw in ALLOWED_MODELS else "ultragods-0.1s"

@app.get("/", response_class=HTMLResponse)
def root():
    return "<h2>Jilowa Own AI Engine (ultragods-0.1s · Sonnet-0.1 · hyper-1s · god-20b) — LIVE</h2>"

@app.get("/health")
def health():
    return {"status": "ok", "models": sorted(list(ALLOWED_MODELS))}

@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [{"id": m, "object": "model", "owned_by": "sumit-jilowa"} for m in sorted(ALLOWED_MODELS)]
    }

@app.post("/v1/chat/completions")
async def chat_completions(req: Request):
    auth = req.headers.get("authorization", "")
    if not auth.startswith("Bearer ") or len(auth.split(" ", 1)[1].strip()) < 5:
        raise HTTPException(status_code=401, detail="Invalid or missing Bearer API key")
    token = auth.split(" ", 1)[1].strip()

    if keys_col is not None and not token.startswith("sk-own-demo"):
        kdoc = keys_col.find_one({"api_key": token, "active": True})
        if kdoc:
            keys_col.update_one({"_id": kdoc["_id"]}, {"$inc": {"requests_count": 1}})

    body = await req.json()
    model_name = normalize_model(body.get("model", "ultragods-0.1s"))
    msgs = body.get("messages", [])
    prompt, history = "", []
    for item in msgs:
        if item.get("role") == "user":
            if prompt:
                history.append({"prompt": prompt})
            prompt = str(item.get("content", ""))
    if not prompt:
        raise HTTPException(status_code=400, detail="Missing user message")

    t0 = time.time()
    reply = brain.reason_and_reply(prompt, tokenizer, history=history, model_name=model_name)
    latency_ms = int((time.time() - t0) * 1000)

    if logs_col is not None:
        try:
            logs_col.insert_one({
                "api_key": token[:14] + "...",
                "model": model_name,
                "prompt": prompt[:500],
                "response": reply[:1000],
                "latency_ms": latency_ms,
                "timestamp": datetime.utcnow()
            })
        except Exception:
            pass

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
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

@app.post("/gradio_api/call/predict")
@app.post("/call/predict")
async def compat_predict(req: Request):
    body = await req.json()
    data = body.get("data", [])
    prompt = str(data[0]) if len(data) > 0 else ""
    model_name = normalize_model(data[1] if len(data) > 1 else "ultragods-0.1s")
    reply = brain.reason_and_reply(prompt, tokenizer, model_name=model_name)
    return {"event_id": uuid.uuid4().hex[:10], "output": reply}
