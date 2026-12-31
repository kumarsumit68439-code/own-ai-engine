import os, json, secrets
from datetime import datetime
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pymongo import MongoClient
from dotenv import load_dotenv
from engine import OwnTokenizer, OwnBrainModel

load_dotenv()

app = FastAPI(title="Own AI Provider Engine")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# MongoDB Setup
MONGO_URI = os.getenv("MONGO_URI")
client = MongoClient(MONGO_URI) if MONGO_URI else None
db = client[os.getenv("DB_NAME", "own_ai_provider")] if client else None
keys_col = db["api_keys"] if db is not None else None
logs_col = db["chat_logs"] if db is not None else None

# Load Own Trained Brain
with open("vocab.json", "r", encoding="utf-8") as f:
    vocab = json.load(f)

tokenizer = OwnTokenizer()
tokenizer.stoi = vocab["stoi"]
tokenizer.itos = {int(k): v for k, v in vocab["itos"].items()}
tokenizer.vocab_size = len(tokenizer.stoi)

model = OwnBrainModel.load("own_brain_v1.json")

class KeyCreateReq(BaseModel):
    owner_name: str

class ChatReq(BaseModel):
    prompt: str

@app.get("/")
async def home():
    return {"status": "live", "engine": "Pure-NumPy-Own-Brain-v1"}

@app.post("/v1/create-key")
async def create_api_key(req: KeyCreateReq):
    new_key = "sk-own-" + secrets.token_hex(16)
    if keys_col is not None:
        keys_col.insert_one({
            "owner": req.owner_name,
            "api_key": new_key,
            "requests_count": 0,
            "active": True,
            "created_at": datetime.utcnow()
        })
    return {"status": "success", "owner": req.owner_name, "api_key": new_key}

@app.post("/v1/generate")
async def generate(req: ChatReq, authorization: str = Header(None)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing API Key")
    
    token = authorization.split(" ")[1]
    if keys_col is not None:
        key_doc = keys_col.find_one({"api_key": token, "active": True})
        if not key_doc:
            raise HTTPException(status_code=401, detail="Invalid API Key")
        keys_col.update_one({"_id": key_doc["_id"]}, {"$inc": {"requests_count": 1}})

    prompt_text = f"User: {req.prompt.lower().strip()}\nAI:"
    seed_ids = tokenizer.encode(prompt_text)
    if not seed_ids:
        seed_ids = [0]

    out_ids = model.generate(seed_ids, max_new_tokens=90)
    reply = tokenizer.decode(out_ids).strip()

    if logs_col is not None:
        logs_col.insert_one({
            "api_key": token,
            "prompt": req.prompt,
            "response": reply,
            "timestamp": datetime.utcnow()
        })

    return {
        "provider": "Own-AI-Provider",
        "model": "own-brain-v1",
        "output": reply
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 8000)))


from fastapi import Request, HTTPException
import uuid, time as _time

@app.post("/v1/chat/completions")
async def v1_chat_completions(req: Request):
    auth = req.headers.get("authorization", "")
    if not auth.startswith("Bearer ") or len(auth.split(" ", 1)[1].strip()) < 6:
        raise HTTPException(status_code=401, detail="Invalid or missing Bearer sk-own-... API key")
    body = await req.json()
    m_req = str(body.get("model", "ultragods-0.1s"))
    model_name = "Sonnet-0.1" if m_req.lower() == "sonnet-0.1" else (m_req if m_req in {"ultragods-0.1s", "Sonnet-0.1", "hyper-1s", "god-20b"} else "ultragods-0.1s")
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
    reply = model.reason_and_reply(prompt, tokenizer, history=history, model_name=model_name)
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
