import asyncio, json
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from base_client import get_client, CONFIG

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten to your Netlify domain once deployed
    allow_methods=["*"],
    allow_headers=["*"],
)

class PromptRequest(BaseModel):
    prompt: str
    task_type: str | None = None  # if None -> auto-classify

async def classify_task(prompt: str) -> str:
    # cheap classifier call using Claude - simplified fallback to general_chat
    try:
        classifier_client = get_client("claude")
        result = await classifier_client.generate(
            f"Classify this task into ONE of {list(CONFIG['task_types'].keys())}. "
            f"Reply with only the category name.\nTask: {prompt}"
        )
        text = result.get("content", [{}])[0].get("text", "general_chat").strip().lower()
        return text if text in CONFIG["task_types"] else "general_chat"
    except Exception:
        return "general_chat"

@app.post("/route")
async def route(req: PromptRequest):
    task_type = req.task_type or await classify_task(req.prompt)
    task_cfg = CONFIG["task_types"][task_type]
    provider_key = task_cfg[0] if isinstance(task_cfg, list) else task_cfg["fallback_provider"]
    try:
        client = get_client(provider_key)
        result = await client.generate(req.prompt)
        return {"task_type": task_type, "provider": provider_key, "result": result}
    except Exception as e:
        return {"task_type": task_type, "provider": provider_key, "error": str(e)}

@app.post("/broadcast")
async def broadcast(req: PromptRequest):
    providers = ["openai", "claude", "gemini", "deepseek"]  # or all keys
    async def safe_call(p):
        try:
            return p, await get_client(p).generate(req.prompt)
        except Exception as e:
            return p, {"error": str(e)}
    results = await asyncio.gather(*[safe_call(p) for p in providers])
    return {p: r for p, r in results}
