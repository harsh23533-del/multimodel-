import os, json, httpx
from abc import ABC, abstractmethod

CONFIG = json.load(open("models_config.json"))

class BaseLLMClient(ABC):
    def __init__(self, provider_key: str):
        self.cfg = CONFIG["providers"][provider_key]
        self.api_key = os.getenv(self.cfg["api_key_env"])
        self.endpoint = self.cfg["endpoint"]
        self.model = self.cfg["model"]

    @abstractmethod
    async def generate(self, prompt: str) -> dict:
        ...

    def _check_key(self):
        if not self.api_key:
            raise ValueError(f"Missing API key: set {self.cfg['api_key_env']} in your .env file")

class OpenAIClient(BaseLLMClient):
    async def generate(self, prompt):
        self._check_key()
        async with httpx.AsyncClient(timeout=60) as c:
            r = await c.post(self.endpoint,
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": self.model, "messages": [{"role": "user", "content": prompt}]})
            return r.json()

class ClaudeClient(BaseLLMClient):
    async def generate(self, prompt):
        self._check_key()
        async with httpx.AsyncClient(timeout=60) as c:
            r = await c.post(self.endpoint,
                headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
                json={"model": self.model, "max_tokens": 1024, "messages": [{"role": "user", "content": prompt}]})
            return r.json()

class GeminiClient(BaseLLMClient):
    async def generate(self, prompt):
        self._check_key()
        async with httpx.AsyncClient(timeout=60) as c:
            r = await c.post(f"{self.endpoint}?key={self.api_key}",
                json={"contents": [{"parts": [{"text": prompt}]}]})
            return r.json()

class GenericClient(BaseLLMClient):
    async def generate(self, prompt):
        self._check_key()
        async with httpx.AsyncClient(timeout=60) as c:
            r = await c.post(self.endpoint,
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": self.model, "messages": [{"role": "user", "content": prompt}]})
            return r.json()

CLIENT_MAP = {
    "openai": OpenAIClient, "openai_o3": OpenAIClient,
    "claude": ClaudeClient,
    "gemini": GeminiClient, "gemini_imagen": GeminiClient, "gemini_veo": GeminiClient,
    "deepseek": GenericClient, "perplexity": GenericClient,
    "stability": GenericClient, "runway": GenericClient,
    "elevenlabs": GenericClient, "suno": GenericClient,
}

def get_client(provider_key: str) -> BaseLLMClient:
    return CLIENT_MAP[provider_key](provider_key)
