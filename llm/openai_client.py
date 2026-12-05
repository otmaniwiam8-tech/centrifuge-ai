"""Client OpenAI via REST. Clé dans OPENAI_API_KEY (jamais dans le code)."""
import os
import requests


def available() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY"))


def generate(prompt: str, system: str = "", model: str = None, temperature: float = 0.2, timeout=60) -> str:
    key = os.environ["OPENAI_API_KEY"]
    model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    r = requests.post("https://api.openai.com/v1/chat/completions", headers={"Authorization": f"Bearer {key}"},
                      json={"model": model, "messages": msgs, "temperature": temperature}, timeout=timeout)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]
