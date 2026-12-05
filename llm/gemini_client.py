"""Client Gemini via REST. Clé dans la variable d'environnement GEMINI_API_KEY (jamais dans le code)."""
import os
import requests


def available() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY"))


def generate(prompt: str, system: str = "", model: str = None, temperature: float = 0.2, timeout=180) -> str:
    key = os.environ["GEMINI_API_KEY"]
    model = model or os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": {"temperature": temperature}}
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                      headers={"x-goog-api-key": key, "Content-Type": "application/json"}, json=body, timeout=timeout)
    r.raise_for_status()
    return r.json()["candidates"][0]["content"]["parts"][0]["text"]
