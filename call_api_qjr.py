from http import HTTPStatus
import os

import requests

BASE_URL = "http://34.219.48.56:8080/api/v1"
API_KEY_ENV = "ALTERNATIVE_API_KEY"
MODEL_NAME = "deepseek-v4-pro"


def request_LLM(prompt):
    url = f"{BASE_URL}/chat/completions"

    if isinstance(prompt, list):
        messages = [{"role": "system", "content": "You are a helpful assistant."}]
        messages += [
            {"role": turn.get("role", "user"), "content": turn.get("content", "")}
            for turn in prompt
        ]
    else:
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": str(prompt)},
        ]

    payload = {
        "model": MODEL_NAME,
        "messages": messages,
    }

    headers = {
        "Authorization": f"Bearer {os.environ[API_KEY_ENV]}",
        "Content-Type": "application/json",
    }

    resp = requests.post(url, headers=headers, json=payload, timeout=60)
    if resp.status_code != HTTPStatus.OK:
        raise RuntimeError(f"http status @ {resp.status_code}, body={resp.text}")

    data = resp.json() if resp.content else {}
    choices = data.get("choices", [])
    if choices:
        return choices[0].get("message", {}).get("content", "")
    return ""


if __name__ == "__main__":
    text = request_LLM("请用一句话介绍你自己，你是谁？")
    print(text)
