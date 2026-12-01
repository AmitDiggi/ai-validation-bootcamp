
import requests


class AIClient:

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        timeout: int = 30
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def generate_response(
        self,
        prompt: str,
        model: str = "llama3"
    ) -> dict:

        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False
        }

        response = requests.post(
            f"{self.base_url}/api/generate",
            json=payload,
            timeout=self.timeout
        )

        response.raise_for_status()

        data = response.json()

        if not isinstance(data, dict):
            raise ValueError("Expected JSON object")

        return data
