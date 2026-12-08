
# import requests


# class AIClient:

#     def __init__(
#         self,
#         base_url: str = "http://localhost:11434",
#         timeout: int = 30
#     ):
#         self.base_url = base_url.rstrip("/")
#         self.timeout = timeout

#     def generate_response(
#         self,
#         prompt: str,
#         model: str = "llama3"
#     ) -> dict:

#         payload = {
#             "model": model,
#             "prompt": prompt,
#             "stream": False
#         }

#         response = requests.post(
#             f"{self.base_url}/api/generate",
#             json=payload,
#             timeout=self.timeout
#         )

#         response.raise_for_status()

#         data = response.json()

#         if not isinstance(data, dict):
#             raise ValueError("Expected JSON object")

#         return data


import json

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from urllib.parse import urlparse

import requests

from evaluators.ai_response_validator import validate_ai_api_response


class AIClient:

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        timeout: int = 30
    ):
        # Validate base_url is a non-empty string
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base_url must be a non-empty string.")

        cleaned_url = base_url.strip().rstrip("/")
        parsed = urlparse(cleaned_url)

        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("base_url must use http or https scheme and include a valid hostname.")

        # Validate timeout is a positive integer (reject booleans)
        if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
            raise ValueError("timeout must be a positive integer.")

        self.base_url = cleaned_url
        self.timeout = timeout

    def generate_response(
        self,
        prompt: str,
        model: str = "llama3"
    ) -> dict:
        # 1. Validate prompt and model are non-empty strings
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string.")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string.")

        # 2. Construct endpoint URL
        endpoint_url = f"{self.base_url}/api/generate"

        # 3. Build JSON request payload with streaming disabled
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
        }

        # 4. Execute POST request using configured timeout
        response = requests.post(
            endpoint_url,
            json=payload,
            timeout=self.timeout,
        )

        # 5. Reject HTTP errors (raises requests.exceptions.HTTPError)
        response.raise_for_status()

        # 6. Parse JSON response and preserve original exception on failure
        try:
            data = response.json()
        except ValueError as exc:
            raise ValueError("Invalid JSON response from AI API.") from exc

        # 7. Validate parsed response is a dictionary
        if not isinstance(data, dict):
            raise ValueError("Parsed AI API response must be a dictionary.")

        # 8. Return parsed dictionary
        return data

    def generate_validated_response(
        self,
        prompt: str,
        model: str = "llama3"
    ) -> dict:
        # 1. Call generate_response()
        raw_dict = self.generate_response(prompt=prompt, model=model)

        # 2. Convert returned dictionary into a JSON string
        raw_json_str = json.dumps(raw_dict)

        # 3. Pass JSON string to existing validate_ai_api_response()
        report = validate_ai_api_response(raw_json_str)

        # 4. Verify returned report's model matches requested model
        if report["valid"] is not True:
            raise ValueError(report["reason"])
        if report["model"] != model:
            raise ValueError(
                f"Returned model '{report['model']}' does not match requested model '{model}'."
            )

        # 5. Return structured validation report
        return report
