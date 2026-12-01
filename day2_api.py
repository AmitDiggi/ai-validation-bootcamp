
import requests


def validate_api_response(url: str) -> bool:
    try:
        response = requests.get(url, timeout=10)

        if response.status_code != 200:
            return False

        data = response.json()

        if not isinstance(data, dict):
            return False

        if type(data.get("id")) is not int:
            return False

        if not isinstance(data.get("title"), str):
            return False

        if not data["title"].strip():
            return False

        if not isinstance(data.get("body"), str):
            return False

        if not data["body"].strip():
            return False

        return True

    except requests.exceptions.RequestException as error:
        print(f"API request failed: {error}")
        return False

    except ValueError as error:
        print(f"Invalid JSON response: {error}")
        return False


if __name__ == "__main__":
    url = "https://jsonplaceholder.typicode.com/posts/1"

    result = validate_api_response(url)

    print("PASS" if result else "FAIL")
