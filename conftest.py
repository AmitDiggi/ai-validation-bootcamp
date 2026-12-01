
import pytest
from clients.ai_client import AIClient

@pytest.fixture
def ai_client():
    return AIClient(
        base_url="http://localhost:11434",
        timeout=30
    )