import json

response_json = '''
{
    "model": "local-llm",
    "prompt": "Can I cancel my order?",
    "response": "You can cancel before shipping.",
    "tokens_used": 35,
    "success": true
}
'''

response_data = json.loads(response_json)

print(response_data["model"])
print(response_data["response"])
print(response_data["tokens_used"])
