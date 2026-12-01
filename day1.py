print("Welcome to AI Validation Engineering!")
print("Day 1: Python for AI Testing")
model = "GPT"
tokens = 500
score = 0.95
passed = True

model_name = "Local-LLM"
prompt = "What is Python?"
response = "Python is a programming language."
confidence = 0.92
is_relevant = True

print(type(model_name))
print(type(confidence))
print(type(is_relevant))

relevancy_score = 0.85
threshold = 0.80

if relevancy_score >= threshold:
    print("AI response passed")
else:
    print("AI response failed")

# List
prompts = ["What is AI?", "Explain machine learning.", "Define neural networks."]

for prompt in prompts:
    print(f"Prompt: {prompt}")

# Dictionary
test_cases = {
    "prompt": "What is AI?",
    "expected_response": "AI stands for Artificial Intelligence.",
    "actual_response": "AI is the simulation of human intelligence in machines.",
    "confidence": 0.88,
}

print(f"test case: {test_cases['prompt']}")
print(f"expected response: {test_cases['expected_response']}")

def validate_response(actual, expected):
    return expected.lower() in actual.lower();

result = validate_response("Python is a programming language.", "programming language")
print(f"Validation result: {result}")