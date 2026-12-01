
import json

ai_response = '''
{
    "model": "llama3",
    "results": [
        {
            "prompt": "What is Python?",
            "response": "Python is a programming language.",
            "score": 0.95
        },
        {
            "prompt": "What is an LLM?",
            "response": "An LLM is a large language model.",
            "score": 0.88
        },
        {
            "prompt": "What is RAG?",
            "response": "RAG combines retrieval and generation.",
            "score": 0.65
        }
    ]
}
'''


data = json.loads(ai_response)

threshold = 0.80
passed_count = 0
failed_count = 0
total_score = 0

results = data["results"]

print(f"Model: {data['model']}")

for result in results:
    prompt = result["prompt"]
    response = result["response"]
    score = result["score"]

    total_score += score

    if score >= threshold:
        passed_count += 1
        status = "PASS"
    else:
        failed_count += 1
        status = "FAIL"

    print(f"\nPrompt: {prompt}")
    print(f"Response: {response}")
    print(f"Result: {status}")

average_score = (
    total_score / len(results)
    if results else 0
)

print(f"\nPassed: {passed_count}")
print(f"Failed: {failed_count}")
print(f"Average Score: {average_score:.2f}")
