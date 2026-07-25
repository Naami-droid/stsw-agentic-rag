from src.tools import run_retrieval

# Test a specific concept from the manual
query = "What is the requirement for safety glasses?"
result = run_retrieval(query)

print(f"Has Context: {result['has_context']}")
print(f"Pages Found: {result['page_numbers']}")
print(f"Context Snippet: {result['context'][:200]}...")