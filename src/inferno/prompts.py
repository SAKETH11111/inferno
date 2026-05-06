TARGET_PROMPT = (
    "Write exactly one concise paragraph explaining why deterministic tests "
    "matter for LLM inference servers.\nParagraph:"
)


DISTRACTOR_PROMPTS = [
    "List five properties a useful bug report for an inference server should include.\nList:",
    (
        "Summarize the tradeoff between throughput and correctness in high "
        "performance model serving. Keep the answer practical.\nSummary:"
    ),
    (
        "A request enters an LLM serving queue with prefix caching enabled. "
        "Explain what metadata should be recorded to replay the request later.\nAnswer:"
    ),
    (
        "Repeat the phrase 'serving correctness matters' three times, then "
        "write one sentence about regression tests.\nOutput:"
    ),
    (
        "Given a deterministic inference setting, describe why another request "
        "running concurrently should not change the final text.\nExplanation:"
    ),
    (
        "Create a short checklist for debugging a timeout in an OpenAI-compatible "
        "local inference server.\nChecklist:"
    ),
    (
        "This prompt intentionally has a shared prefix: inference runtimes manage "
        "queues, caches, memory, and streams. Continue with two specific risks.\nContinuation:"
    ),
    (
        "This prompt intentionally has a shared prefix: inference runtimes manage "
        "queues, caches, memory, and streams. Continue with two specific mitigations.\nContinuation:"
    ),
]
