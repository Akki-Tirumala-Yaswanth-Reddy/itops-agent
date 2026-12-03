import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.rate_limiters import InMemoryRateLimiter

load_dotenv()

# Free tier = low requests/minute. One agent run makes 3–8 LLM calls,
# so we throttle client-side instead of getting 429 errors.
_limiter = InMemoryRateLimiter(requests_per_second=0.30, check_every_n_seconds=0.1, max_bucket_size=1)

def get_llm(temperature: float = 0.0):
    return init_chat_model(os.getenv("MODEL", "google_genai:gemini-3.5-flash-lite"), temperature=temperature,
        rate_limiter=_limiter)