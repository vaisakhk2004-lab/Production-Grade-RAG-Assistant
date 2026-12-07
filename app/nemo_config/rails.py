from dotenv import load_dotenv
load_dotenv()
from nemoguardrails import LLMRails,RailsConfig
from app.config import Settings
import asyncio
import logfire
import re
settings=Settings()
rails:LLMRails|None=None
RAIL_INDICATORS = settings.RAIL_INDICATORS
def initialize_rails():
    global rails
    config=RailsConfig.from_path(config_path=settings.NEMO_CONFIG)
    rails = LLMRails(config)
    logfire.info("🛡️ NeMo Guardrails initialised (openai/gpt-oss-120b).")

FALLBACK = "Sorry, I can't answer that right now."
GREETING = re.compile(r"^\s*(hi|hello|hey|good morning|how are you)[\s!.?]*$", re.I)
GOODBYE = re.compile(r"^\s*(bye|goodbye|see you later)[\s!.?]*$", re.I)
REFUSAL = "Sorry, I can only help with Kubernetes, Intel hardware and enterprise networking questions."

async def guard(message: str) -> tuple[str, bool]:
    if GREETING.match(message):
        return "Hello! I'm your Enterprise IT Assistant. Ask me about Kubernetes, Intel hardware or enterprise networking.", True
    if GOODBYE.match(message):
        return "Goodbye! Feel free to return whenever you have more IT related questions.", True
    if rails is None:
        return FALLBACK, True
    try:
        res = await asyncio.wait_for(
            rails.generate_async(
                messages=[{"role": "user", "content": message}],
                options={"rails": ["input"]},
            ),
            timeout=20,
        )
    except Exception:
        logfire.exception("Guardrails call failed")
        return FALLBACK, True

    content = (getattr(res, "response", None) or [{}])[0].get("content", "") if hasattr(res, "response") else (res or {}).get("content", "")
    fired = content.strip() == REFUSAL
    return (content if fired else ""), fired