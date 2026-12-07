
import time
import copy
from app.config import Settings
import json
import requests
import logfire
import re
settings = Settings()
REQUEST_TIMEOUT=120
RETRYABLE_STATUS = {429, 500, 502, 503, 504}
URL=settings.APP_URL
RESPONSE_TRUNCATE = 500
MAX_CONTEXTS = 5
DELAY_BETWEEN_CALLS=5
MAX_ROUNDS=4
BACKOFF_BASE = 2.0
BACKOFF_MAX = 60.0
logfire.configure(api_key=settings.LOGFIRE_API_KEY)
def truncate_text( text:str,limit:int=RESPONSE_TRUNCATE) ->str:
    if len(text) <=limit:
        return text
    window=text[:limit]
    matches = list(re.finditer(r"[.!?](?=\s|$)", window))
    if matches and matches[-1].end()>limit*0.5:
        window=window[:matches[-1].end()]
        return window
    last_space=window.rfind(' ')
    if last_space>0:
        window=window[:last_space]
    return window.rstrip()

def detect_tool(data: dict) -> str:
    process=data.get('tool_called')
    if process:
        return str(process)
    thought_process=data.get('thought_process') or []
    joined_process=' '.join(map(str,thought_process)).lower()
    if 'guardrails fired' in joined_process or 'retrieval: skipped' in joined_process:
        return 'guardrails'
    if "intent: technical" in joined_process or "search term:" in joined_process or "context retrieved" in joined_process:
        return 'retrieve_documents'
    return 'unknown'
def backoff_delay(attempt: int, response: requests.Response | None = None) -> float:
    if response is not None:
       retry_after=response.headers.get("Retry-After")
       if retry_after:
           try:
                return min(float(retry_after), BACKOFF_MAX)
           except ValueError:
               pass
    return min(BACKOFF_BASE**(attempt+1), BACKOFF_MAX)


def run_query(session: requests.Session, question: str, thread_id: str) -> dict:
    last_error: Exception | None = None
    for attempt in range(MAX_ROUNDS + 1):
        try:
            resp = session.post(url=settings.APP_URL, json={'question': question, 'thread_id': thread_id},
                                timeout=REQUEST_TIMEOUT)
            if resp.status_code in RETRYABLE_STATUS:
                requests.exceptions.HTTPError(f'HTTP{resp.status_code}', response=resp)
            resp.raise_for_status()
            return resp.json()

        except requests.exceptions.ConnectionError:
            raise
        except (requests.exceptions.Timeout, requests.exceptions.HTTPError) as e:
            last_error = e
            status = getattr(getattr(e, 'response', None), 'status_code', None)
            if status is  not None and status not in RETRYABLE_STATUS:
                raise
            if attempt == MAX_ROUNDS:
                break
            wait = backoff_delay(attempt, getattr(e, "response", None))
            logfire.warn( f"Retry {attempt + 1}/{MAX_ROUNDS} in {wait:.0f}s: {type(e).__name__} {status or ''}")
            time.sleep(wait)

    raise last_error or RuntimeError("Request failed")

def mark_failed(sample: dict, error: str) -> None:
    sample["actual_response"] = ""
    sample["actual_response_full"] = ""
    sample["actual_contexts"] = []
    sample["actual_tools_called"] = ["unknown"]
    sample["error"] = error
def run_pipeline(golden_dataset: dict) -> dict:
    data=copy.deepcopy(golden_dataset)
    dataset=data["rag_samples"]
    n=len(dataset)
    with logfire.span("🚀 Eval Phase 1 —  Pipeline", total_samples=n),requests.Session() as session:
        for i,sample in enumerate(dataset):
            question=sample['question']
            with logfire.span(f"📤 Live Query {i + 1}/{n}",question=question[:80],domain=sample.get("domain", "")):
                try:
                    response=run_query(session=session,question=question,thread_id=f"eval_run_{i}")
                    raw_answer=response.get("answer") or ""
                    sources = response.get("sources") or []
                    sample['actual_tools_called']=[detect_tool(response)]
                    sample["actual_response"]=truncate_text( raw_answer,RESPONSE_TRUNCATE)
                    sample["actual_contexts"] = sources[:MAX_CONTEXTS]
                    logfire.info( "✅ Response captured",tool=sample["actual_tools_called"][0],response_chars=len(raw_answer),context_chunks=len(sources))
                except requests.exceptions.ConnectionError:
                    logfire.error("❌ Cannot reach FastAPI — is the app running on :8000?")
                    mark_failed(sample,"connection_error")
                except Exception as e:
                    logfire.error(f"❌ Query failed: {e}")
                    mark_failed(sample, f"{e}")

            if i < n - 1:
                time.sleep(DELAY_BETWEEN_CALLS)

        failed_samples=sum(1 for sample in  dataset  if sample.get('error'))
        if failed_samples:
            logfire.warn(f"⚠️ {failed_samples}/{n} samples failed", failed=failed_samples, total=n)
        return data


def save_results(dataset: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)


def load_golden_dataset(golden_path) -> dict:

    with open(golden_path, encoding="utf-8") as f:
        return json.load(f)











    










