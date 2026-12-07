from fastapi import FastAPI,HTTPException
import logfire
import traceback
from app.config import Settings
settings = Settings()
logfire.configure(api_key=settings.LOGFIRE_API_KEY)
from pydantic import BaseModel
from typing import Optional
from app.agents.graph import rag_agent
from app.nemo_config.rails import initialize_rails
from app.nemo_config.rails import guard
from dotenv import load_dotenv
load_dotenv()
class Query(BaseModel):
    question: str
    thread_id: Optional[str] = "default_user"
app = FastAPI(title='RAG Project')
@app.on_event("startup")
async def startup():
      initialize_rails()


@app.get("/")
def home():
    return 'RAG Project is live...!'

@app.post('/query')
async def query(request:Query):
    question=request.question
    thread_id= request.thread_id
    initial_state = {
        "messages": [{"role": "user", "content": question}],
        "current_query": question,
        "documents": [],
        "plan": ["Start"],
        "status": "Initializing Graph...",
        "final_answer": "",
    }
    try:
        logfire.info('checking  guardrails')
        rail_response,rail_fired= await guard(question)
        if rail_fired:
            logfire.info('guardrails fired 🧨')
            return  {
                "question": question,
                "answer": rail_response,
                "thought_process": ["Intent: Guardrails Fired", "Retrieval: Skipped"],
                "status": "Blocked by guardrails.",
                "sources": []
            }

        config = {"configurable": {"thread_id": thread_id}}
        final_output=await rag_agent.ainvoke(initial_state, config=config)
        return  {
            "question": question,
            "answer": final_output.get("final_answer"),
            "thought_process": final_output.get("plan"),
            "status": final_output.get("status"),
            "sources": final_output.get("documents", [])
        }
    except Exception as e:
        logfire.error('server failed ❌')
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Internal error")







