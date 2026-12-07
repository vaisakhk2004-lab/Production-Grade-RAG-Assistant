from app.agents.state import AgentState
from app.config import Settings
from langchain_groq import ChatGroq
import logfire
settings = Settings()
llm=ChatGroq(model=settings.GROQ_GPT_MODEL_120,temperature=0.2,api_key=settings.GROQ_API_KEY)
def planner_node(state: AgentState):
    history=""
    for message in state['messages'][:-1]:
        role='User' if  message['role']=='User' else  'Assistant'
        history+=f'{role}: {message["content"]}\n'
    latest_message=state['messages'][-1]['content'] if  state['messages'] else ""

    prompt = f"""
    You are an intelligent Assistant Planner. 
    Analyze the conversation history and the latest user message.

    CONVERSATION HISTORY:
    {history}

    LATEST MESSAGE:
    "{latest_message}"

    Task:
    1. If the latest message is a greeting (hi, hello) or a question that can be answered using ONLY the conversation history above (e.g., "what is my name"), respond with 'CONVERSATIONAL'.
    2. If it is a technical question about Kubernetes, Intel, or Networking that requires fresh documentation, output a refined search query.

    Output ONLY 'CONVERSATIONAL' or the search query.
    """
    with logfire.span("🧠 Planner Decision"):
        decision = llm.invoke(prompt).content.strip()
        logfire.info(f"Intent identified: {decision}")

        if decision == "CONVERSATIONAL":
            return {
                "current_query": "CONVERSATIONAL",
                "status": "Handling conversationally (using memory)...",
                "plan": ["Intent: Conversational/Memory", "Retrieval: Skipped"]
            }

        return {
            "current_query": decision,
            "status": f"Technical research needed. Searching for: {decision}",
            "plan": ["Intent: Technical", f"Search Term: {decision}"]
        }