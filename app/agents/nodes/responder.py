
from app.agents.state import AgentState
from app.config import Settings
from langchain_groq import ChatGroq
import logfire
settings = Settings()
from dotenv import load_dotenv
load_dotenv()
llm=ChatGroq(model=settings.GROQ_GPT_MODEL_120,temperature=0.2,api_key=settings.GROQ_FALLBACK_API_KEY)
def responder_node(state: AgentState):
    current_query=state['current_query']
    history=""
    for message in state['messages'][:-1]:
        role=message['role']
        history+=f'{role}: {message["content"]}\n'
    latest_message=state['messages'][-1]['content'] if state['messages'] else ""
    if current_query=='CONVERSATIONAL':
        logfire.info("Generating conversational response using memory.")
        prompt = f"""
                You are a friendly and helpful Enterprise AI Assistant.
                Answer the user's latest message using the CONVERSATION HISTORY below.

                CONVERSATION HISTORY:
                {history}

                LATEST MESSAGE:
                "{latest_message}"
                """
    else:
        logfire.info("Retrieving from the Database...")
    max_content_chars=25000
    full_context=''
    for doc in state['documents']:
        if len(full_context)+len(doc)<max_content_chars:
            full_context+=doc
        else:
            logfire.warning(f"Groq context limit hit❌")
            break
    prompt = f"""
                You are a Senior Technical Architect.
                Answer the question using the TECHNICAL CONTEXT provided.

                TECHNICAL CONTEXT:
                {full_context}

                CONVERSATION HISTORY:
                {history}

                USER QUESTION:
                "{latest_message}"
                """
    with logfire.span("✍️ LLM Generation"):
        try:
            answer=llm.invoke(prompt).content
            logfire.info("Generated response using LLM ✅.")
            plan=state['plan']
            status = "Response generated."
            return {'final_answer': answer,'messages': [{'role': "Assistant",'content':answer}],'plan':plan,'status':status}
        except Exception as e:
            logfire.error('LLM failed')
            raise e


