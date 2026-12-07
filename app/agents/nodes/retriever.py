import logfire
from app.agents.state import AgentState
from app.services.retrieval.qdrant_services import search_enterprise_knowledge
from app.services.retrieval.re_ranking import re_ranking

def retrieve_node(state: AgentState):
    current_query=state['current_query']
    with logfire.span('searching in db..🔃'):
        logfire.info(f'finding relevant chunks for {current_query}')
        search_results = search_enterprise_knowledge(current_query,limit=5)
        logfire.info(f"Retrieved {len(search_results)} candidates from Vector DB")
        final_text=[result['content'] for result in search_results]
        with logfire.span("⚖️ Semantic Reranking"):
            re_ranked=re_ranking(query=current_query,docs=final_text)
            logfire.info(f"Re-ranked {len(re_ranked)} chunks")
            logfire.info("Reranking complete. Kept top 5 most relevant chunks.")
        formatted_docs = [f"CONTENT: {doc}" for doc in re_ranked]
    return {'documents':formatted_docs,'plan':state['plan']+['retrieved context'],'status':'found the context'}



