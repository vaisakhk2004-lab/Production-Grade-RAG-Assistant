from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from app.agents.state import AgentState
from app.agents.nodes.planner import planner_node
from app.agents.nodes.retriever import retrieve_node
from app.agents.nodes.responder import responder_node


workflow=StateGraph(AgentState)
workflow.add_node('planner',planner_node)
workflow.add_node('retriever',retrieve_node)
workflow.add_node('responder',responder_node)

def route_planner(state:AgentState):
    if state['current_query']=='CONVERSATIONAL':
        return 'responder'
    else:
        return 'retriever'
workflow.set_entry_point('planner')
workflow.add_conditional_edges('planner',path=route_planner,path_map={'retriever':'retriever','responder':'responder'})
workflow.add_edge('retriever','responder')
workflow.add_edge('responder',END)

checkpoint=MemorySaver()
rag_agent = workflow.compile(checkpointer=checkpoint)