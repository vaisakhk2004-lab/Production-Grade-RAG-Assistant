import logfire
from qdrant_client import QdrantClient
from app.config import Settings
from app.services.retrieval.embeddings import embed_query
client = QdrantClient(url=Settings.QDRANT_URL,api_key=Settings.QDRANT_API_KEY)

def search_enterprise_knowledge(query: str, limit: int =5):
    with logfire.span('Searching For Relevant documents..🔎'):
        try:
            query_embedding=embed_query(query)
            responses=client.query_points(collection_name=Settings.QDRANT_COLLECTION,query=query_embedding,limit=limit,with_payload=True)
            results=[]
            for response in responses.points:
                results.append({'content':response.payload.get('text'),
                                'source':response.payload.get('source','Unknown'),
                                'score':response.score})

            return results
        except Exception as e:
            logfire.error(f"❌ Qdrant Search Failed: {e}")
            return []