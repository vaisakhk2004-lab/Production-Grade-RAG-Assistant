from flashrank import RerankRequest,Ranker
import time
import logfire
import tempfile
import os
ranker=None
def get_ranker():
    global ranker
    if ranker is None:
        logfire.info("🧠 Initializing FlashRank Model (TinyBERT) locally...")
        try:
            ranker = Ranker(cache_dir=os.path.join(tempfile.gettempdir(), "flashrank"))
        except Exception:
            ranker = Ranker()
    return ranker

def re_ranking(query:str,docs:list[str], top_n: int =3)->list:
    if not docs:
        return []
    start_time = time.time()
    with logfire.span(f"📡 [Reranker] Sending {len(docs)} docs to FlashRank Cross-Encoder..."):
        try:
             ranking_model=get_ranker()
             passages=[{'id':i,'text':sentence}for i,sentence in enumerate(docs)]
             requests=RerankRequest(query=query,passages=passages)
             result=ranking_model.rerank(requests)
             re_ranked_results=[]
             for results in result[:top_n]:
                 re_ranked_results.append(results['text'])
             duration=time.time() - start_time
             best_score=result[0]['score'] if result else None
             logfire.info(f'✅ Re-ranked successfully within {duration} seconds with best score of {best_score}')
             return re_ranked_results
        except Exception as e:
             logfire.error(f"❌ [Reranker] Semantic Reranking Failed: {e}")
             return docs[:top_n]


