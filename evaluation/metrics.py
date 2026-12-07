
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.metrics.collections import (Faithfulness,AnswerRelevancy,ContextPrecision,ContextRecall,AnswerCorrectness)
from app.config import Settings
import logfire
import pandas as pd
import asyncio
settings = Settings()
logfire.configure(api_key=settings.LOGFIRE_API_KEY)
COOLDOWN_STANDARD = 92
COOLDOWN_MINI = 40
GENERAL_BATCH_SIZE = 1
DELAY_BETWEEN_SAMPLES = 22
CONTEXT_TRUNCATE = 300
CONTEXT_LIMIT = 2
async def cool_down(seconds):
    logfire.info(f"⏳ Cooling down {seconds}s")
    await asyncio.sleep(seconds)

def build_judge():
    client = AsyncOpenAI(api_key=settings.GROQ_JUDGE_API_KEY, base_url="https://api.groq.com/openai/v1")
    judge = llm_factory(client=client, model=settings.GROQ_GPT_MODEL_20, provider='openai',max_tokens=4096)
    embeddings = HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2",use_api=False)
    return judge, embeddings
def prep_samples(dataset, limit=None):
    final_samples = []
    for samples in dataset['rag_samples']:
        raw_contexts=samples.get('actual_contexts',"")
        if not raw_contexts:
            continue
        contexts=[con[:CONTEXT_TRUNCATE] for con in raw_contexts[:CONTEXT_LIMIT]]
        final_samples.append({**samples, "actual_contexts": contexts})
    return final_samples

def score_df(metric_key: str, samples: list, scores) -> pd.DataFrame:
    return pd.DataFrame({"question": s["question"][:65], metric_key: (None if r is None else round(float(r.value), 3))}for s, r in
                         zip(samples, scores))
async def batched_score(metric, inputs: list) -> list:
    batches = [inputs[i:i + GENERAL_BATCH_SIZE] for i in range(0, len(inputs), GENERAL_BATCH_SIZE)]
    all_scores = []
    for idx, batch in enumerate(batches):
        try:
            if idx > 0:
                await asyncio.sleep(DELAY_BETWEEN_SAMPLES)
            scores = await metric.abatch_score(batch)
            all_scores.extend(scores)
        except Exception as e:
            logfire.error(f"❌ batch {idx} failed: {type(e).__name__}: {e}")
            all_scores.extend([None] * len(batch))
    return all_scores
async def run_all_metrics(golden_dataset: dict) -> dict:
    judge_llm, ragas_embeddings = build_judge()
    samples = prep_samples(golden_dataset,limit=3)
    results = {}
    with logfire.span("🧪 Exp 1 — Faithfulness"):
        inputs=[{'user_input':s.get("question"),
                 "response": s["actual_response"],
                "retrieved_contexts": s["actual_contexts"]} for s in samples]
        scores=await batched_score(metric=Faithfulness(judge_llm),inputs=inputs)
        df=score_df(metric_key="faithfulness", samples=samples, scores=scores)
        results['faithfulness'] = df
        logfire.info("🧪 Faithfulness done", avg=round(df["faithfulness"].mean(), 3))
    await cool_down(COOLDOWN_STANDARD)
    with logfire.span("🧪 Exp 2 — Answer Relevancy"):
        inputs=[{'user_input':s.get("question"),
                 "response": s["actual_response"],
                } for s in samples]
        scores=await batched_score(metric=AnswerRelevancy(judge_llm,embeddings=ragas_embeddings),inputs=inputs)
        df=score_df(metric_key="answer_relevancy", samples=samples, scores=scores)
        results['answer_relevancy'] = df
        logfire.info("🧪 answer_relevancy done", avg=round(df["answer_relevancy"].mean(), 3))
    await cool_down(COOLDOWN_STANDARD)
    with logfire.span("🧪 Exp 3 — Context Precision"):
        inputs=[{'user_input':s["question"],
                 "reference": s["reference"],
                 "retrieved_contexts": s["actual_contexts"]
                } for s in samples]
        scores=await batched_score(metric=ContextPrecision(judge_llm,embeddings=ragas_embeddings),inputs=inputs)
        df=score_df(metric_key="context_precision", samples=samples, scores=scores)
        results['context precision'] = df
        logfire.info("🧪 Context Precision done")
    await cool_down(COOLDOWN_STANDARD)
    with logfire.span("🧪 Exp 4 — Context Recall"):
        inputs = [
            {"user_input": s["question"],
            "reference": s["reference"],
            "retrieved_contexts": s["actual_contexts"],
            }
            for s in samples]
        scores = await batched_score(ContextRecall(llm=judge_llm), inputs)
        df = score_df("context_recall", samples, scores)
        results["context_recall"] = df
        logfire.info("🧪 Context Recall done")

    await cool_down(COOLDOWN_STANDARD)
    with logfire.span("🧪 Exp 5 — Answer Correctness"):
        inputs = [
            {
                "user_input": s["question"],
                "response": s["actual_response"],
                "reference": s["reference"],
            }
            for s in samples]
        all_scores = await batched_score(AnswerCorrectness(llm=judge_llm, embeddings=ragas_embeddings),inputs)
        df = score_df("answer_correctness", samples, all_scores)
        results["answer_correctness"] = df
        logfire.info("🧪 Answer Correctness done", avg=round(df["answer_correctness"].mean(), 3))

    await cool_down(COOLDOWN_STANDARD)
    with logfire.span("🧪 Exp 6 — Tool Correctness"):
        tool_rows = []
        for s in samples:
            called = set(s.get("actual_tools_called") or [])
            expected = set(s.get("expected_tools") or [])
            union = len(called | expected)
            score = len(called & expected) / union if union > 0 else 0.0
            tool_rows.append({"question": s["question"][:65], "tool_correctness": round(score, 3)})
        df = pd.DataFrame(tool_rows)
        results["tool_correctness"] = df
        logfire.info("🧪 Tool Correctness done")

    return results

