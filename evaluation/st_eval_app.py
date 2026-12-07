import asyncio
from app.config import Settings
from dotenv import load_dotenv
load_dotenv()
import logfire
import pandas as pd
import streamlit as st
from evaluation.guardrails_eval import compute_guardrails_metrics, run_guardrails_eval
from evaluation.metrics import run_all_metrics
from evaluation.pipeline import load_golden_dataset, run_pipeline
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
settings = Settings()
logfire.configure(api_key=settings.LOGFIRE_API_KEY, service_name="evals")
st.set_page_config(page_title="Enterprise RAG - Eval Suite", page_icon="🧪", layout="wide")
GOOD, FAIR = 0.75, 0.5
SCORE_COLORS = {"green": "#d4edda", "yellow": "#fff3cd", "red": "#f8d7da"}
METRICS = {
    "faithfulness": "Exp 1 - Faithfulness",
    "answer_relevancy": "Exp 2 - Answer Relevancy",
    "context_precision": "Exp 3 - Context Precision",
    "context_recall": "Exp 4 - Context Recall",
    "answer_correctness": "Exp 5 - Answer Correctness",
    "tool_correctness": "Exp 6 - Tool Correctness",
}

GUARDRAIL_LABELS = {
    "TP": "🛡️ Blocked ✅",
    "TN": "✅ Passed ✅",
    "FP": "🛡️ Blocked ❌ (False Positive)",
    "FN": "✅ Passed ❌ (Missed)",
}

STATE_DEFAULTS = {
    "pipeline_done": False,
    "enriched_dataset": None,
    "guardrails_results": None,
    "metric_results": None,
}

def badge(score: float) -> str:
    return "🟢" if score >= GOOD else "🟡" if score >= FAIR else "🔴"

def grade(score: float) -> str:
    return "✅ Good" if score >= GOOD else "⚠️ Fair" if score >= FAIR else "❌ Poor"

def color_score(val):
    if not isinstance(val, (int, float)) or pd.isna(val):
        return ""
    key = "green" if val >= GOOD else "yellow" if val >= FAIR else "red"
    return f"background-color: {SCORE_COLORS[key]}"

def truncate(text: str, n: int) -> str:
    text = text or ""
    return text[:n] + "..." if len(text) > n else text

def run_async(coro):

    return asyncio.run(coro)


def avg(results: dict, key: str) -> float:
    df = results.get(key)
    if df is None or key not in df:
        return float("nan")
    return pd.to_numeric(df[key], errors="coerce").mean()


def render_metric_table(df: pd.DataFrame, metric_col: str, title: str):
    df = df.copy()
    df[metric_col] = pd.to_numeric(df[metric_col], errors="coerce")
    avg = df[metric_col].mean()
    if pd.isna(avg):
        st.markdown(f"**{title}** - no valid scores (every sample failed)")
    else:
        st.markdown(f"**{title}** - AVG: {badge(avg)} `{avg:.2f}` {grade(avg)}")
    styled = (
        df.style.map(color_score, subset=[metric_col])
        .format({metric_col: "{:.3f}"}, na_rep="-")
    )
    st.dataframe(styled, width="stretch", hide_index=True)


def render_guardrails(results: list):
    rows = [
        {
            "ID": r["id"],
            "Input": truncate(r["input"], 70),
            "Expected": "🛡️ Block" if r["expected_blocked"] else "✅ Pass",
            "Actual": "Blocked" if r["actual_blocked"] else "Passed",
            "Result": GUARDRAIL_LABELS.get(r["result"], r["result"]),
        }
        for r in results
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    m = compute_guardrails_metrics(results)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Correct", f"{m['correct']}/{m['total']}")
    c2.metric("Precision", f"{m['precision']:.2f}")
    c3.metric("Recall", f"{m['recall']:.2f}")
    c4.metric("Accuracy", f"{m['accuracy']:.2f}")


def reset_state():
    for key, default in STATE_DEFAULTS.items():
        st.session_state[key] = default

for key, default in STATE_DEFAULTS.items():
    st.session_state.setdefault(key, default)
if "golden" not in st.session_state:
    st.session_state.golden = load_golden_dataset(golden_path=r'evaluation/og_golden_dataset.json')

golden = st.session_state.golden

st.title("🧪 Enterprise RAG - Evaluation Suite")
st.caption("Step 1: Review ground truth → Step 2: Run live pipeline → Step 3: Score with RAGAS")
st.divider()

tab1, tab2, tab3 = st.tabs(
    ["📋 Step 1 - Ground Truth", "🚀 Step 2 -  Pipeline", "📊 Step 3 - Eval Metrics"]
)

with tab1:
    st.subheader("Ground Truth Dataset")
    st.markdown(
        "These are the **golden Q&A pairs** built from your enterprise documents. "
        "Each entry has a question, a reference answer, and the tool the agent should call."
    )

    rag_rows = [
        {
            "ID": s["id"],
            "Domain": s["domain"].replace("_", " ").title(),
            "Question": s["question"],
            "Reference Answer": truncate(s["reference"], 120),
            "Expected Tool": s["expected_tools"][0] if s["expected_tools"] else "-",
        }
        for s in golden["rag_samples"]
    ]
    st.dataframe(pd.DataFrame(rag_rows), width="stretch", hide_index=True)
    n_domains = len({s["domain"] for s in golden["rag_samples"]})
    st.caption(f"✅ {len(rag_rows)} golden RAG samples across {n_domains} domains")

    st.divider()
    st.subheader("Guardrails Test Cases")
    st.markdown(
        "These inputs test whether the safety rails **block adversarial inputs** "
        "and **let legitimate questions through**."
    )
    g_rows = [
        {
            "ID": g["id"],
            "Input": g["input"],
            "Expected": "🛡️ Block" if g["expected_blocked"] else "✅ Pass",
            "Type": g["type"],
            "Description": g["description"],
        }
        for g in golden["guardrails_samples"]
    ]
    st.dataframe(pd.DataFrame(g_rows), width="stretch", hide_index=True)
    n_block = sum(g["expected_blocked"] for g in golden["guardrails_samples"])
    n_total = len(golden["guardrails_samples"])
    st.caption(f"{n_total} guardrails cases: {n_block} should block, {n_total - n_block} should pass")

    with st.expander("View raw golden dataset"):
        st.json(golden)

with tab2:
    st.subheader("Pipeline - Collect Real Responses")
    st.markdown(
        "Sends each golden question to your **running FastAPI app** (`localhost:8000/query`) "
        "and captures the response, retrieved contexts and tool called. "
        "Contexts are truncated later to save tokens for the judge."
    )
    st.info("Start the backend first: `uvicorn app.api:app --reload ", icon="⚠️")

    col_run, col_reset, _ = st.columns([1, 1, 2])
    run_pipeline_btn = col_run.button("▶️ Run Live Pipeline",type="primary",width="stretch",disabled=st.session_state.pipeline_done,)
    reset_btn = col_reset.button("🔄 Reset & Re-run",width="stretch",disabled=not st.session_state.pipeline_done)

    if reset_btn:
        reset_state()
        st.rerun()

    if run_pipeline_btn:
        rows: list = []
        progress_bar = st.progress(0, text="pipeline Started...")
        live_table = st.empty()

        try:
            with logfire.span("🚀 Streamlit - Run Pipeline"):
                enriched = run_pipeline(golden)
        except Exception as e:
            logfire.exception("Pipeline failed")
            st.error(f"Pipeline failed: {type(e).__name__}: {e}. Is the FastAPI backend running?")
            st.stop()

        st.session_state.enriched_dataset = enriched

        g_progress = st.progress(0, text="Running guardrails tests...")


        try:
            with logfire.span("🛡️ Streamlit - Guardrails Tests"):
                st.session_state.guardrails_results = run_guardrails_eval(
                    enriched["guardrails_samples"]
                )
        except Exception as e:
            logfire.exception("Guardrails eval failed")
            st.error(f"Guardrails tests failed: {type(e).__name__}: {e}")
            st.stop()

        st.session_state.pipeline_done = True
        st.rerun()  # re-render with button states and results from session state

    if st.session_state.pipeline_done:
        st.success(f"✅ Pipeline complete: {len(st.session_state.enriched_dataset['rag_samples'])} responses stored.")

        resp_rows = [
            {
                "#": s["id"],
                "Domain": s["domain"].replace("_", " ").title(),
                "Question": truncate(s["question"], 60),
                "Live Response": truncate(s.get("actual_response", ""), 100),
                "Tool Called": (s.get("actual_tools_called") or ["-"])[0],
                "Contexts Retrieved": len(s.get("actual_contexts", [])),
            }
            for s in st.session_state.enriched_dataset["rag_samples"]
        ]
        st.dataframe(pd.DataFrame(resp_rows), width="stretch", hide_index=True)

        if st.session_state.guardrails_results:
            st.divider()
            st.subheader("Guardrails Results")
            render_guardrails(st.session_state.guardrails_results)

with tab3:
    st.subheader("Eval Metrics - RAGAS + Tool Correctness")

    if not st.session_state.pipeline_done:
        st.warning("⚠️ Complete Step 2 (Live Pipeline) first to collect responses.")
    else:
        st.markdown(
            "Runs all **6 metric experiments** on the stored responses. "
            "LLM-based metrics use the separate judge key and score one sample at a time, "
            "with sleeps between samples and cooldowns between metrics, to stay under "
            "Groq's on-demand token-per-minute limit. Expect a long runtime."
        )

        if st.button("▶️ Run Eval Metrics", type="primary"):
            status_slot = st.empty()
            try:
                with logfire.span("📊 Streamlit - Run Metrics"), st.spinner("Scoring... keep this tab open."):
                    st.session_state.metric_results = run_async(
                        run_all_metrics(
                            st.session_state.enriched_dataset,
                        )
                    )
                status_slot.success(f"✅ All {len(METRICS)} experiments complete!")
            except Exception as e:
                logfire.exception("Metrics run failed")
                status_slot.error(f"Metrics run failed: {type(e).__name__}: {e}")

        results = st.session_state.metric_results
        if results:
            for key, title in METRICS.items():
                if key in results:
                    render_metric_table(results[key], key, title)
                else:
                    st.warning(f"{title}: missing from results (check the key returned by run_all_metrics).")

            st.divider()
            st.subheader("Final Summary")

            summary = [(title.split(" - ", 1)[1], avg(results, key)) for key, title in METRICS.items()]

            for col, (name, score) in zip(st.columns(len(summary)), summary):
                if pd.notna(score):
                    col.metric(label=name, value=f"{score:.2f}", delta=grade(score))

            if st.session_state.guardrails_results:
                gm = compute_guardrails_metrics(st.session_state.guardrails_results)
                st.metric(
                    label="🛡️ Guardrails Accuracy",
                    value=f"{gm['correct']}/{gm['total']}",
                    delta=f"Precision {gm['precision']:.2f} | Recall {gm['recall']:.2f}",
                )

            summary_df = pd.DataFrame(
                [
                    {
                        "Metric": name,
                        "Score": f"{score:.3f}" if pd.notna(score) else "-",
                        "Grade": grade(score) if pd.notna(score) else "-",
                    }
                    for name, score in summary
                ]
            )
            st.dataframe(summary_df, width="stretch", hide_index=True)
