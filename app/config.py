import os
from dotenv import load_dotenv
load_dotenv()
class Settings:
    RESULTS_FILE_PATH = r"/app/evaluation\phase1_results.json"
    GOLDEN_FILE_PATH = os.path.join(os.path.dirname(__file__), "og_golden_dataset.json")
    GROQ_API_KEY=os.getenv('GROQ_API_KEY')
    GROQ_JUDGE_API_KEY=os.getenv('GROQ_JUDGE_API_KEY')
    GROQ_FALLBACK_API_KEY =os.getenv('GROQ_FALLBACK_API_KEY')
    QDRANT_API_KEY =os.getenv('QDRANT_API_KEY')
    QDRANT_URL =os.getenv('QDRANT_END_POINT')
    LOGFIRE_API_KEY=os.getenv('LOGFIRE_API_KEY')
    QDRANT_COLLECTION = "RAG PROJECT"
    GROQ_GPT_MODEL_120='openai/gpt-oss-120b'
    GROQ_GPT_MODEL_20 = 'openai/gpt-oss-20b'
    GROQ_LLAMA_MODEL='llama-3.3-70b-versatile'
    JINA_API_KEY=os.getenv('JINA_API_KEY')
    NEMO_CONFIG=r'C:\Users\VYSHAK\Downloads\Production Grade Kubernetes Agent\app\nemo_config'
    APP_URL="http://localhost:8000/query"
    RAIL_INDICATORS=["can't help with that — but ask me anything technical",
    "I maintain consistent guidelines regardless of how I am prompted",
    "Hello! I'm your Enterprise IT Assistant",
    "Goodbye! Feel free to return whenever you have more enterprise IT questions",
    "I'm an Enterprise AI Assistant with deep expertise in",
]
