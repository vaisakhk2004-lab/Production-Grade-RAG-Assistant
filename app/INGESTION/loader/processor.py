import sys

import logfire
import json
import os
import uuid
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
import qdrant_client.models as models
from app.config import Settings
from app.INGESTION.loader.html_loader import parser_html
from app.INGESTION.loader.pdf import parser_pdf
from app.INGESTION.loader.txt import parser_txt
from app.INGESTION.loader.ms_office import parser_ms_office
from app.services.retrieval.embeddings import get_embedding_dimension
from app.INGESTION.chunking.splitter import chunk_text
from app.services.retrieval.embeddings import embed_text
settings=Settings()
DATA_DIR='processed_data'
logfire.configure(service_name='Enterprise Service Ingestion')
qdrant_client=QdrantClient(api_key=settings.QDRANT_API_KEY,url=settings.QDRANT_URL,timeout=120)

def save_processed_locally(data:dict,filename:str,source_type:str):
    file_path=os.path.join(DATA_DIR,source_type)
    os.makedirs(file_path,exist_ok=True)
    destination_file=os.path.join(file_path,f'{filename}.json')
    with open(destination_file,'w',encoding='UTF-8') as f:
        json.dump(data,f,ensure_ascii=False,indent=4)
    return destination_file
def process_files(file_path:str,source_type:str,file_name:str):
    with logfire.span('Processing Files...',file=file_name,source=source_type):
        try:
            file_type=file_name.split('.')[-1]
            if file_type=='pdf':
                text=parser_pdf(file_path)
            elif  file_type in['html','htm']:
                text=parser_html(file_path)
            elif file_type=='txt':
                text=parser_txt(file_path)
            elif file_type in ['docx','pptx']:
                text=parser_ms_office(file_path)
            else:
                logfire.warning(f'Unsupported file type {file_name}')
                return
            if not text or not text.strip():
                logfire.warning(f'Empty text for {file_type}')
            chunks=chunk_text(text,1500)
            if not chunks:
                return
            processed_file={'file name':file_name,'chunks':chunks,'source type':source_type}
            save_processed_locally(data=processed_file,filename=file_name,source_type=source_type)
            logfire.info(f'Processed {file_name} successfully')
            with logfire.span('creating Embeddings...'):
                embeddings=embed_text(chunks)
                points=[PointStruct(id=uuid.uuid4(),vector=vector,payload={"text": chunk,"source": file_name,"source_type": source_type },
                    ) for vector ,chunk in zip(embeddings,chunks)]
            qdrant_client.upsert(
                collection_name=settings.QDRANT_COLLECTION,
                points=points,
            )
            logfire.info(f"Indexed {len(points)} points to Qdrant from {file_name}.")

        except Exception as e:
             logfire.error(f"Failed to process {file_name}: {e}")
def process_directory(dir_path:str,source_type:str):
    with logfire.span('checking directory'):
         files=[f for f in os.listdir(dir_path) if os.path.isfile(os.path.join(dir_path,f))]
         logfire.info(f"Found {len(files)} files in {dir_path}.")
         for file_name in files:
             try:
                 process_files(source_type=source_type,file_path=os.path.join(dir_path,file_name),file_name=file_name)
             except Exception:
                    logfire.exception("Failed to process file", filename=file_name)

def run_universal_ingestion(base_dir: str, explicit_source_type: str = None, wipe: bool = False):
    with logfire.span("Universal Ingestion Started", base_directory=base_dir):
        embed_size=get_embedding_dimension()
        if not qdrant_client.collection_exists(settings.QDRANT_COLLECTION):
            qdrant_client.create_collection(
                collection_name=settings.QDRANT_COLLECTION,
                vectors_config=models.VectorParams(
                    size=embed_size,
                    distance=models.Distance.COSINE,
                ),
            )
        subdirs = [d for d in os.listdir(base_dir)if os.path.isdir(os.path.join(base_dir, d))]
        if not subdirs:
            if explicit_source_type:
                source_type = explicit_source_type
            else:
                base_name = os.path.basename(os.path.normpath(base_dir)).lower()
                source_type = (
                    "true" if "true" in base_name
                    else "noisy" if "noisy" in base_name
                    else "general"
                )
            logfire.info(f"No sub-folders found — processing '{base_dir}' as '{source_type}'.")
            process_directory(base_dir, source_type)
        else:
            for subdir in subdirs:
                source_type = (
                    "true" if "true" in subdir.lower()
                    else "noisy" if "noisy" in subdir.lower()
                    else subdir
                )
                process_directory(os.path.join(base_dir, subdir), source_type)


print(sys.argv)
# https://logfire-us.pydantic.dev/vaisakhk077/starter-project/agent-setup.md?setup=6aff0a87.8f0c34aa5ee34caba20b0c65731cc5ff.mOik3Wq-MJ4PtQGtO34lVQ&attempt=9c642e27-ac4e-4f25-b585-25a6d4c7d11b

if __name__ == "__main__":
    #   python -m app.INGESTION.loader.processor.DATA
    # python - m app.INGESTION.loader.processor.DATA/true_data
    wipe_requested = "--wipe" in sys.argv
    clean_args = [a for a in sys.argv if a != "--wipe"]
    target_dir = clean_args[1] if len(clean_args) > 1 else "DATA"
    explicit_type = clean_args[2] if len(clean_args) > 2 else None
    if not os.path.exists(target_dir):
        print(f"Error: path '{target_dir}' does not exist.")
        sys.exit(1)

    run_universal_ingestion(target_dir, explicit_source_type=explicit_type, wipe=wipe_requested)
    logfire.info("Ingestion job completed.")
