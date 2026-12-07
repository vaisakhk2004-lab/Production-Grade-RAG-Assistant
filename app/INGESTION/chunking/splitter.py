from typing import List
import logfire
import re
from langchain_text_splitters  import RecursiveCharacterTextSplitter
# def chunk_text(text:str, chunk_size:int) -> List[str]:
#     with logfire.span('chunking text'):
#         splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=chunk_size)
#         chunks = splitter.split_text(text)


def chunk_text(text:str,chunk_size:int,overlap:int=150) -> List[str]:
    with logfire.span('chunking text'):
        if len(text)<chunk_size:
            return [text]
        sentences = re.split(r"(?<=[.!?])\s+", text)
        chunks=[]
        current_chunk = ""
        for sentence in sentences:
            if len(sentence)>chunk_size:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    current_chunk=""
                step_size=chunk_size-overlap
                chunks.extend(sentence[i:i+chunk_size] for i in range(0, len(sentence), step_size))
            elif len(sentence)+len(current_chunk)<=chunk_size:
                current_chunk+=sentence+" "
            else:
                chunks.append(current_chunk.strip())
                current_chunk=sentence +  " "
        if current_chunk.strip()!="":
            chunks.append(current_chunk.strip())
        return chunks







