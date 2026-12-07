import logfire
from unstructured.partition.auto import partition
def parser_ms_office(filepath):
    with logfire.span('Reading Office Files..📑'):
        try:
            elements=partition(filepath)
            text='\n'.join([str(element) for element in elements])
            if not text.strip():
                logfire.warning(f"⚠️ Unstructured returned empty text for {filepath}")
            else:
                logfire.info(f"✅ Successfully parsed {len(text)} characters")
            return text
        except Exception as e:
                logfire.error(f"❌ Office Parse Failed: {e}")
                raise e