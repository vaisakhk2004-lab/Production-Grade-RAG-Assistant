import logfire
from pypdf import PdfReader
import pdfplumber

def parser_pdf(file_path):
    with logfire.span("PDF Parsing (local)", filename=file_path):
        try:
            reader = PdfReader(file_path)
            texts:list[str]= []
            blanks:list[int]= []
            for i,page in enumerate(reader.pages):
                text=page.extract_text()
                if text.strip():
                    texts.append(text)
                else:
                    blanks.append(i+1)
            if blanks:
                logfire.info(f"pypdf returned blank on pages {blanks} — retrying with pdfplumber.")
                try:
                    with pdfplumber.open(file_path) as pdf:
                        for blank_pages in blanks:
                            page=pdf.pages[blank_pages-1]
                            page_text=page.extract_text() or ""
                            if  page_text.strip():\
                                texts.append(page_text)
                except Exception as plumber_err:
                    logfire.warning(f"pdfplumber fallback failed: {plumber_err}")
            full_text= "\n".join(texts)
            if not full_text.strip():
                logfire.warning(f"No text extracted from {file_path}. File may be fully image-based.")
            else:
                logfire.info(f"Extracted {len(full_text)} characters from {file_path}.")

            return full_text
        except Exception as e:
            logfire.error(f"PDF Parse Failed for {file_path}: {e}")
            raise e








