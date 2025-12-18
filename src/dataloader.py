import re
from langchain.schema import Document
from langchain_community.document_loaders import PyPDFLoader
from pathlib import Path



def clean_text(text):
    # 1. Remove common headers/footers (repeated lines across pages)
    # Example: lines with ALL CAPS small text, repeated page title, company name etc.
    lines = text.split("\n")
    
    cleaned_lines = []
    for line in lines:
        # remove lines that are too short or repeated patterns
        if re.match(r"^\s*\d+\s*$", line):  # Page numbers alone
            continue
        if re.match(r"^\s*Page\s*\d+\s*of\s*\d+\s*$", line, re.IGNORECASE):
            continue
        if len(line.strip()) < 2:
            continue
        cleaned_lines.append(line)

    text = "\n".join(cleaned_lines)

    # 2. Remove table borders/noise
    text = re.sub(r"[│┃┆┇┊┋─—━┈┉·•●■□▪▫○●]+", " ", text)

    # 3. Remove multiple hyphens or underlines
    text = re.sub(r"[-_=]{3,}", " ", text)

    # 4. Remove repeated whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def load_all_documents(data_dir):
    data_path = Path(data_dir).resolve()
    print(data_path)

    documents = []

    pdf_files = list(data_path.glob("**/*.pdf"))
    print(f"Found {len(pdf_files)}")

    for pdf_file in pdf_files:
        try:
            print(f"currently loading pdf {pdf_file}")
            loader = PyPDFLoader(str(pdf_file))
            loaded_docs = loader.load()

            for doc in loaded_docs:
                cleaned_text = clean_text(doc.page_content)
                documents.append(
                    Document(page_content=cleaned_text, metadata=doc.metadata)
                )

            print(f"data loaded for {pdf_file}")

        except Exception as e:
            print(f"[DEBUG] error - {e}")

    return documents


    