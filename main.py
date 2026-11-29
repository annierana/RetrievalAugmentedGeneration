"""
PDF ingestion and embedding pipeline.
This script:
  1. Reads a PDF file page-by-page into LangChain `Document` objects.
  2. Splits those documents into small overlapping text chunks.
  3. Embeds each chunk with a sentence-transformers model (all-MiniLM-L6-v2).

It is intended as a minimal, dependency-light starting point for a RAG
(retrieval-augmented generation) pipeline: the resulting `vectors` can be
stored in a vector database and later queried by similarity.
"""

import sys

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

# Path to the source PDF (ISO 27001 standard document in this example).
PDF_PATH = "iso27001.pdf"

# Embedding model:
#   - all-MiniLM-L6-v2 is a small (~80MB), fast, 384-dim sentence encoder.
#   - normalize_embeddings=True makes vectors unit-length, so cosine
#     similarity reduces to a plain dot product (good for most vector stores).
model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={"normalize_embeddings": True},
)


def read_pdf(path):
    """
    Load a PDF and return a list of LangChain `Document` objects.

    Each Document corresponds to one page and carries metadata:
      - source: the original file path
      - page:   1-based page number (human-friendly)

    Pages with no extractable text (e.g. scanned images without OCR)
    are skipped, since they would otherwise pollute the embedding index.
    """
    docs = []
    reader = PdfReader(path)
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if not text.strip():
            continue  # skip pages without extractable text
        docs.append(
            Document(
                page_content=text,
                metadata={"source": path, "page": i + 1},
            )
        )
    return docs


def main():
    """
    Run the full pipeline: PDF -> Documents -> Chunks -> Vectors.
    Each stage prints a summary so you can sanity-check the output size.
    """
    # ---- Stage 1: read the PDF into per-page Documents ----
    try:
        docs = read_pdf(PDF_PATH)
    except FileNotFoundError:
        sys.exit(f"PDF not found: {PDF_PATH}")

    if not docs:
        sys.exit("No extractable text found in the PDF.")

    print(f"Pages: {len(docs)}")
    print(docs[0])

    # ---- Stage 2: split pages into small overlapping chunks ----
    # chunk_size / chunk_overlap are measured in *tokens* (tiktoken).
    # 110/10 keeps chunks very small — useful for fine-grained retrieval,
    # but increase both values if you need more surrounding context.
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=110,
        chunk_overlap=10,
    )

    chunks = splitter.split_documents(docs)
    print(f"Chunks: {len(chunks)}")
    if chunks:
        print(chunks[0])

    # ---- Stage 3: embed every chunk into a dense vector ----
    # `embed_documents` returns one 384-dim float vector per input string,
    # in the same order as `texts`.
    texts = [chunk.page_content for chunk in chunks]
    vectors = model.embed_documents(texts)

    print(f"Vectors: {len(vectors)}")
    if vectors:
        print(vectors[0])


if __name__ == "__main__":
    main()