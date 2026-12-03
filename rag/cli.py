import argparse
from pathlib import Path
from pypdf import PdfReader
from rag.pipeline import generate_answer

def load_pdf_chunks(path: Path) -> list[dict]:
    reader = PdfReader(path)
    chunks = []
    
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            chunks.append({
                "text": text,
                "source": path.name,
                "page": page_number,
            })
    return chunks

def main():
    parser = argparse.ArgumentParser(description="Ask questions about a PDF.")
    parser.add_argument("pdf", type=Path, help="Path to a text-based PDF")
    args = parser.parse_args()

    if not args.pdf.is_file():
        parser.exit(1, f"File not found: {args.pdf}\n")

    chunks = load_pdf_chunks(args.pdf)
    if not chunks:
        parser.exit(1, "No readable text found. Try a PDF with selectable text.\n")

    print(f"Loaded {args.pdf.name} ({len(chunks)} pages with text).")
    print("Type a question, or /quit to exit.")

    while True:
        question = input("\nQuestion: ").strip()
        if question == "/quit":
            break
        if not question:
            continue

        result = generate_answer(question, chunks)
        print(f"\nAnswer: {result['answer']}")

        for source in result["sources"]:
            print(f"  [{source['id']}] {source['source']}, page {source['page']}")


if __name__ == "__main__":
    main()