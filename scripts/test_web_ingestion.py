import logging
from app.ingestion.web_loader import WebLoader
from app.ingestion.cleaner import clean_text
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
def main():
    urls = [
        "https://docs.python.org/3/tutorial/index.html",
        "https://fastapi.tiangolo.com/"
    ]
    loader = WebLoader(timeout=15)
    documents = loader.load_urls(urls)
    if not documents:
        raise SystemExit(
            "No documents were loaded. Check the URLs and network."
        )
    print("\n========== INGESTION RESULTS ==========")
    for index, document in enumerate(documents, start=1):
        cleaned_content = clean_text(
            document.page_content
        )
        print(f"\nDocument {index}")
        print("Title:", document.metadata["title"])
        print("Source:", document.metadata["source"])
        print("Original characters:", len(document.page_content))
        print("Cleaned characters:", len(cleaned_content))
        print("Content preview:")
        print(cleaned_content[:500])

    print("\nTotal documents loaded:", len(documents))
if __name__ == "__main__":
    main()
