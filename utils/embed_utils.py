# C:\rag_app\utils\embed_utils.py
import os
import pinecone

def init_pinecone(index_name: str | None = None,
                  api_key: str | None = None,
                  environment: str | None = None):
    """
    Initialize Pinecone and return a LangChain Pinecone vectorstore object.

    This function delays importing langchain_google_genai and langchain.vectorstores
    until called to avoid import-time crashes from package version mismatches.
    """
    # read env
    api_key = api_key or os.getenv("PINECONE_API_KEY")
    environment = environment or os.getenv("PINECONE_ENVIRONMENT") or os.getenv("PINECONE_ENV")
    index_name = index_name or os.getenv("PINECONE_INDEX") or "your-index-name"

    if not api_key or not environment:
        raise ValueError("Missing Pinecone API key or environment. Set PINECONE_API_KEY and PINECONE_ENVIRONMENT.")

    # initialize pinecone
    pinecone.init(api_key=api_key, environment=environment)

    # ensure index exists
    existing = pinecone.list_indexes()
    if index_name not in existing:
        raise ValueError(f"Pinecone index '{index_name}' not found. Existing indexes: {existing}")

    # Delay LangChain imports (so module import doesn't crash if packages are incompatible)
    try:
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        from langchain.vectorstores import Pinecone as LangPinecone
    except Exception as e:
        # Provide a clear actionable message
        raise ImportError(
            "Failed to import langchain Google/Vectorstore integrations. "
            "This usually means your installed LangChain-related packages are incompatible. "
            "Create a fresh venv and install compatible packages, e.g.:\n\n"
            "pip install \"langchain-core>=0.3,<0.4\" \"langchain-google-genai>=2.0,<3.0\" langchain google-genai\n\n"
            f"Underlying error: {e}"
        ) from e

    # create embeddings + vectorstore wrapper
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    vectorstore = LangPinecone.from_existing_index(index_name=index_name, embedding=embeddings)

    print("✅ Pinecone initialized and vectorstore ready.")
    return vectorstore
