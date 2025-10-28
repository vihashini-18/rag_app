import pinecone

def create_index(api_key, index_name="medical-index", dimension=768, metric="cosine"):
    pinecone.init(api_key=api_key)
    if index_name not in pinecone.list_indexes():
        pinecone.create_index(name=index_name, dimension=dimension, metric=metric)
        print(f"✅ Created Pinecone index: {index_name}")
    else:
        print(f"ℹ️ Index '{index_name}' already exists.")
