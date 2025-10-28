import pinecone

def check_index(api_key, index_name):
    pinecone.init(api_key=api_key)
    index = pinecone.Index(index_name)
    stats = index.describe_index_stats()
    print("📊 Index stats:", stats)
