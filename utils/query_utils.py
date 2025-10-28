from langchain.embeddings import GoogleGenerativeAIEmbeddings

def retrieve_relevant_docs(query, index, top_k=3, namespace="medical_docs"):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    query_embedding = embeddings.embed_query(query)
    results = index.query(vector=query_embedding, top_k=top_k, include_metadata=True, namespace=namespace)
    
    docs = [match['metadata']['text'] for match in results['matches']]
    return docs
