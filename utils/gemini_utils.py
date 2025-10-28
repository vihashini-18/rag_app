import google.generativeai as genai

def init_gemini(api_key):
    genai.configure(api_key=api_key)

def generate_answer(context, query, model_name="gemini-1.5-flash"):
    prompt = f"""You are a medical assistant.
Context: {context}
Question: {query}
Answer with accurate medical details in simple language."""
    
    model = genai.GenerativeModel(model_name)
    response = model.generate_content(prompt)
    return response.text
