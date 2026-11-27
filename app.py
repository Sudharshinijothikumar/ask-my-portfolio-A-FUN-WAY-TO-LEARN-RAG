import os
from flask import Flask, render_template, request, jsonify
from groq import Groq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
from dotenv import load_dotenv
load_dotenv()  # Automatically loads 
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

# --- STEP 1: KNOWLEDGE PREPARATION (Runs once at startup) ---
with open("profile.md", "r", encoding="utf-8") as f:
    # Split profile.md into chunks using "## " headings
    chunks = [c.strip() for c in f.read().split("## ") if c.strip()]


vectorizer = TfidfVectorizer(ngram_range=(1, 2))
chunk_vectors = vectorizer.fit_transform(chunks)


def retrieve(question, top_k=2):
    """STEP 2: RETRIEVAL - Find top matching chunks via TF-IDF"""
    q_vec = vectorizer.transform([question])
    scores = cosine_similarity(q_vec, chunk_vectors).flatten()

    
    if scores.max() == 0:
        return chunks[0]

    top_indices = scores.argsort()[-top_k:][::-1]
    return "\n\n".join([chunks[i] for i in top_indices if scores[i] > 0])


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    question = request.json.get("question", "")
    context = retrieve(question)

    if not context:
        return jsonify({"answer": "I only know details from Karthikraja's portfolio! Try asking about his skills, ELGI internship, or projects."})

    # --- STEP 3 & 4: AUGMENTATION + GENERATION (Groq LLM) ---
    prompt = f"""You are a helpful portfolio assistant for Karthikraja Sivakumar.
Answer the user's question using ONLY the context below. Keep it concise (2-3 sentences).
If the answer isn't in the context, say you don't have that information.

Context:
{context}

Question: {question}"""

    completion = client.chat.completions.create(
        model="openai/gpt-oss-120b",  # Free-tier open-weight model on Groq
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return jsonify({"answer": completion.choices[0].message.content})


if __name__ == "__main__":
    app.run(debug=True)