from typing import List, Dict

def retrieve(question: str, documents: List[Dict], top_k: int = 5):
    """Semantic retrieval when sentence-transformers is installed; keyword fallback for demo reliability."""
    try:
        from sentence_transformers import SentenceTransformer, util
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        corpus = [d["title"] + ". " + d["text"] for d in documents]
        q_emb = model.encode(question, convert_to_tensor=True, normalize_embeddings=True)
        d_emb = model.encode(corpus, convert_to_tensor=True, normalize_embeddings=True)
        scores = util.cos_sim(q_emb, d_emb)[0]
        indices = scores.argsort(descending=True)[:top_k].tolist()
        return [documents[i] for i in indices], "Sentence Transformers semantic retrieval"
    except Exception:
        terms = [t.lower().strip(".,?!") for t in question.split() if len(t) > 3]
        scored = []
        for d in documents:
            haystack = (d["title"] + " " + d["text"] + " " + d["scope"]).lower()
            score = sum(1 for term in terms if term in haystack)
            if score:
                scored.append((score, d))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [d for _, d in scored[:top_k]], "Keyword fallback (model unavailable)"
