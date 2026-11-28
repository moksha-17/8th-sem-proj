"""Optional local semantic retrieval. Import only when explicitly requested."""
from sklearn.metrics.pairwise import cosine_similarity


def semantic_scores(topics, query, model_path):
    from sentence_transformers import SentenceTransformer
    # Local model only; no automatic download or paid API call.
    model = SentenceTransformer(model_path, local_files_only=True)
    texts = [t["title"] + " " + t["keywords"] for t in topics]
    vectors = model.encode([query] + texts, normalize_embeddings=True)
    scores = cosine_similarity(vectors[:1], vectors[1:]).ravel()
    return {t["id"]: float(s) for t, s in zip(topics, scores)}
