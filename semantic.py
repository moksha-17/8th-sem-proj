"""Optional local semantic retrieval. Import only when explicitly requested."""
from functools import lru_cache

from sklearn.metrics.pairwise import cosine_similarity


@lru_cache(maxsize=1)
def load_local_model(model_path):
    from sentence_transformers import SentenceTransformer
    # Local model only; no automatic download or paid API call.
    return SentenceTransformer(model_path, local_files_only=True)


def semantic_scores(topics, query, model_path):
    model = load_local_model(model_path)
    texts = [t["title"] + " " + t["keywords"] for t in topics]
    vectors = model.encode([query] + texts, normalize_embeddings=True)
    scores = cosine_similarity(vectors[:1], vectors[1:]).ravel()
    return {t["id"]: float(s) for t, s in zip(topics, scores)}
