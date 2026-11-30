"""
Phase 2 - map the COVID segments with topic modelling, then draw the Phase 3 annotation sample.

Backends (chosen automatically, or with --backend):
    bertopic   sentence-transformers embeddings + BERTopic   (pip install bertopic sentence-transformers)
    embed      sentence-transformers embeddings + k-means    (pip install sentence-transformers)
    tfidf      TF-IDF + NMF, scikit-learn only               (always available; no download needed)

Outputs (in --out):
    segment_topics.csv      segments.csv + topic id/label
    topics.csv              topic id, label, top words, size, 3 example segments
    topic_by_month.csv      share of segments in each topic per month
    topic_by_month.png      same, as a chart (if matplotlib is installed)
    annotation_sample.csv   segments drawn across topic x month, split by CONVERSATION into
                            development / calibration / test (no conversation in two sets)

Usage:
    python phase2_topics.py --out out/ [--backend tfidf] [--n-topics 15]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from config import N_TOPICS, EMBEDDING_MODEL, ANNOTATION_SEGMENTS, SPLIT, RANDOM_SEED

SPEAKER_PREFIX = re.compile(r"^[AB]\s*:\s*", flags=re.MULTILINE)
FILLERS = ["um", "uh", "yeah", "like", "know", "mean", "just", "really", "think", "gonna", "okay", "oh",
           "right", "kind", "sort", "thing", "things", "lot", "going", "got", "get", "actually", "pretty",
           "mhm", "hmm", "yes", "well", "say", "said", "stuff", "guess", "don", "didn", "ve", "ll", "re", "s", "t"]


def clean(text: str) -> str:
    return SPEAKER_PREFIX.sub("", text)


def backend_available(name: str) -> bool:
    try:
        if name in ("bertopic", "embed"):
            import sentence_transformers  # noqa: F401
        if name == "bertopic":
            import bertopic  # noqa: F401
        return True
    except ImportError:
        return False


def topics_tfidf(docs, k):
    from sklearn.decomposition import NMF
    from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
    vec = TfidfVectorizer(stop_words=list(ENGLISH_STOP_WORDS.union(FILLERS)), min_df=2, max_df=0.6,
                          ngram_range=(1, 2), token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b")
    X = vec.fit_transform(docs)
    k = min(k, X.shape[0] - 1, X.shape[1] - 1)
    nmf = NMF(n_components=k, random_state=RANDOM_SEED, init="nndsvda", max_iter=500)
    W = nmf.fit_transform(X)
    terms = np.array(vec.get_feature_names_out())
    words = [", ".join(terms[np.argsort(c)[::-1][:8]]) for c in nmf.components_]
    return W.argmax(1), words


def topics_embed(docs, k):
    from sentence_transformers import SentenceTransformer
    from sklearn.cluster import KMeans
    from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
    emb = SentenceTransformer(EMBEDDING_MODEL).encode(docs, show_progress_bar=True, normalize_embeddings=True)
    labels = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10).fit_predict(emb)
    # describe each cluster by its distinctive words (class-based TF-IDF, as BERTopic does)
    joined = [" ".join(np.array(docs)[labels == i]) for i in range(k)]
    vec = TfidfVectorizer(stop_words=list(ENGLISH_STOP_WORDS.union(FILLERS)), token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b")
    M = vec.fit_transform(joined).toarray()
    terms = np.array(vec.get_feature_names_out())
    words = [", ".join(terms[np.argsort(r)[::-1][:8]]) for r in M]
    np.save("segment_embeddings.npy", emb)
    return labels, words


def topics_bertopic(docs, k):
    from bertopic import BERTopic
    from sentence_transformers import SentenceTransformer
    from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
    model = BERTopic(embedding_model=SentenceTransformer(EMBEDDING_MODEL), nr_topics=k,
                     vectorizer_model=CountVectorizer(stop_words=list(ENGLISH_STOP_WORDS.union(FILLERS))),
                     calculate_probabilities=False, verbose=True)
    labels, _ = model.fit_transform(docs)
    info = model.get_topic_info().set_index("Topic")
    uniq = sorted(set(labels))
    remap = {t: i for i, t in enumerate(uniq)}
    words = [", ".join(w for w, _ in (model.get_topic(t) or [])[:8]) or "outliers" for t in uniq]
    return np.array([remap[t] for t in labels]), words


def draw_annotation_sample(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Stratified over topic x month, then split by conversation into dev / calibration / test."""
    rng = np.random.default_rng(RANDOM_SEED)
    strata = df.groupby(["topic", "month"], dropna=False)
    per = max(1, n // max(1, strata.ngroups))
    picked = strata.apply(lambda g: g.sample(min(len(g), per), random_state=RANDOM_SEED), include_groups=False)
    picked = picked.reset_index(level=[0, 1]).reset_index(drop=True)
    if len(picked) < n:  # top up at random from what is left
        rest = df[~df.segment_id.isin(picked.segment_id)]
        picked = pd.concat([picked, rest.sample(min(len(rest), n - len(picked)), random_state=RANDOM_SEED)])
    picked = picked.head(n)

    convs = np.array(picked.conversation_id.unique(), dtype=object)
    rng.shuffle(convs)
    cuts = np.cumsum([SPLIT["development"], SPLIT["calibration"]]) * len(convs)
    sets = {c: ("development" if i < cuts[0] else "calibration" if i < cuts[1] else "test")
            for i, c in enumerate(convs)}
    picked["set"] = picked.conversation_id.map(sets)
    for col in ["coder1_domain", "coder1_behaviour", "coder2_domain", "coder2_behaviour", "agreed_domain", "notes"]:
        picked[col] = ""
    return picked.sort_values(["set", "conversation_id", "first_turn"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path, help="folder with Phase 1 outputs; results go here too")
    ap.add_argument("--backend", choices=["auto", "bertopic", "embed", "tfidf"], default="auto")
    ap.add_argument("--n-topics", type=int, default=N_TOPICS)
    ap.add_argument("--n-annotate", type=int, default=ANNOTATION_SEGMENTS)
    args = ap.parse_args(argv)

    seg = pd.read_csv(args.out / "segments.csv")
    if seg.empty:
        raise SystemExit("segments.csv is empty - run phase1_prepare.py first, or lower MIN_KEYWORD_HITS.")
    docs = seg["text"].map(clean).tolist()

    backend = args.backend
    if backend == "auto":
        backend = next(b for b in ["bertopic", "embed", "tfidf"] if backend_available(b))
    print(f"Topic backend: {backend} on {len(docs)} segments")
    fn = {"bertopic": topics_bertopic, "embed": topics_embed, "tfidf": topics_tfidf}[backend]
    labels, words = fn(docs, args.n_topics)

    seg["topic"] = labels
    seg["topic_words"] = seg["topic"].map(dict(enumerate(words)))
    seg.to_csv(args.out / "segment_topics.csv", index=False)

    topics = (seg.groupby("topic").agg(size=("segment_id", "size"),
                                       examples=("text", lambda t: "\n---\n".join(t.head(3).str[:400])))
              .reset_index())
    topics["top_words"] = topics["topic"].map(dict(enumerate(words)))
    topics["your_label (fill in)"] = ""
    topics = topics.sort_values("size", ascending=False)
    topics.to_csv(args.out / "topics.csv", index=False)

    by_month = pd.crosstab(seg["month"], seg["topic"], normalize="index").round(3)
    by_month.to_csv(args.out / "topic_by_month.csv")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        top = topics["topic"].head(6).tolist()
        ax = by_month[top].plot(figsize=(9, 4.5), marker="o", linewidth=1.5)
        ax.set_ylabel("Share of COVID segments")
        ax.set_xlabel("Month (2020)")
        ax.set_title("Six largest COVID topics by month")
        ax.legend([f"T{t}: {', '.join(words[t].split(', ')[:3])}" for t in top], fontsize=8, frameon=False,
                  loc="upper left", bbox_to_anchor=(1, 1))
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        plt.savefig(args.out / "topic_by_month.png", dpi=150)
    except ImportError:
        pass

    sample = draw_annotation_sample(seg, args.n_annotate)
    sample.to_csv(args.out / "annotation_sample.csv", index=False)

    print("\nTopics (largest first):")
    for r in topics.head(args.n_topics).itertuples():
        print(f"  T{r.topic:>2} n={r.size:<5} {r.top_words}")
    print("\nAnnotation sample:", sample["set"].value_counts().to_dict(),
          f"from {sample.conversation_id.nunique()} conversations")


if __name__ == "__main__":
    main()
