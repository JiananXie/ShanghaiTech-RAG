"""
debug_retrieval.py — Compare retrieval results for similar queries.

Usage:
    python3 debug_retrieval.py "上海科技大学有几个学院" "上海科技大学有几个学院？"
    python3 debug_retrieval.py "上海科技大学有几个学院" "上海科技大学有几个学院？" --top_k 10
"""
import sys
import numpy as np
from retrieval import load_index

def cosine_sim(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def compare_queries(query_a: str, query_b: str, top_k: int = 5):
    print("=" * 70)
    print("  🔍 Retrieval Comparison Debugger")
    print("=" * 70)

    # Load retriever
    print("\n📦 Loading retriever (FAISS index + embedding model)...")
    retriever = load_index()
    emb = retriever.embedder

    # Embed both queries
    print(f"\n📐 Query A: {query_a!r}")
    print(f"📐 Query B: {query_b!r}")

    emb_a = emb.encode([query_a], show_progress=False)[0]
    emb_b = emb.encode([query_b], show_progress=False)[0]

    # Compare embeddings
    sim = cosine_sim(emb_a, emb_b)
    l2_dist = float(np.linalg.norm(emb_a - emb_b))

    print(f"\n📊 Embedding Comparison (1024-dim):")
    print(f"   Cosine Similarity:  {sim:.6f}  {'🟢 nearly identical' if sim > 0.999 else '🟡 minor diff' if sim > 0.99 else '🔴 significant diff'}")
    print(f"   L2 Distance:        {l2_dist:.6f}")
    print(f"   L2 per dimension:   {l2_dist / 1024:.8f}")

    # Retrieve for both
    hits_a = retriever.retrieve(query_a, top_k=top_k)
    hits_b = retriever.retrieve(query_b, top_k=top_k)

    # Overlap analysis
    ids_a = {h.chunk_id for h in hits_a}
    ids_b = {h.chunk_id for h in hits_b}
    overlap = ids_a & ids_b
    only_a = ids_a - ids_b
    only_b = ids_b - ids_a

    print(f"\n📋 Top-{top_k} Overlap Analysis:")
    print(f"   Shared:      {len(overlap)} / {top_k}")
    print(f"   Only in A:   {len(only_a)}")
    print(f"   Only in B:   {len(only_b)}")

    # Print side-by-side comparison
    print(f"\n{'─' * 70}")
    print(f"{'Rank':<6} {'Query A':<45} {'Query B':<45}")
    print(f"{'─' * 70}")

    for rank in range(top_k):
        ha = hits_a[rank] if rank < len(hits_a) else None
        hb = hits_b[rank] if rank < len(hits_b) else None

        a_str = f"{ha.title[:35]} [{ha.score:.4f}]" if ha else "—"
        b_str = f"{hb.title[:35]} [{hb.score:.4f}]" if hb else "—"

        marker = ""
        if ha and hb:
            if ha.chunk_id == hb.chunk_id:
                marker = "✓"
            else:
                marker = "✗ DIFF"

        print(f"{rank+1:<6} {a_str:<45} {b_str:<45} {marker}")

    # Show diff details
    if only_a or only_b:
        print(f"\n{'─' * 70}")
        print("🔎 Detailed Diff:")

        if only_a:
            print(f"\n  📌 Only in Query A:")
            for hid in only_a:
                h = next(x for x in hits_a if x.chunk_id == hid)
                print(f"     [{h.score:.4f}] {h.title}")
                print(f"     → {h.text[:120]}...")

        if only_b:
            print(f"\n  📌 Only in Query B:")
            for hid in only_b:
                h = next(x for x in hits_b if x.chunk_id == hid)
                print(f"     [{h.score:.4f}] {h.title}")
                print(f"     → {h.text[:120]}...")

    # Recommendation
    print(f"\n{'─' * 70}")
    if sim > 0.999:
        print("✅ Recommendation: Embeddings nearly identical. The diff is likely")
        print("   caused by FAISS IVF approximation (nprobe too low). Try increasing")
        print("   IVF_NPROBE in retrieval.py or accept minor ranking variance.")
    else:
        print("⚠️  Recommendation: Embeddings are measurably different. Consider")
        print("   normalizing query text before embedding (e.g. strip trailing")
        print("   punctuation like ？?！!。). See suggested fix below.")

        print("\n   Suggested fix — add to retriever_service.py search endpoint:")
        print('   query = req.query.rstrip("？！?！。，、., ")')
        print("   # Then pass the normalized query to retriever.retrieve(query)")

    print("=" * 70)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python3 debug_retrieval.py 'query_a' 'query_b' [--top_k N]")
        print("Example:")
        print('  python3 debug_retrieval.py "上海科技大学有几个学院" "上海科技大学有几个学院？"')
        sys.exit(1)

    qa = sys.argv[1]
    qb = sys.argv[2]
    k = 5
    if len(sys.argv) > 3 and sys.argv[3] == "--top_k":
        k = int(sys.argv[4])

    compare_queries(qa, qb, top_k=k)
