from app.vectorstore import search_chunks
 
results = search_chunks("where is the company based?", top_k=3)
 
for doc, meta, dist in zip(
    results["documents"][0],
    results["metadatas"][0],
    results["distances"][0],
):
    print(f"[{meta['source']} chunk {meta['chunk_index']}] (distance={dist:.3f})")
    print(doc[:150], "...")
    print()
