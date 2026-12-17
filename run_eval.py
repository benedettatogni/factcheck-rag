"""Compare retrievers. Usage:
  python run_eval.py --sample                 # toy data, BM25 only (no downloads)
  python run_eval.py --sample --dense         # + embeddings and hybrid
  python run_eval.py --sample --dense --rerank   # + hybrid with cross-encoder reranker
  python make_queries.py --xfact x-fact/data/x-fact   # once, needs an LLM
  python run_eval.py --xfact x-fact/data/x-fact --dense --rerank
"""
import argparse
import json

from src.data import Query, load_jsonl, load_multiclaim, load_xfact
from src.evaluate import evaluate
from src.retrieval import BM25Retriever, DenseRetriever, HybridRetriever, Reranker

p = argparse.ArgumentParser()
p.add_argument("--sample", action="store_true")
p.add_argument("--multiclaim")
p.add_argument("--xfact", help="folder x-fact/data/x-fact")
p.add_argument("--queries", default="data/xfact_queries.jsonl")
p.add_argument("--dense", action="store_true")
p.add_argument("--rerank", action="store_true", help="add hybrid + cross-encoder reranker (needs --dense)")
p.add_argument("--k", type=int, default=10)
args = p.parse_args()

if args.rerank and not args.dense:
    p.error("--rerank needs --dense (the reranker reorders the hybrid candidates)")

if args.xfact:
    fcs = load_xfact(args.xfact)
    qs = [Query(**{k: v for k, v in json.loads(l).items() if k != "kind"}) for l in open(args.queries, encoding="utf-8")]
elif args.multiclaim:
    fcs, qs = load_multiclaim(args.multiclaim)
else:
    fcs, qs = load_jsonl("data/sample_factchecks.jsonl", "data/sample_queries.jsonl")
print(f"{len(fcs)} fact-checks, {len(qs)} queries\n")

bm25 = BM25Retriever(fcs)
systems = {"BM25": bm25.search}
if args.dense:
    dense = DenseRetriever(fcs)
    hybrid = HybridRetriever([bm25, dense])
    systems["Dense (e5)"] = dense.search
    systems["Hybrid (RRF)"] = hybrid.search

    if args.rerank:
        reranker = Reranker()

        def hybrid_rerank(text, k=10):
            # Same logic as the service: take max(k, 20) hybrid candidates, keep the top k after reranking
            candidates = hybrid.search(text, k=max(k, 20))
            return reranker.rerank(text, candidates, k=k)

        systems["Hybrid + rerank"] = hybrid_rerank

print(f"{'System':<16} {'success@' + str(args.k):>11} {'MRR':>7}")
for name, search in systems.items():
    m = evaluate(search, qs, args.k)
    print(f"{name:<16} {m[f'success@{args.k}']:>11.3f} {m['MRR']:>7.3f}")
