# /mnt/TPC_LLMAgent/agent/build_rag_index.py
import os, argparse
from agent.rag_simple import HFTextEncoder, build_index_from_jsonl

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True, help="JSONL with fields like: text OR instruction (and optional output)")
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5",
                    help="HF embedding model (local path or HF id). e.g., BAAI/bge-small-en-v1.5, intfloat/e5-small-v2")
    ap.add_argument("--out_dir", required=True, help="Directory to write rag_index.npz and rag_meta.json")
    ap.add_argument("--doc_prefix", default="", help="Optional prefix for docs (e.g., 'passage: ' for E5/BGE)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--fields", default="text,content,instruction",
                    help="Comma-separated field candidates in priority order.")
    ap.add_argument("--include_output", action="store_true",
                    help="If set, append the 'output' field (when present) to the indexed text.")
    args = ap.parse_args()

    fields = [f.strip() for f in args.fields.split(",") if f.strip()]
    enc = HFTextEncoder(args.model)
    npz_path, meta_path = build_index_from_jsonl(
        args.jsonl,
        args.out_dir,
        enc,
        doc_prefix=args.doc_prefix,
        batch_size=args.batch,
        field_candidates=fields,
        include_output=args.include_output,
    )
    print("Wrote index:", npz_path)
    print("Wrote meta:", meta_path)

if __name__ == "__main__":
    main()
