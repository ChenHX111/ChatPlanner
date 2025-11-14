# /mnt/TPC_LLMAgent/agent/run_agent_llama3.py
import os, json
from agent.graph_full import build_graph_full, AgentState

CHAT_MODEL = os.environ.get("CHAT_MODEL",
    "/mnt/TPC_LLMAgent/data/models/llama3_8b_instruct_ms/LLM-Research/Meta-Llama-3-8B-Instruct")
PARSER_BASE = os.environ.get("PARSER_BASE", CHAT_MODEL)
PARSER_LORA = os.environ.get("PARSER_LORA",
    "/mnt/TPC_LLMAgent/outputs/llama3_8b_lora")

RAG_JSONL = os.environ.get("RAG_JSONL",
    "/mnt/TPC_LLMAgent/data/london_transit_rag_set_cleaned.jsonl")
RAG_IDX_DIR = os.environ.get("RAG_IDX_DIR",
    "/mnt/TPC_LLMAgent/data/rag_bge_small")
RAG_INDEX_NPZ  = os.path.join(RAG_IDX_DIR, "rag_index.npz")
RAG_INDEX_META = os.path.join(RAG_IDX_DIR, "rag_meta.json")

def main():
    app = build_graph_full(
        chat_model_dir=CHAT_MODEL,
        parser_base_dir=PARSER_BASE,
        parser_lora_dir=PARSER_LORA,
        rag_mode="embed",
        rag_jsonl_path=RAG_JSONL,
        rag_index_npz=RAG_INDEX_NPZ,
        rag_index_meta=RAG_INDEX_META,
        embedding_model="BAAI/bge-small-en-v1.5",
        query_prefix="",   # try "query: " if you built docs with "passage: "
        criteria_threshold=0.6,
    )

    user_query = "I want to get from Central Station to Museum District by 18:00, avoid crowds and prefer safe routes."
    state = AgentState(user_message=user_query)
    out = app.invoke(state)

    print("\n--- Parsed JSON ---")
    print(json.dumps(out.parsed, ensure_ascii=False, indent=2))
    print("\n--- Presented Solutions (Markdown) ---")
    print(out.last_output_md)

    out.user_message = "Give me Pareto front for time vs sightseeing"
    out = app.invoke(out)
    print("\n--- Pareto Response ---")
    print(out.last_output_md)

if __name__ == "__main__":
    main()
