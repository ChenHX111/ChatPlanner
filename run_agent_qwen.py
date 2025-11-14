# /mnt/TPC_LLMAgent/agent/run_agent_qwen.py
import os, json
import pandas as pd
from agent.graph_full import build_graph_full, AgentState

CHAT_MODEL = os.environ.get("CHAT_MODEL",
    "/mnt/TPC_LLMAgent/data/models/qwen2_5_7b_instruct/qwen/Qwen2.5-7B-Instruct")
PARSER_BASE = os.environ.get("PARSER_BASE", CHAT_MODEL)
PARSER_LORA = os.environ.get("PARSER_LORA",
    "/mnt/TPC_LLMAgent/outputs/qwen2p5_7b_lora")

# RAG assets
RAG_JSONL = os.environ.get("RAG_JSONL",
    "/mnt/TPC_LLMAgent/data/london_transit_rag_set_cleaned.jsonl")
RAG_IDX_DIR = os.environ.get("RAG_IDX_DIR",
    "/mnt/TPC_LLMAgent/data/rag_bge_small")  # where you ran build_rag_index.py
RAG_INDEX_NPZ  = os.path.join(RAG_IDX_DIR, "rag_index.npz")
RAG_INDEX_META = os.path.join(RAG_IDX_DIR, "rag_meta.json")

def as_state(x):
    if isinstance(x, AgentState):
        return x
    if isinstance(x, dict):
        try:
            return AgentState(**x)
        except Exception:
            # last resort: attach what we need
            s = AgentState()
            for k,v in x.items(): setattr(s, k, v)
            return s
    return AgentState()
    
def main():
    app = build_graph_full(
        chat_model_dir=CHAT_MODEL,
        parser_base_dir=PARSER_BASE,
        parser_lora_dir=PARSER_LORA,
        # --- RAG config ---
        rag_mode="embed",                 # "embed" | "tfidf" | "both"
        rag_jsonl_path=RAG_JSONL,         # used if index missing or tfidf/both
        rag_index_npz=RAG_INDEX_NPZ,
        rag_index_meta=RAG_INDEX_META,
        embedding_model="BAAI/bge-small-en-v1.5",
        query_prefix="",                  # for E5/BGE you can try "query: "
        # ---
        criteria_threshold=0.5,
    )

    state0 = AgentState(user_message = "I'm traveling with children and need spacious, safe routes. Please find me a route from Royal Albert Hall to Kennington by 11:15")
    out = app.invoke(state0)
    st = as_state(out)

    print("\n--- Parsed JSON ---")
    print(json.dumps(st.parsed, ensure_ascii=False, indent=2))

    print("\n--- Solutions head ---")
    if isinstance(st.solutions, pd.DataFrame):
        print(st.solutions.head())
    else:
        print("(no solutions or not a DataFrame)")

    print("\n--- Assistant output (Markdown) ---")
    print(st.last_output_md or "(empty)")

if __name__ == "__main__":
    main()
