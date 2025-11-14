# /mnt/TPC_LLMAgent/agent/test_interactive.py
import os, sys, json
from agent.graph_full import (
    build_graph_full, AgentState,
    node_interpret, node_apply_action,    # for follow-ups only
)
from agent.models import load_chat_model
from pydantic import ValidationError

CHAT_MODEL = os.environ.get(
    "CHAT_MODEL",
    "/mnt/TPC_LLMAgent/data/models/qwen2_5_7b_instruct/qwen/Qwen2.5-7B-Instruct"
)
PARSER_BASE = os.environ.get(
    "PARSER_BASE",
    "/mnt/TPC_LLMAgent/data/models/qwen2_5_7b_instruct/qwen/Qwen2.5-7B-Instruct"
)
PARSER_LORA = os.environ.get(
    "PARSER_LORA",
    "/mnt/TPC_LLMAgent/outputs/qwen2p5_7b_lora"
)

# RAG index paths
RAG_JSONL = "/mnt/TPC_LLMAgent/data/london_transit_rag_set_cleaned.jsonl"
RAG_NPZ   = "/mnt/TPC_LLMAgent/data/rag_bge_small/rag_index.npz"
RAG_META  = "/mnt/TPC_LLMAgent/data/rag_bge_small/rag_meta.json"

def ensure_state_obj(x):
    """Return an AgentState no matter if the graph returned a dict or AgentState."""
    if isinstance(x, AgentState):
        return x
    if isinstance(x, dict):
        try:
            return AgentState(**x)
        except ValidationError as e:
            # If you ever see this, print e and inspect keys
            raise
    # Unexpected type
    raise TypeError(f"Graph returned unsupported state type: {type(x)}")

def get_last_output_md(state):
    """Safe accessor for the assistant markdown."""
    if isinstance(state, AgentState):
        return state.last_output_md
    if isinstance(state, dict):
        return state.get("last_output_md")
    return None

def main():
    # Build the full graph (used for the FIRST turn only)
    app = build_graph_full(
        chat_model_dir=CHAT_MODEL,
        parser_base_dir=PARSER_BASE,
        parser_lora_dir=PARSER_LORA,
        rag_mode="both",
        rag_jsonl_path=RAG_JSONL,
        rag_index_npz=RAG_NPZ,
        rag_index_meta=RAG_META,
        embedding_model="/mnt/TPC_LLMAgent/models/bge-small-en-v1.5",
        criteria_threshold=0.6,
    )

    # Load the chat model for follow-up nodes (interpret/apply)
    chat_tok, chat_mdl = load_chat_model(CHAT_MODEL, four_bit=True)

    print("\nInteractive agent ready. Type your request. Type 'exit' to quit.\n")

    state = None
    first_turn = True

    for line in sys.stdin:
        user = line.strip()
        if not user:
            continue
        if user.lower() in {"exit", "quit"}:
            break
        if user.lower() == "reset":
            state = None
            first_turn = True
            print("🔄 Session reset. Give me a fresh request.\n")
            continue

        if first_turn or state is None:
            # Run the full pipeline ONCE
            s0 = AgentState(user_message=user)
            out = app.invoke(s0)
            state = ensure_state_obj(out)
            print("\nAssistant >\n" + (get_last_output_md(state) or "(no output)"))
            first_turn = False
            continue

        # Follow-up: only interpret + apply (no re-parse/planning)
        # 1) Update message
        if isinstance(state, AgentState):
            state.user_message = user
        else:
            # If your graph ever gives back a dict later
            state = ensure_state_obj(state)
            state.user_message = user

        # 2) Interpret follow-up
        state = node_interpret(state, chat_tok, chat_mdl)
        state = ensure_state_obj(state)

        # (Optional) see what the interpreter decided
        # print("DEBUG action:", json.dumps(state.last_action, ensure_ascii=False))

        # 3) Apply action (may re-plan only if 'adjust_criteria' etc.)
        state = node_apply_action(state, chat_tok, chat_mdl)
        state = ensure_state_obj(state)

        print("\nAssistant >\n" + (get_last_output_md(state) or "(no output)"))

if __name__ == "__main__":
    main()
