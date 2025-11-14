# /mnt/TPC_LLMAgent/agent/run_one_shot_jsonl.py
import os, json, argparse, re
from pathlib import Path
import pandas as pd
from pydantic import ValidationError
import time

from agent.graph_full import build_graph_full, AgentState  # graph runs one turn then END 

# --- Defaults match test_interactive.py ---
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

RAG_JSONL = "/mnt/TPC_LLMAgent/data/london_transit_rag_set_cleaned.jsonl"
RAG_NPZ   = "/mnt/TPC_LLMAgent/data/rag_bge_small/rag_index.npz"
RAG_META  = "/mnt/TPC_LLMAgent/data/rag_bge_small/rag_meta.json"
EMB_MODEL = "/mnt/TPC_LLMAgent/models/bge-small-en-v1.5"

def _slug(text: str, maxlen: int = 60) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"[^a-zA-Z0-9 _-]", "", text)
    text = text.replace(" ", "_")
    return (text[:maxlen] or "case").strip("_")

def _ensure_state_obj(x):
    """Return an AgentState if possible; otherwise return dict unchanged."""
    if isinstance(x, AgentState):
        return x
    if isinstance(x, dict):
        try:
            return AgentState(**x)
        except ValidationError:
            return x
    return x

def _get_last_output_md(x):
    if isinstance(x, AgentState):
        return x.last_output_md
    if isinstance(x, dict):
        return x.get("last_output_md")
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_jsonl", required=True,
                    help="Path to JSONL with {'instruction': ..., 'output': ...}")
    ap.add_argument("--out_dir", default="/mnt/TPC_LLMAgent/outputs/simplified_test_cases",
                    help="Folder to write per-case CSVs and a combined CSV")
    ap.add_argument("--combined_name", default="combined_solutions.csv")
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    # Build single-turn app (same as first step of test_interactive) 
    app = build_graph_full(
        chat_model_dir=CHAT_MODEL,
        parser_base_dir=PARSER_BASE,
        parser_lora_dir=PARSER_LORA,
        rag_mode="both",
        rag_jsonl_path=RAG_JSONL,
        rag_index_npz=RAG_NPZ,
        rag_index_meta=RAG_META,
        embedding_model=EMB_MODEL,
        criteria_threshold=0.75,
    )

    combined_rows = []
    total, saved = 0, 0

    with open(args.in_jsonl, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            total += 1
            try:
                obj = json.loads(line)
            except Exception:
                print(f"[WARN] Line {idx+1}: not valid JSON; skipping.")
                continue

            instr = (obj.get("instruction") or "").strip()
            if not instr:
                print(f"[WARN] Line {idx+1}: missing 'instruction'; skipping.")
                continue

            # --- One-shot run ---
            state_in = AgentState(user_message=instr)
            t0 = time.time()
            state_out = app.invoke(state_in)  # runs parse→match→select→plan→present→END
            state_out = _ensure_state_obj(state_out)
            agent_total_seconds = time.time() - t0

            # sol = getattr(state_out, "solutions", None)
            # Get solutions regardless of return type (AgentState | dict)
            sol = (state_out.solutions if isinstance(state_out, AgentState)
                   else (state_out.get("solutions") if isinstance(state_out, dict) else None))
            if isinstance(sol, pd.DataFrame) and not sol.empty:
                # Decorate with case metadata for the combined file
                sol2 = sol.copy()
                sol2.insert(0, "case_idx", idx)
                sol2.insert(1, "instruction", instr)
                sol2.insert(2, "agent_total_seconds", agent_total_seconds)
                combined_rows.append(sol2)

                # Per-case CSV
                stem = f"{idx:04d}_{_slug(instr)}"
                sol2.to_csv(out_dir / f"{stem}_solutions.csv", index=False)
                # (Optional) also persist parsed JSON & presented md for debugging
                with open(out_dir / f"{stem}_parsed.json", "w", encoding="utf-8") as g:
                    json.dump(state_out.parsed or {}, g, ensure_ascii=False, indent=2)
                # with open(out_dir / f"{stem}_presented.md", "w", encoding="utf-8") as g:
                #     g.write(state_out.last_output_md or "")
                md = _get_last_output_md(state_out) or ""
                with open(out_dir / f"{stem}_presented.md", "w", encoding="utf-8") as g:
                    g.write(md)
                saved += 1
            else:
                # Still record a stub so you know which cases failed/returned empty
                stem = f"{idx:04d}_{_slug(instr)}"
                pd.DataFrame().to_csv(out_dir / f"{stem}_solutions.csv", index=False)
                # with open(out_dir / f"{stem}_error.txt", "w", encoding="utf-8") as g:
                #     g.write(state_out.last_output_md or "No solutions (empty).")
                md = _get_last_output_md(state_out) or "No solutions (empty)."
                with open(out_dir / f"{stem}_error.txt", "w", encoding="utf-8") as g:
                    g.write(md)

    # Write combined CSV
    if combined_rows:
        combined = pd.concat(combined_rows, ignore_index=True)
        combined.to_csv(out_dir / args.combined_name, index=False)

    print(f"[DONE] processed={total}, saved={saved}, out_dir={out_dir}")

if __name__ == "__main__":
    main()
