# /mnt/TPC_LLMAgent/agent/graph_full.py
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field, ConfigDict
import json, pandas as pd, torch

import pandas as pd
import numpy as np
import re

from langgraph.graph import StateGraph, END

from .models import load_chat_model, load_parser_model, apply_chat_template
from .rag_simple import SimpleTfidfRetriever, EmbeddingRetriever, CombinedRetriever
from .tools import match_stop, run_mcraptor, pareto_filter, clamp01, coerce_hhmm
from .prompts import (
    build_parser_messages,
    PRESENT_SYSTEM, PRESENT_USER_TMPL,
    INTERPRET_SYSTEM, INTERPRET_USER_TMPL
)

# ---------- State ----------
class AgentState(BaseModel):
    # 🔧 Allow pandas DataFrame and other non-pydantic types
    model_config = ConfigDict(arbitrary_types_allowed=True)
    
    # input
    user_message: str

    # parser outputs
    parsed: Optional[Dict[str, Any]] = None
    start_name: Optional[str] = None
    end_name: Optional[str] = None
    arrive_time: Optional[str] = None

    # canonical stops
    start_id: Optional[str] = None
    end_id: Optional[str] = None
    stop_matching_error: Optional[str] = None  # Track stop matching errors

    # selected criteria
    criteria: List[str] = Field(default_factory=list)

    # NEW: Enhanced state tracking for sophisticated workflow
    original_criteria: List[str] = Field(default_factory=list)  # Track original criteria from initial search
    pareto_shown_for: Dict[str, bool] = Field(default_factory=dict)  # Track which criteria have shown pareto results
    turn_count: int = 0  # Track conversation turns

    # solutions & UI
    solutions: Optional[pd.DataFrame] = None
    last_output_md: Optional[str] = None
    last_action: Optional[Dict[str, Any]] = None

    # internals
    retrieved_texts: List[str] = Field(default_factory=list)

# ---------- LLM call helpers ----------
def chat_generate(tok, mdl, messages, max_new_tokens=256, temperature=0.0):
    prompt = apply_chat_template(tok, messages, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt").to(mdl.device)
    with torch.no_grad():
        out = mdl.generate(
            **inputs, max_new_tokens=max_new_tokens,
            do_sample=temperature > 0.0,
            temperature=temperature if temperature > 0 else None,
            pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id
        )
    gen_ids = out[0, inputs["input_ids"].shape[1]:]
    return tok.decode(gen_ids, skip_special_tokens=True).strip()

# ---------- Helper for solution persistence ----------
def are_solutions_identical(row1: pd.Series, row2: pd.Series, columns: List[str], tolerance: float = 1e-6) -> bool:
    """Check if two solution rows are identical based on specified columns."""
    for col in columns:
        if col not in row1.index or col not in row2.index:
            continue
        
        val1, val2 = row1[col], row2[col]
        
        # Handle NaN/None
        if pd.isna(val1) and pd.isna(val2):
            continue
        if pd.isna(val1) or pd.isna(val2):
            return False
        
        # Handle numeric comparisons with tolerance
        if isinstance(val1, (int, float, np.number)) and isinstance(val2, (int, float, np.number)):
            if abs(float(val1) - float(val2)) > tolerance:
                return False
        else:
            # Handle strings/timestamps
            if str(val1) != str(val2):
                return False
    
    return True

def update_solutions_with_concat(state: AgentState, new_solutions: pd.DataFrame):
    """Concatenate old and new solutions, removing duplicates based on key columns"""
    
    # Columns to check for duplicates (these define a "unique" solution)
    dedup_columns = ["departure_time", "num_transfers", "accessibility", "crowdedness", "safety", "sightseeing"]
    # Normalize column names (handle both "transfers" and "num_transfers")
    if "transfers" in new_solutions.columns and "num_transfers" not in new_solutions.columns:
        new_solutions = new_solutions.copy()
        new_solutions["num_transfers"] = new_solutions["transfers"]
    
    if state.solutions is not None and not state.solutions.empty and not new_solutions.empty:
        old_solutions = state.solutions.copy()
        
        # Normalize column names in old solutions too
        if "transfers" in old_solutions.columns and "num_transfers" not in old_solutions.columns:
            old_solutions["num_transfers"] = old_solutions["transfers"]
        
        # Filter out duplicates from new_solutions
        unique_new = []
        duplicates_found = 0
        
        for new_idx, new_row in new_solutions.iterrows():
            is_duplicate = False
            for old_idx, old_row in old_solutions.iterrows():
                if are_solutions_identical(new_row, old_row, dedup_columns):
                    is_duplicate = True
                    duplicates_found += 1
                    break
            
            if not is_duplicate:
                unique_new.append(new_row)
        
        if unique_new:
            unique_new_df = pd.DataFrame(unique_new)
            combined = pd.concat([old_solutions, unique_new_df], ignore_index=True)
            combined["solution_id"] = range(1, len(combined) + 1)
            state.solutions = combined
            print(f"Concatenated {len(old_solutions)} old + {len(unique_new)} new (filtered {duplicates_found} duplicates) = {len(combined)} total solutions")
        else:
            # All new solutions were duplicates
            print(f"All {len(new_solutions)} new solutions were duplicates, keeping {len(old_solutions)} existing solutions")
            state.solutions = old_solutions
    else:
        state.solutions = new_solutions

# ---------- Helper for solution presentation ----------
def hhmm_to_minutes(x: Any) -> Optional[int]:
    """Convert 'HH:MM' string or Timestamp to minutes from midnight."""
    if isinstance(x, pd.Timestamp):
        return x.hour * 60 + x.minute
    if isinstance(x, str):
        try:
            t = pd.to_datetime(x, errors="raise")
            return int(t.hour) * 60 + int(t.minute)
        except Exception:
            # Try interpreting numeric-like string as minutes
            try:
                m = int(float(x))
                return m if 0 <= m < 24*60 else None
            except Exception:
                return None
    if isinstance(x, (int, float, np.integer, np.floating)):
        m = int(x)
        return m if 0 <= m < 24*60 else None
    return None

def format_hhmm(x: Any) -> str:
    """Return a stable 'HH:MM' for Timestamp / string / int-minutes, else str(x)."""
    if isinstance(x, pd.Timestamp):
        return x.strftime("%H:%M")
    if isinstance(x, (np.datetime64,)):
        return pd.to_datetime(x).strftime("%H:%M")
    if isinstance(x, str):
        # If it's parseable to datetime, format; otherwise return as-is
        try:
            t = pd.to_datetime(x, errors="raise")
            return t.strftime("%H:%M")
        except Exception:
            # Maybe it's already 'HH:MM'
            if ":" in x and len(x) <= 5:
                return x
            return x
    if isinstance(x, (int, float, np.integer, np.floating)):
        # Interpret as minutes from midnight if in range
        m = int(x)
        if 0 <= m < 24*60:
            return f"{m//60:02d}:{m%60:02d}"
        return str(x)
    return str(x)

def df_json_payload(df: pd.DataFrame, cols):
    """Return a JSON-serializable list[dict] from df[cols], coercing timestamps/numpy types."""
    safe = df.copy()
    if "departure_time" in safe.columns:
        safe["departure_time"] = safe["departure_time"].apply(format_hhmm)

    # Coerce numpy scalars to Python types
    for c in cols:
        if c in safe.columns:
            safe[c] = safe[c].apply(
                lambda v: v.item() if isinstance(v, (np.generic,)) else v
            )
    # Use pandas to_json (handles more edge cases), then turn back into Python
    return json.loads(safe[cols].to_json(orient="records"))

# ---------- Nodes (1) Parse + RAG ----------
def node_parse_with_rag(state: AgentState, parser_tok, parser_mdl, retriever, score_round=2):
    # retrieve
    hits = retriever.search(state.user_message, top_k=5) if retriever else []
    ctx = [h["text"] for h in hits]
    state.retrieved_texts = ctx

    # prompt
    messages = build_parser_messages(state.user_message, ctx)
    raw = chat_generate(parser_tok, parser_mdl, messages, max_new_tokens=256, temperature=0.0)

    # extract first JSON
    start = raw.find("{"); end = -1; depth = 0
    if start != -1:
        for i, ch in enumerate(raw[start:], start=start):
            if ch == "{": depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0: end = i+1; break
    obj = {}
    if start != -1 and end != -1:
        try:
            obj = json.loads(raw[start:end])
        except Exception:
            obj = {}

    # postprocess
    start_stop = (obj.get("start_stop") or "").strip()
    end_stop   = (obj.get("end_stop") or "").strip()
    rtime      = coerce_hhmm(obj.get("requested_arrival_time") or "")
    scores_in  = (obj.get("scores") or {}) if isinstance(obj.get("scores"), dict) else {}
    scores = {
        "accessibility": round(clamp01(scores_in.get("accessibility", 0.5)), score_round),
        "crowdedness":   round(clamp01(scores_in.get("crowdedness",   0.5)), score_round),
        "safety":        round(clamp01(scores_in.get("safety",        0.5)), score_round),
        "sightseeing":   round(clamp01(scores_in.get("sightseeing",   0.5)), score_round),
    }

    state.parsed = {"start_stop": start_stop, "end_stop": end_stop, "requested_arrival_time": rtime, "scores": scores}
    state.start_name, state.end_name, state.arrive_time = start_stop, end_stop, rtime
    return state

# ---------- Node (3) stop matching ----------
def node_match_stops(state: AgentState):
    try:
        s = match_stop(state.start_name or "")
        e = match_stop(state.end_name or "")

        # Validate match results
        if not s or "id" not in s or not s["id"].strip():
            state.stop_matching_error = f"Could not find start stop: '{state.start_name}'"
            return state
        if not e or "id" not in e or not e["id"].strip():
            state.stop_matching_error = f"Could not find end stop: '{state.end_name}'"
            return state

        state.start_id, state.end_id = s["id"], e["id"]
        state.stop_matching_error = None  # Clear any previous errors
    except Exception as ex:
        state.stop_matching_error = f"Error matching stops: {str(ex)}"
    return state

# ---------- Node (4) select criteria ----------
def node_select_criteria(state: AgentState, threshold=0.6):
    sc = (state.parsed or {}).get("scores", {})
    active = [k for k, v in sc.items() if v >= threshold]
    if not active and sc:
        # keep top-1 to ensure at least one criterion
        active = [sorted(sc.items(), key=lambda x: -x[1])[0][0]]
    if len(active) > 2:
        # Sort the active keys by their score (in descending order) and take the first two
        active = sorted(active, key=lambda k: sc.get(k, 0), reverse=True)[:2]
    state.criteria = active

    # Store original criteria for workflow tracking
    if not state.original_criteria:
        state.original_criteria = active.copy()

    return state

# ---------- Node (5) plan routes ----------
def node_plan_routes(state: AgentState):
    # Check for stop matching errors first
    if state.stop_matching_error:
        state.last_output_md = state.stop_matching_error
        return state  # Skip MC-RAPTOR and go to present

    # Use the original parsed data with actual user scores, not reconstructed ones
    # Update stop names to use matched names
    original_data = state.parsed.copy() if state.parsed else {}
    original_data["start_stop"] = state.start_id or state.start_name
    original_data["end_stop"] = state.end_id or state.end_name

    new_solutions = run_mcraptor(original_data)
    update_solutions_with_concat(state, new_solutions)
    return state

# ---------- Node (6) present ----------
def format_solutions_table(sol: pd.DataFrame) -> str:
    """Generate a deterministic markdown table from solutions DataFrame."""
    # Ensure we have the columns we need
    required = ["solution_id", "departure_time", "accessibility", "crowdedness", "safety", "sightseeing"]
    
    # Get transfers column (handle both names)
    transfers_col = "transfers" if "transfers" in sol.columns else "num_transfers"
    if transfers_col in sol.columns:
        required.insert(2, transfers_col)
    
    # Filter to only rows and columns that exist
    available_cols = [c for c in required if c in sol.columns]
    table_data = sol[available_cols].copy()
    
    # Format the table header
    headers = {
        "solution_id": "ID",
        "departure_time": "Departure",
        "transfers": "Transfers",
        "num_transfers": "Transfers",
        "accessibility": "Accessibility",
        "crowdedness": "Crowdedness",
        "safety": "Safety",
        "sightseeing": "Sightseeing"
    }
    
    header_row = "| " + " | ".join(headers.get(col, col) for col in available_cols) + " |"
    separator = "|-" + "-|-".join("-" * len(headers.get(col, col)) for col in available_cols) + "-|"
    
    # Format data rows
    data_rows = []
    for _, row in table_data.iterrows():
        formatted_values = []
        for col in available_cols:
            val = row[col]
            
            # Format based on column type
            if col == "solution_id":
                formatted_values.append(str(int(val)))
            elif col == "departure_time":
                formatted_values.append(format_hhmm(val))
            elif col in ["transfers", "num_transfers"]:
                formatted_values.append(str(int(val)) if not pd.isna(val) else "0")
            elif col in ["accessibility", "crowdedness", "safety", "sightseeing"]:
                if pd.isna(val):
                    formatted_values.append("N/A")
                else:
                    formatted_values.append(f"{float(val):.4f}" if float(val) < 1.5 else f"{float(val):.4f}")
            else:
                formatted_values.append(str(val) if not pd.isna(val) else "N/A")
        
        data_rows.append("| " + " | ".join(formatted_values) + " |")
    
    return "\n".join([header_row, separator] + data_rows)

def node_present(state: AgentState, llm_tok, llm_mdl) -> AgentState:
    assert state.solutions is not None and not state.solutions.empty, "No solutions to present."
    sol = state.solutions.copy()
    
    # Ensure expected columns & naming
    if "transfers" not in sol.columns and "num_transfers" in sol.columns:
        sol["transfers"] = sol["num_transfers"]
    
    # DETERMINISTIC: Generate the table using Python (guaranteed accurate)
    table_md = format_solutions_table(sol)
    
    # Verify all solutions are present in the table
    expected_ids = set(sol["solution_id"].astype(str))
    table_ids = set(re.findall(r'\| (\d+) \|', table_md))
    
    if expected_ids != table_ids:
        missing = expected_ids - table_ids
        print(f"WARNING: Table generation missed solution IDs: {missing}")
        # Fallback: just show the table without LLM commentary
        state.last_output_md = f"**Available Solutions:**\n\n{table_md}"
        state.last_action = {"action": "present"}
        return state
    
    # LLM: Generate helpful commentary (not the table itself)
    must = ["solution_id", "departure_time", "transfers", "accessibility", "crowdedness", "safety", "sightseeing"]
    for c in must:
        if c not in sol.columns:
            sol[c] = None
    
    payload = df_json_payload(sol, must)
    
    # Updated prompt that asks LLM to provide commentary, not recreate the table
    commentary_prompt = f"""You are presenting journey options to a user.

User's request: {state.user_message}
Route: {state.start_name} → {state.end_name}
Optimized for: {", ".join(state.criteria) if state.criteria else "general preferences"}

Solutions data (for your reference):
{json.dumps(payload, ensure_ascii=False)}

Provide ONLY a brief commentary (2-3 sentences) about the tradeoffs between these solutions. 
Focus on notable patterns like:
- Which solution balances the user's criteria best
- Key tradeoffs (e.g., "Solution 1 has better safety but more transfers")
- Any standout options

Do NOT recreate the table - just provide helpful context."""

    messages = [
        {"role": "system", "content": "You provide concise, helpful analysis of journey options. Be brief and focus on actionable insights."},
        {"role": "user", "content": commentary_prompt}
    ]
    
    commentary = chat_generate(llm_tok, llm_mdl, messages, max_new_tokens=200, temperature=0.2).strip()
    
    # Combine deterministic table with LLM commentary
    state.last_output_md = f"{table_md}\n\n{commentary}"
    state.last_action = {"action": "present"}
    return state

# ---------- Node (7) interpret ----------
def node_interpret(state: AgentState, chat_tok, chat_mdl):
    ids = [] if state.solutions is None else list(map(int, state.solutions.get("solution_id", [])))

    # Format pareto_shown_for for display
    pareto_shown_list = [k for k, v in state.pareto_shown_for.items() if v]

    user = INTERPRET_USER_TMPL.format(
        user_message=state.user_message,
        criteria=", ".join(state.criteria) or "(none)",
        original_criteria=", ".join(state.original_criteria) or "(none)",
        pareto_shown=", ".join(pareto_shown_list) or "(none)",
        ids=ids
    )
    messages = [
        {"role":"system", "content": INTERPRET_SYSTEM},
        {"role":"user", "content": user}
    ]
    raw = chat_generate(chat_tok, chat_mdl, messages, max_new_tokens=200, temperature=0.0)
    try:
        action = json.loads(raw)
    except Exception:
        action = {"action":"ask_clarify","params":{"question":"Which solution ID would you like, or should I adjust criteria or show a Pareto trade-off (e.g., time vs sightseeing)?"}}
    state.last_action = action
    return state

# ---------- Node (8/9) apply action ----------
def node_apply_action(state: AgentState, chat_tok, chat_mdl):
    """Enhanced action handler with sophisticated criteria workflow logic."""
    # Increment turn counter
    state.turn_count += 1

    a = state.last_action or {}
    act = a.get("action"); p = a.get("params", {})

    if act == "select_solution":
        try:
            sid = int(p.get("solution_id", -1))
        except (ValueError, TypeError):
            state.last_output_md = f"Invalid solution ID: {p.get('solution_id')}. Please provide a valid number."
            return state

        # df = state.solutions or pd.DataFrame()
        df = state.solutions.copy() if state.solutions is not None else pd.DataFrame()
        row = df[df["solution_id"] == sid]
        if row.empty:
            state.last_output_md = f"Sorry, I couldn't find solution {sid}. Available IDs: {list(df.get('solution_id', []))}"
        else:
            r = row.iloc[0].to_dict()
            transfers = r.get("num_transfers", r.get("transfers"))
            summary   = r.get("summary", r.get("full_journey", ""))
            state.last_output_md = (
                f"**Solution {sid}**\n\n"
                f"- Departure: {r.get('departure_time')}\n"
                f"- Transfers: {transfers}\n"
                f"- Accessibility: {r.get('accessibility')}\n"
                f"- Crowdedness: {r.get('crowdedness')}\n"
                f"- Safety: {r.get('safety')}\n"
                f"- Sightseeing: {r.get('sightseeing')}\n"
                f"- Summary: {summary}"
            )
        return state

    if act == "adjust_criteria":
        add = [c for c in p.get("add",[]) if c]; remove = set(p.get("remove",[]))

        # CRITICAL FIX: Update actual scores in state.parsed["scores"] instead of just criteria list
        if state.parsed and "scores" in state.parsed:
            current_scores = state.parsed["scores"].copy()

            # Add criteria: set high score (1.0) to indicate high priority
            for criterion in add:
                if criterion in ["accessibility", "crowdedness", "safety", "sightseeing"]:
                    current_scores[criterion] = 1.0
                    print(f"Added criterion '{criterion}' - set score to 1.0")

            # Remove criteria: set low score (0.0) to indicate low priority
            for criterion in remove:
                if criterion in ["accessibility", "crowdedness", "safety", "sightseeing"]:
                    current_scores[criterion] = 0.0
                    print(f"Removed criterion '{criterion}' - set score to 0.0")

            # Update the parsed data with new scores
            state.parsed["scores"] = current_scores
            print(f"Updated scores: {current_scores}")

        # SOPHISTICATED WORKFLOW LOGIC:
        # Check if this is a NEW criteria (not in original_criteria)
        new_criteria = [c for c in add if c not in state.original_criteria]

        if new_criteria:
            print(f"Detected new criteria: {new_criteria}")
            # Check if user has seen pareto results for these new criteria
            for new_crit in new_criteria:
                if not state.pareto_shown_for.get(new_crit, False):
                    # FIRST TIME asking for new criteria -> Show Pareto filter
                    print(f"First time request for '{new_crit}' - showing Pareto results")

                    # Determine objectives for Pareto filtering
                    mins = [] 
                    maxs = ["departure_time"] # always maximize departure time

                    if new_crit == "crowdedness":
                        mins.append("crowdedness")  # crowdedness is minimize
                    elif new_crit in ["safety", "sightseeing", "accessibility"]:
                        maxs.append(new_crit)  # these are maximize

                    # Apply Pareto filtering to current solutions
                    # df = state.solutions or pd.DataFrame()
                    df = state.solutions.copy() if state.solutions is not None else pd.DataFrame()
                    if not df.empty:
                        pf = pareto_filter(df, minimize=mins, maximize=maxs)
                        state.solutions = pf
                        state.pareto_shown_for[new_crit] = True
                        return node_present(state, chat_tok, chat_mdl)

                else:
                    # SUBSEQUENT REQUEST for same criteria -> Re-run MC-RAPTOR with updated scores
                    print(f"Subsequent request for '{new_crit}' - re-running MC-RAPTOR with updated scores")

                    # Update criteria list for display purposes
                    updated_criteria = list(set(state.criteria + [new_crit]))
                    state.criteria = updated_criteria

                    # Use updated parsed data (with new scores) for MC-RAPTOR re-run
                    original_data = state.parsed.copy() if state.parsed else {}
                    original_data["start_stop"] = state.start_id or state.start_name
                    original_data["end_stop"] = state.end_id or state.end_name

                    new_solutions = run_mcraptor(original_data)
                    update_solutions_with_concat(state, new_solutions)
                    return node_present(state, chat_tok, chat_mdl)

        # NORMAL criteria adjustment (existing criteria or no new criteria detected)
        # Update criteria list for display purposes
        new_crit = [c for c in state.criteria if c not in remove]
        for c in add:
            if c not in new_crit: new_crit.append(c)
        state.criteria = new_crit or state.criteria

        # Re-run routing with updated scores using updated parsed data
        original_data = state.parsed.copy() if state.parsed else {}
        original_data["start_stop"] = state.start_id or state.start_name
        original_data["end_stop"] = state.end_id or state.end_name

        new_solutions = run_mcraptor(original_data)
        update_solutions_with_concat(state, new_solutions)
        return node_present(state, chat_tok, chat_mdl)

    if act == "pareto_filter":
        # Defaults if user didn’t provide
        mins = p.get("minimize", []) or []
        maxs = p.get("maximize", []) or ["departure_time"]
    
        # Work on a copy so we can add numeric columns safely
        df = state.solutions.copy() if state.solutions is not None else pd.DataFrame()
        if df.empty:
            state.last_output_md = "No solutions available to filter."
            return state
    
        # --- Time normalization: map time-like columns to minutes ---
        # If user wants to minimize departure_time, create a numeric 'dep_minutes'
        if "departure_time" in maxs:
            if "dep_minutes" not in df.columns:
                df["dep_minutes"] = df["departure_time"].apply(hhmm_to_minutes)
            # Replace the dimension name in mins to use numeric column
            maxs = ["dep_minutes" if c == "departure_time" else c for c in maxs]
    
        # (Optional) If you ever support arrival time in Pareto:
        if "arrival_time" in mins:
            if "arr_minutes" not in df.columns:
                df["arr_minutes"] = df["arrival_time"].apply(hhmm_to_minutes)
            mins = ["arr_minutes" if c == "arrival_time" else c for c in mins]
    
        # Validate after mapping
        missing_cols = [col for col in (mins + maxs) if col not in df.columns]
        if missing_cols:
            state.last_output_md = (
                f"Cannot filter by {missing_cols} - these columns are not available in the current solutions."
            )
            return state
    
        # Drop rows with NaN in Pareto dimensions (undefined comparisons)
        need = list(dict.fromkeys(mins + maxs))  # unique preserve order
        df = df.dropna(subset=need)
        if df.empty:
            state.last_output_md = "No solutions left after filtering invalid values in requested dimensions."
            return state
    
        # UX: transfers already minimized
        if "num_transfers" in mins and state.pareto_shown_for.get("num_transfers", False):
            state.last_output_md = (
                "Transfers are already minimized by the routing algorithm. "
                "The current solutions show the routes with the fewest possible transfers."
            )
            return state
    
        # Run the Pareto filter on numeric/valid columns
        pf = pareto_filter(df, minimize=mins, maximize=maxs)
        state.solutions = pf
    
        # Mark criteria as shown
        for crit in maxs + mins:
            state.pareto_shown_for[crit] = True
    
        return node_present(state, chat_tok, chat_mdl)

    if act == "present":
        return node_present(state, chat_tok, chat_mdl)

    # ask_clarify or unknown
    q = p.get("question","Could you specify a solution ID, new criterion, or the two dimensions for the Pareto set?")
    state.last_output_md = q
    return state


# ---------- Conditional routing ----------
def route_after_present(state: AgentState) -> str:
    """
    Route after presenting solutions.
    On first turn: end immediately (no follow-up to interpret yet).
    On subsequent turns: interpret the follow-up message.
    """
    if state.turn_count == 0:
        # First presentation, no follow-up yet - end here
        return "__end__"
    else:
        # Subsequent turn with actual follow-up - interpret it
        return "interpret_followup"

# ---------- Graph builder ----------
def build_graph_full(
    chat_model_dir: str,
    parser_base_dir: str,
    parser_lora_dir: str,
    # --- RAG options ---
    rag_mode: str = "both",  # "embed" | "tfidf" | "both"
    rag_jsonl_path: Optional[str] = None,      # needed for tfidf or on-the-fly embed build
    rag_index_npz: Optional[str] = None,       # path to .npz (embeddings)
    rag_index_meta: Optional[str] = None,      # path to meta JSON
    embedding_model: str = "/mnt/TPC_LLMAgent/models/bge-small-en-v1.5", #"BAAI/bge-small-en-v1.5",
    query_prefix: str = "",    # e.g. "query: " for E5/BGE styles
    # --- behavior ---
    criteria_threshold: float = 0.6,
):
    chat_tok, chat_mdl = load_chat_model(chat_model_dir, four_bit=True)
    parser_tok, parser_mdl = load_parser_model(parser_base_dir, parser_lora_dir, four_bit=True)

    # Build/select retriever
    retriever = None
    if rag_mode == "embed":
        if not (rag_index_npz and rag_index_meta) and rag_jsonl_path:
            # Build an index on the fly to /tmp if paths not provided
            from .rag_simple import HFTextEncoder, build_index_from_jsonl
            enc = HFTextEncoder(embedding_model)
            tmp_dir = "/mnt/TPC_LLMAgent/data/rag_tmp"
            rag_index_npz, rag_index_meta = build_index_from_jsonl(rag_jsonl_path, tmp_dir, enc)
        if rag_index_npz and rag_index_meta:
            retriever = EmbeddingRetriever(rag_index_npz, rag_index_meta, embedding_model, query_prefix=query_prefix)
    elif rag_mode == "tfidf":
        if rag_jsonl_path:
            retriever = SimpleTfidfRetriever(rag_jsonl_path)
    elif rag_mode == "both":
        # hybrid (embedding primary)
        emb = None
        if not (rag_index_npz and rag_index_meta) and rag_jsonl_path:
            from .rag_simple import HFTextEncoder, build_index_from_jsonl
            enc = HFTextEncoder(embedding_model)
            tmp_dir = "/mnt/TPC_LLMAgent/data/rag_tmp"
            rag_index_npz, rag_index_meta = build_index_from_jsonl(rag_jsonl_path, tmp_dir, enc)
        if rag_index_npz and rag_index_meta:
            emb = EmbeddingRetriever(rag_index_npz, rag_index_meta, embedding_model, query_prefix=query_prefix)
        tfidf = SimpleTfidfRetriever(rag_jsonl_path) if rag_jsonl_path else None
        if emb and tfidf:
            retriever = CombinedRetriever(emb, tfidf, alpha=0.75)
        else:
            retriever = emb or tfidf  # fallback
    # else: retriever stays None (no RAG)

    # Node wrappers capture models & params
    def _parse(state: AgentState):
        return node_parse_with_rag(state, parser_tok, parser_mdl, retriever)

    def _match(state: AgentState):
        return node_match_stops(state)

    def _select(state: AgentState):
        return node_select_criteria(state, threshold=criteria_threshold)

    def _plan(state: AgentState):
        return node_plan_routes(state)

    def _present(state: AgentState):
        return node_present(state, chat_tok, chat_mdl)

    def _interpret(state: AgentState):
        return node_interpret(state, chat_tok, chat_mdl)

    def _apply(state: AgentState):
        return node_apply_action(state, chat_tok, chat_mdl)

    from langgraph.graph import StateGraph, END
    g = StateGraph(AgentState)
    g.add_node("parse_with_rag", _parse)
    g.add_node("match_stops", _match)
    g.add_node("select_criteria", _select)
    g.add_node("plan_routes", _plan)
    g.add_node("present_solutions", _present)
    g.add_node("interpret_followup", _interpret)
    g.add_node("apply_action", _apply)

    # Steps 1->5 then 6->9 loop once (you can re-invoke for more turns)
    g.set_entry_point("parse_with_rag")
    g.add_edge("parse_with_rag", "match_stops")
    g.add_edge("match_stops", "select_criteria")
    g.add_edge("select_criteria", "plan_routes")
    g.add_edge("plan_routes", "present_solutions")
    # g.add_edge("present_solutions", "interpret_followup")
    # CHANGE: Conditional edge instead of direct edge
    g.add_conditional_edges(
        "present_solutions",
        route_after_present,
        {
            "__end__": END,
            "interpret_followup": "interpret_followup"
        }
    )
    g.add_edge("interpret_followup", "apply_action")
    g.add_edge("apply_action", END)
    return g.compile()
