# /mnt/TPC_LLMAgent/agent/graph_full.py
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field, ConfigDict
import json, pandas as pd, torch

import pandas as pd
import numpy as np

import re
from difflib import SequenceMatcher, get_close_matches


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
    used_criteria: List[str] = Field(default_factory=list)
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
def update_solutions_with_concat(state: AgentState, new_solutions: pd.DataFrame):
    """Concatenate old and new solutions, then drop duplicates on key columns."""
    if new_solutions is None or new_solutions.empty:
        return

    def _prep(df):
        df = df.copy()
        # unify transfers column
        if "transfers" not in df.columns and "num_transfers" in df.columns:
            df["transfers"] = df["num_transfers"]
        # normalize time to HH:MM for duplicate comparison
        if "departure_time" in df.columns:
            df["departure_time"] = df["departure_time"].apply(format_hhmm)
        # round floats for stable duplicate detection
        for c in ["accessibility", "crowdedness", "safety", "sightseeing"]:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce").round(6)
        return df

    key_cols = ["departure_time", "transfers", "accessibility", "crowdedness", "safety", "sightseeing"]

    if state.solutions is not None and not state.solutions.empty:
        old = _prep(state.solutions)
        new = _prep(new_solutions)
        combined = pd.concat([old, new], ignore_index=True)
        # drop exact duplicates on the key columns (keep first)
        keep_cols = [c for c in key_cols if c in combined.columns]
        if keep_cols:
            combined = combined.drop_duplicates(subset=keep_cols, keep="first", ignore_index=True)
        # re-assign ids
        combined["solution_id"] = range(1, len(combined) + 1)
        state.solutions = combined
        print(f"Concatenated (old+new) => {len(combined)} unique solutions")
    else:
        df = _prep(new_solutions)
        df["solution_id"] = range(1, len(df) + 1)
        state.solutions = df
# def update_solutions_with_concat(state: AgentState, new_solutions: pd.DataFrame):
#     """Concatenate old and new solutions, maintaining history"""
#     if state.solutions is not None and not state.solutions.empty and not new_solutions.empty:
#         # Preserve old solutions and add new ones
#         old_solutions = state.solutions.copy()
#         combined = pd.concat([old_solutions, new_solutions], ignore_index=True)
#         # Re-assign solution_id to avoid conflicts
#         combined["solution_id"] = range(1, len(combined) + 1)
#         state.solutions = combined
#         print(f"Concatenated {len(old_solutions)} old + {len(new_solutions)} new = {len(combined)} total solutions")
#     else:
#         state.solutions = new_solutions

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

# ---------- Helper for fuzzy parsing followup ----------
RE_SHOW    = re.compile(r"show\s+(solution|option)\s+(\d+)", re.I)
RE_PARETO  = re.compile(r"\bpareto\b|trade[- ]?off", re.I)
RE_MORE    = re.compile(r"(more|increase|prioritize|boost)\s+([a-zA-Z\- ]+)", re.I)
RE_LESS    = re.compile(r"(less|decrease|reduce|minimi[sz]e)\s+([a-zA-Z\- ]+)", re.I)

CRITERIA_SYNONYMS = {
    "safety": ["safety","safe","safer","security"],
    "accessibility": ["accessibility","wheelchair","stroller","buggy","pram","step-free","lift","elevator"],
    "crowdedness": ["crowdedness","crowd","crowds","busy","packed","spacious","quiet","less crowded","not crowded"],
    "sightseeing": ["sightseeing","scenic","views","view","landmark","tourist","signseeing","sight seeing"],
}

def resolve_criteria_terms(words, threshold=0.72):
    out = []
    for w in words:
        w = (w or "").lower().strip()
        # first pass: synonyms containment
        hit = None
        for canon, syns in CRITERIA_SYNONYMS.items():
            if any(s in w for s in syns):
                hit = canon; break
        if hit:
            out.append(hit); continue
        # second pass: fuzzy on canon
        best, best_score = None, 0.0
        for c in CRITERIA:
            sc = SequenceMatcher(None, w, c).ratio()
            if sc > best_score:
                best_score, best = sc, c
        if best and best_score >= threshold:
            out.append(best)
    # dedupe keep order
    seen=set(); res=[]
    for c in out:
        if c not in seen: seen.add(c); res.append(c)
    return res

def preroute_followup(state):
    text = (state.user_message or "").lower()

    m = RE_SHOW.search(text)
    if m:
        return {"action":"select_solution","params":{"solution_id": int(m.group(2))}}

    if RE_PARETO.search(text):
        keys = resolve_criteria_terms([text])
        mins, maxs = [], []
        for k in keys:
            (mins if CRITERIA_SEMANTICS[k]=="min" else maxs).append(k)
        if not mins and not maxs:
            maxs = ["sightseeing"]
        return {"action":"pareto_filter","params":{
            "minimize": mins or ["departure_time"],
            "maximize": maxs
        }}

    m = RE_MORE.search(text) or RE_LESS.search(text)
    if m:
        crits = resolve_criteria_terms([m.group(2)])
        if crits:
            # If criterion wasn't used in last run, show Pareto FIRST
            for c in crits:
                if c not in (state.criteria or []):
                    return {"action":"pareto_filter","params":{
                        "minimize": (["departure_time"] + ([c] if CRITERIA_SEMANTICS[c]=="min" else [])),
                        "maximize": ([c] if CRITERIA_SEMANTICS[c]=="max" else [])
                    }}
            # otherwise it's already selected => adjust
            return {"action":"adjust_criteria","params":{"add": crits, "remove": []}}

    return None

CRITERIA = ["accessibility", "crowdedness", "safety", "sightseeing"]
# Lower number = higher priority when scores tie (safety > crowdedness > accessibility > sightseeing)
_CRIT_PRIORITY = {"safety": 0, "crowdedness": 1, "accessibility": 2, "sightseeing": 3}

def choose_used_criteria(scores: dict, threshold: float, k: int = 2):
    """Pick up to k criteria above threshold, breaking ties by our priority."""
    pairs = [(c, scores.get(c, 0.0)) for c in CRITERIA]
    # Only those above threshold
    active = [(c, v) for c, v in pairs if v >= threshold]
    if not active:
        # If none above threshold, take the single best
        c, _ = max(pairs, key=lambda x: x[1])
        return [c]
    # Sort by score desc, then by our priority
    active.sort(key=lambda x: (-x[1], _CRIT_PRIORITY.get(x[0], 99)))
    return [c for c, _ in active[:k]]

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
def node_select_criteria(state: AgentState, threshold=0.5):
    sc = (state.parsed or {}).get("scores", {}) or {}
    # what we'll actually use for routing (e.g. top-2 with tie-breaks)
    used = choose_used_criteria(sc, threshold, k=2)
    # keep these for presentation & workflow
    state.used_criteria = used
    state.criteria = used

    # Store original used criteria only once for workflow tracking
    if not state.original_criteria:
        state.original_criteria = used.copy()
    return state

# def node_select_criteria(state: AgentState, threshold=0.6):
#     sc = (state.parsed or {}).get("scores", {})
#     active = [k for k, v in sc.items() if v >= threshold]
#     if not active and sc:
#         # keep top-1 to ensure at least one criterion
#         active = [sorted(sc.items(), key=lambda x: -x[1])[0][0]]
#     state.criteria = active

#     # Store original criteria for workflow tracking
#     if not state.original_criteria:
#         state.original_criteria = active.copy()

#     return state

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
def node_present(state: AgentState, llm_tok, llm_mdl) -> AgentState:
    assert state.solutions is not None and not state.solutions.empty, "No solutions to present."
    sol = state.solutions.copy()

    # Ensure expected columns & naming
    if "transfers" not in sol.columns and "num_transfers" in sol.columns:
        sol["transfers"] = sol["num_transfers"]

    must = ["solution_id","departure_time","transfers",
            "accessibility","crowdedness","safety","sightseeing"]
    for c in must:
        if c not in sol.columns:
            sol[c] = None

    # Build markdown table ourselves (stable)
    def _fmt(v):
        if isinstance(v, (float, np.floating)):
            return f"{v:.4f}".rstrip("0").rstrip(".")
        if isinstance(v, pd.Timestamp):
            return v.strftime("%H:%M")
        return str(v)

    # header
    lines = []
    lines.append("| ID | Departure | Transfers | Accessibility | Crowdedness | Safety | Sightseeing |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for _, r in sol.iterrows():
        lines.append("| " + " | ".join([
            _fmt(r["solution_id"]),
            format_hhmm(r["departure_time"]),
            _fmt(r["transfers"]),
            _fmt(r["accessibility"]),
            _fmt(r["crowdedness"]),
            _fmt(r["safety"]),
            _fmt(r["sightseeing"]),
        ]) + " |")

    # very light “tradeoffs” heuristics
    try:
        # choose the two used_criteria if available
        used = getattr(state, "used_criteria", []) or [] # used = state.used_criteria or []
        notes = []
        if "safety" in used and sol["safety"].notna().any():
            best = sol.loc[sol["safety"].idxmax()]
            notes.append(f"- Highest safety currently departs at **{format_hhmm(best['departure_time'])}** with **{_fmt(best['safety'])}** safety.")
        if "crowdedness" in used and sol["crowdedness"].notna().any():
            bestc = sol.loc[sol["crowdedness"].idxmin()]
            notes.append(f"- Least crowded option departs at **{format_hhmm(bestc['departure_time'])}** with crowd **{_fmt(bestc['crowdedness'])}**.")
        if not notes:
            notes.append("- Multiple options show small trade-offs across safety/crowdedness and departure time.")
        tradeoffs = "\n".join(notes)
    except Exception:
        tradeoffs = "- Notable tradeoffs computed."

    md = "\n".join(lines) + "\n\n**Notable Tradeoffs:**\n" + tradeoffs
    state.last_output_md = md
    state.last_action = {"action":"present"}
    return state
# def node_present(state: AgentState, llm_tok, llm_mdl) -> AgentState:
#     assert state.solutions is not None and not state.solutions.empty, "No solutions to present."
#     sol = state.solutions.copy()

#     # Ensure expected columns & naming
#     if "transfers" not in sol.columns and "num_transfers" in sol.columns:
#         sol["transfers"] = sol["num_transfers"]

#     must = ["solution_id","departure_time","transfers",
#             "accessibility","crowdedness","safety","sightseeing"]
#     for c in must:
#         if c not in sol.columns:
#             sol[c] = None

#     # Build safe payload for the presenter LLM
#     payload = df_json_payload(sol, must)

#     user = PRESENT_USER_TMPL.format(
#         user_message=state.user_message,
#         start_name=state.start_name, start_id=state.start_id,
#         end_name=state.end_name, end_id=state.end_id,
#         criteria=", ".join(state.criteria),
#         solutions_json=json.dumps(payload, ensure_ascii=False)
#     )
#     messages = [
#         {"role":"system", "content": PRESENT_SYSTEM},
#         {"role":"user", "content": user}
#     ]
#     md = chat_generate(llm_tok, llm_mdl, messages, max_new_tokens=600, temperature=0.2)
#     state.last_output_md = md
#     state.last_action = {"action":"present"}
#     return state

# ---------- Node (7) interpret ----------
def node_interpret(state: AgentState, chat_tok, chat_mdl):
    ids = [] if state.solutions is None else list(map(int, state.solutions.get("solution_id", [])))

    # Format pareto_shown_for for display
    pareto_shown_list = [k for k, v in state.pareto_shown_for.items() if v]

    rule = preroute_followup(state)
    if rule:
        state.last_action = rule
        return state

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
        add_raw = p.get("add", [])
        remove_raw = p.get("remove", [])
    
        # normalize into lists
        if not isinstance(add_raw, list): add_raw = [add_raw]
        if not isinstance(remove_raw, list): remove_raw = [remove_raw]
    
        # canonicalize (also where you can do fuzzy matching)
        add = resolve_criteria_terms(add_raw)
        remove = set(resolve_criteria_terms(remove_raw))  # <-- fixed missing parenthesis
    
        # Update scores in parsed
        if state.parsed and "scores" in state.parsed:
            current_scores = state.parsed["scores"].copy()
            for criterion in add:
                if criterion in ["accessibility", "crowdedness", "safety", "sightseeing"]:
                    current_scores[criterion] = 1.0
                    print(f"Added criterion '{criterion}' - set score to 1.0")
            for criterion in remove:
                if criterion in ["accessibility", "crowdedness", "safety", "sightseeing"]:
                    current_scores[criterion] = 0.0
                    print(f"Removed criterion '{criterion}' - set score to 0.0")
            state.parsed["scores"] = current_scores
            print(f"Updated scores: {current_scores}")
    
        # NEW criteria compared to what the router actually used
        new_criteria = [c for c in add if c not in state.used_criteria]
    
        if new_criteria:
            print(f"Detected new criteria: {new_criteria}")
            for new_crit in new_criteria:
                if not state.pareto_shown_for.get(new_crit, False):
                    # FIRST TIME → PARETO on time + this crit (min/max depends on crit)
                    print(f"First time request for '{new_crit}' - showing Pareto results")
                    df = state.solutions.copy() if state.solutions is not None else pd.DataFrame()
                    if df.empty:
                        state.last_output_md = "No solutions available to filter."
                        return state
    
                    # ORIGINAL names for marking
                    orig_mins = ["departure_time"]
                    orig_maxs = []
                    if new_crit == "crowdedness":
                        orig_mins.append("crowdedness")
                    elif new_crit in ["safety", "sightseeing", "accessibility"]:
                        orig_maxs.append(new_crit)
    
                    # Map for DF columns
                    mins = ["dep_minutes" if c == "departure_time" else c for c in orig_mins]
                    maxs = ["dep_minutes" if c == "departure_time" else c for c in orig_maxs]
    
                    # Ensure dep_minutes exists if needed
                    if "departure_time" in orig_mins + orig_maxs and "dep_minutes" not in df.columns:
                        df["dep_minutes"] = df["departure_time"].apply(hhmm_to_minutes)
    
                    # Validate
                    missing_cols = [col for col in (mins + maxs) if col not in df.columns]
                    if missing_cols:
                        state.last_output_md = "Cannot filter by requested dimensions."
                        return state
    
                    pf = pareto_filter(df, minimize=mins, maximize=maxs)
                    state.solutions = pf
    
                    # Mark using ORIGINAL names (time + the new crit if used)
                    for crit in (orig_mins + orig_maxs):
                        state.pareto_shown_for[crit] = True
    
                    return node_present(state, chat_tok, chat_mdl)
    
                else:
                    # SUBSEQUENT request → re-run MC-RAPTOR with updated scores
                    print(f"Subsequent request for '{new_crit}' - re-running MC-RAPTOR with updated scores")
                    updated_criteria = list(set(state.criteria + [new_crit]))
                    state.criteria = updated_criteria
    
                    original_data = state.parsed.copy() if state.parsed else {}
                    original_data["start_stop"] = state.start_id or state.start_name
                    original_data["end_stop"] = state.end_id or state.end_name
    
                    new_solutions = run_mcraptor(original_data)
                    update_solutions_with_concat(state, new_solutions)
    
                    sc = (state.parsed or {}).get("scores", {}) or {}
                    state.used_criteria = choose_used_criteria(sc, threshold=0.5, k=2)
                    return node_present(state, chat_tok, chat_mdl)
    
        # NORMAL criteria adjustment (no new criteria)
        new_crit = [c for c in state.criteria if c not in remove]
        for c in add:
            if c not in new_crit:
                new_crit.append(c)
        state.criteria = new_crit or state.criteria
    
        original_data = state.parsed.copy() if state.parsed else {}
        original_data["start_stop"] = state.start_id or state.start_name
        original_data["end_stop"] = state.end_id or state.end_name
    
        new_solutions = run_mcraptor(original_data)
        update_solutions_with_concat(state, new_solutions)
    
        sc = (state.parsed or {}).get("scores", {}) or {}
        state.used_criteria = choose_used_criteria(sc, threshold=0.5, k=2)
        return node_present(state, chat_tok, chat_mdl)
    # if act == "adjust_criteria":
    #     add_raw = p.get("add", [])
    #     remove_raw = p.get("remove", [])
        
    #     # normalize into lists of lowercased words, then map to canon criteria
    #     if not isinstance(add_raw, list): add_raw = [add_raw]
    #     if not isinstance(remove_raw, list): remove_raw = [remove_raw]
        
    #     add = resolve_criteria_terms(add_raw)
    #     remove = set(resolve_criteria_terms(remove_raw)
    #     # add = [c for c in p.get("add",[]) if c]; remove = set(p.get("remove",[]))

    #     # CRITICAL FIX: Update actual scores in state.parsed["scores"] instead of just criteria list
    #     if state.parsed and "scores" in state.parsed:
    #         current_scores = state.parsed["scores"].copy()

    #         # Add criteria: set high score (1.0) to indicate high priority
    #         for criterion in add:
    #             if criterion in ["accessibility", "crowdedness", "safety", "sightseeing"]:
    #                 current_scores[criterion] = 1.0
    #                 print(f"Added criterion '{criterion}' - set score to 1.0")

    #         # Remove criteria: set low score (0.0) to indicate low priority
    #         for criterion in remove:
    #             if criterion in ["accessibility", "crowdedness", "safety", "sightseeing"]:
    #                 current_scores[criterion] = 0.0
    #                 print(f"Removed criterion '{criterion}' - set score to 0.0")

    #         # Update the parsed data with new scores
    #         state.parsed["scores"] = current_scores
    #         print(f"Updated scores: {current_scores}")

    #     # SOPHISTICATED WORKFLOW LOGIC:
    #     # Check if this is a NEW criteria (not in used_criteria - not original_criteria)
    #     new_criteria = [c for c in add if c not in state.used_criteria]
    #     # new_criteria = [c for c in add if c not in state.original_criteria]

    #     if new_criteria:
    #         print(f"Detected new criteria: {new_criteria}")
    #         # Check if user has seen pareto results for these new criteria
    #         for new_crit in new_criteria:
    #             if not state.pareto_shown_for.get(new_crit, False):
    #                 # FIRST TIME asking for new criteria -> Show Pareto filter
    #                 print(f"First time request for '{new_crit}' - showing Pareto results")

    #                 # Determine objectives for Pareto filtering
    #                 mins = ["departure_time"]  # always minimize departure time
    #                 maxs = []

    #                 if new_crit == "crowdedness":
    #                     mins.append("crowdedness")  # crowdedness is minimize
    #                 elif new_crit in ["safety", "sightseeing", "accessibility"]:
    #                     maxs.append(new_crit)  # these are maximize

    #                 # Apply Pareto filtering to current solutions
    #                 # df = state.solutions or pd.DataFrame()
    #                 df = state.solutions.copy() if state.solutions is not None else pd.DataFrame()
    #                 if not df.empty:
    #                     pf = pareto_filter(df, minimize=mins, maximize=maxs)
    #                     state.solutions = pf
    #                     state.pareto_shown_for[new_crit] = True
    #                     return node_present(state, chat_tok, chat_mdl)

    #             else:
    #                 # SUBSEQUENT REQUEST for same criteria -> Re-run MC-RAPTOR with updated scores
    #                 print(f"Subsequent request for '{new_crit}' - re-running MC-RAPTOR with updated scores")

    #                 # Update criteria list for display purposes
    #                 updated_criteria = list(set(state.criteria + [new_crit]))
    #                 state.criteria = updated_criteria

    #                 # Use updated parsed data (with new scores) for MC-RAPTOR re-run
    #                 original_data = state.parsed.copy() if state.parsed else {}
    #                 original_data["start_stop"] = state.start_id or state.start_name
    #                 original_data["end_stop"] = state.end_id or state.end_name

    #                 new_solutions = run_mcraptor(original_data)
    #                 update_solutions_with_concat(state, new_solutions)
    #                 # Keep used_criteria in sync with updated scores
    #                 sc = (state.parsed or {}).get("scores", {}) or {}
    #                 state.used_criteria = choose_used_criteria(sc, threshold=0.5, k=2)
    #                 return node_present(state, chat_tok, chat_mdl)

    #     # NORMAL criteria adjustment (existing criteria or no new criteria detected)
    #     # Update criteria list for display purposes
    #     new_crit = [c for c in state.criteria if c not in remove]
    #     for c in add:
    #         if c not in new_crit: new_crit.append(c)
    #     state.criteria = new_crit or state.criteria

    #     # Re-run routing with updated scores using updated parsed data
    #     original_data = state.parsed.copy() if state.parsed else {}
    #     original_data["start_stop"] = state.start_id or state.start_name
    #     original_data["end_stop"] = state.end_id or state.end_name

    #     new_solutions = run_mcraptor(original_data)
    #     update_solutions_with_concat(state, new_solutions)
    #     # Keep used_criteria in sync with updated scores
    #     sc = (state.parsed or {}).get("scores", {}) or {}
    #     state.used_criteria = choose_used_criteria(sc, threshold=0.5, k=2)
    #     return node_present(state, chat_tok, chat_mdl)

    if act == "pareto_filter":
        # 1) Keep ORIGINAL names for marking
        orig_mins = p.get("minimize", []) or ["departure_time"]
        orig_maxs = p.get("maximize", []) or ["sightseeing"]
    
        # 2) Prepare a working copy
        df = state.solutions.copy() if state.solutions is not None else pd.DataFrame()
        if df.empty:
            state.last_output_md = "No solutions available to filter."
            return state
    
        # 3) Map ORIGINAL names to numeric/DF columns for the actual filter
        mins = ["dep_minutes" if c == "departure_time" else c for c in orig_mins]
        maxs = ["dep_minutes" if c == "departure_time" else c for c in orig_maxs]
    
        # Create dep_minutes if time is used in Pareto
        if ("departure_time" in orig_mins or "departure_time" in orig_maxs):
            if "dep_minutes" not in df.columns:
                # use your util; or pd.to_datetime if you prefer
                df["dep_minutes"] = df["departure_time"].apply(hhmm_to_minutes)
    
        # (Optional) arrival_time → numeric if you support it later
        if "arrival_time" in orig_mins or "arrival_time" in orig_maxs:
            if "arr_minutes" not in df.columns and "arrival_time" in df.columns:
                df["arr_minutes"] = df["arrival_time"].apply(hhmm_to_minutes)
            mins = ["arr_minutes" if c == "arrival_time" else c for c in mins]
            maxs = ["arr_minutes" if c == "arrival_time" else c for c in maxs]
    
        # 4) Validate
        missing_cols = [col for col in (mins + maxs) if col not in df.columns]
        if missing_cols:
            state.last_output_md = (
                f"Cannot filter by {missing_cols} - these columns are not available in the current solutions."
            )
            return state
    
        need = list(dict.fromkeys(mins + maxs))
        df = df.dropna(subset=need)
        if df.empty:
            state.last_output_md = "No solutions left after filtering invalid values in requested dimensions."
            return state
    
        # 5) UX: transfers already minimized
        if "num_transfers" in mins and state.pareto_shown_for.get("num_transfers", False):
            state.last_output_md = (
                "Transfers are already minimized by the routing algorithm. "
                "The current solutions show the routes with the fewest possible transfers."
            )
            return state
    
        # 6) Run Pareto on mapped columns
        pf = pareto_filter(df, minimize=mins, maximize=maxs)
        state.solutions = pf
    
        # 7) IMPORTANT: mark using ORIGINAL names (NOT the mapped ones)
        for crit in (orig_mins + orig_maxs):
            state.pareto_shown_for[crit] = True
    
        return node_present(state, chat_tok, chat_mdl)

    if act == "present":
        return node_present(state, chat_tok, chat_mdl)

    # ask_clarify or unknown
    q = p.get("question","Could you specify a solution ID, new criterion, or the two dimensions for the Pareto set?")
    state.last_output_md = q
    return state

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
    embedding_model: str = "BAAI/bge-small-en-v1.5",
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
    g.add_edge("present_solutions", "interpret_followup")
    g.add_edge("interpret_followup", "apply_action")
    g.add_edge("apply_action", END)
    return g.compile()
