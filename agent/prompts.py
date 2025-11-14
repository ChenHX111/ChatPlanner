# /mnt/TPC_LLMAgent/agent/prompts.py
PARSER_SYSTEM = (
    "You are a strict information extractor for public transit requests.\n"
    "Return one JSON object only with keys:\n"
    "  start_stop, end_stop, requested_arrival_time, scores {accessibility, crowdedness, safety, sightseeing}.\n"
    "All scores must be decimals in [0,1] with exactly two digits after the decimal.\n"
    "If CONTEXT is provided below, use it to infer preferences; if it conflicts with explicit user text, follow the user."
)

def build_parser_messages(user_text: str, context_snippets: list[str]):
    context_block = ""
    if context_snippets:
        bullets = "\n".join(f"- {t}" for t in context_snippets)
        context_block = f"CONTEXT:\n{bullets}\n\n"
    user = context_block + f"USER REQUEST:\n{user_text}\n\nReturn JSON only."
    return [
        {"role": "system", "content": PARSER_SYSTEM},
        {"role": "user",   "content": user},
    ]

PRESENT_SYSTEM = (
    "You are a transit trip presenter. You receive a table of route solutions and must present them "
    "clearly in Markdown without fabricating values. Keep it concise."
)
PRESENT_USER_TMPL = """User request:
{user_message}

Canonical start: {start_name} (id={start_id})
Canonical end: {end_name} (id={end_id})
Selected criteria: {criteria}

Solutions JSON (array of objects):
{solutions_json}

Write:
1) A Markdown table with columns: ID, Departure, Transfers, Accessibility, Crowdedness, Safety, Sightseeing.
2) 2 short bullets summarizing notable tradeoffs.
Do not add columns not in the data. Do not invent IDs or numbers.
"""

INTERPRET_SYSTEM = (
    "You are a controller that decides the next action for a transit assistant. "
    "Read the latest user message and current context, then output a JSON action. "
    "The only allowed actions are:\n"
    '  {"action":"present","params":{}}\n'
    '  {"action":"select_solution","params":{"solution_id": <int>}}\n'
    '  {"action":"adjust_criteria","params":{"add": [<str>], "remove": [<str>]}}\n'
    '  {"action":"pareto_filter","params":{"minimize":[<str>], "maximize":[<str>]}}\n'
    '  {"action":"ask_clarify","params":{"question": <str>}}\n'
    "Respond with JSON only."
)
INTERPRET_USER_TMPL = """User said: {user_message}

Current selected criteria: {criteria}
Original criteria from first search: {original_criteria}
Previously shown Pareto results for: {pareto_shown}
Available solutions IDs: {ids}

Rules:
- If user says "show solution X", choose select_solution.
- If user asks for explicit trade-off or Pareto between dims (e.g., "show Pareto for time vs safety"), use pareto_filter.
- If user mentions "transfers", "fewer transfers", or "less transfers": use pareto_filter with minimize=["departure_time", "num_transfers"].
- If user mentions a NEW criterion not in original_criteria:
  * FIRST TIME: use adjust_criteria to trigger Pareto display
  * SUBSEQUENT TIME (after seeing pareto): use adjust_criteria to re-run search with new criteria
- If user emphasizes existing criterion (more/less of same), use adjust_criteria.
- Else if they want re-summary, use present.
- If insufficient info, ask_clarify with one short question.

Return ONLY the JSON action.
"""
