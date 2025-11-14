# LangGraph Transportation Agent - Usage Instructions

## Overview

This guide provides step-by-step instructions for testing the LangGraph Transportation Agent system. The agent integrates sophisticated multi-objective route planning with conversational AI capabilities.

## Prerequisites

### 1. Environment Setup
- Python environment with required packages:
  ```bash
  pip install langgraph langchain pydantic pandas torch transformers peft sklearn
  ```
- CUDA-capable GPU for model inference (recommended)
- Access to the trained LoRA adapters for Qwen2.5-7B or Llama-3-8B

### 2. Required Data Files
Ensure these files exist on your server:
- **Models**: `/mnt/TPC_LLMAgent/data/models/qwen2_5_7b_instruct/qwen/Qwen2.5-7B-Instruct`
- **LoRA Adapters**: `/mnt/TPC_LLMAgent/outputs/qwen2p5_7b_lora`
- **RAG Data**: `/mnt/TPC_LLMAgent/data/london_transit_rag_set_cleaned.jsonl`
- **RAG Index**: `/mnt/TPC_LLMAgent/data/rag_bge_small/rag_index.npz`
- **RAG Metadata**: `/mnt/TPC_LLMAgent/data/rag_bge_small/rag_meta.json`

### 3. Core System Files
Upload these files to `/mnt/TPC_LLMAgent/agent/`:
- `models.py` - Model loading utilities
- `rag_simple.py` - RAG retrieval system
- `tools.py` - Integration with MC-RAPTOR and Pareto filter
- `prompts.py` - System prompts and templates
- `graph_full.py` - Main LangGraph workflow
- `run_agent_qwen.py` - Qwen execution script
- `run_agent_llama3.py` - Llama execution script

## Testing Procedure

### Test 1: Basic Functionality Test

1. **Navigate to agent directory**:
   ```bash
   cd /mnt/TPC_LLMAgent/agent
   ```

2. **Run basic test with Qwen**:
   ```bash
   python run_agent_qwen.py
   ```

3. **Expected output**:
   - Parsed JSON with extracted start/end stops and preference scores
   - Markdown table of route solutions
   - Follow-up response to "Show solution 2"

4. **Verify functionality and debug checks**:
   - ✅ **JSON parsing**: Check console output for "--- Parsed JSON ---" and verify all required fields (start_stop, end_stop, requested_arrival_time, scores) are present with correct data types
   - ✅ **Stop name matching**: Look for "Using fuzzy matching from main_caller" messages; if errors occur, check that state.stop_matching_error contains meaningful error message
   - ✅ **MC-RAPTOR integration**: Verify "Running MC-RAPTOR with original parsed data" appears, check that input_data contains original scores (not 0.8/0.4 artificial ones), and solutions DataFrame has required columns
   - ✅ **Markdown presentation**: Confirm only 8 user-friendly columns displayed (solution_id, departure_time, num_transfers, accessibility, crowdedness, safety, sightseeing, full_journey), not all debugging columns
   - ✅ **Solution selection**: Test with valid ID (e.g., "Show solution 1") and invalid ID (e.g., "Show solution 999") to verify type safety and error handling work

### Test 2: Multi-Turn Conversation Test

1. **Create interactive test script** (`test_interactive.py`):
   ```python
   import os, json
   from agent.graph_full import build_graph_full, AgentState

   # Initialize agent
   app = build_graph_full(
       chat_model_dir="/mnt/TPC_LLMAgent/data/models/qwen2_5_7b_instruct/qwen/Qwen2.5-7B-Instruct",
       parser_base_dir="/mnt/TPC_LLMAgent/data/models/qwen2_5_7b_instruct/qwen/Qwen2.5-7B-Instruct",
       parser_lora_dir="/mnt/TPC_LLMAgent/outputs/qwen2p5_7b_lora",
       rag_mode="embed",
       rag_jsonl_path="/mnt/TPC_LLMAgent/data/london_transit_rag_set_cleaned.jsonl",
       rag_index_npz="/mnt/TPC_LLMAgent/data/rag_bge_small/rag_index.npz",
       rag_index_meta="/mnt/TPC_LLMAgent/data/rag_bge_small/rag_meta.json",
       criteria_threshold=0.6,
   )

   # Test conversation sequence
   queries = [
       "Find me a route from London Bridge to Hyde Park by 15:30, prioritizing accessibility",
       "I want more safety in my routes",  # First mention of new criteria
       "I still want more safety",  # Should trigger MC-RAPTOR re-run
       "Show me Pareto front for time vs sightseeing"  # Explicit Pareto request
   ]

   state = None
   for i, query in enumerate(queries):
       print(f"\n{'='*50}")
       print(f"Query {i+1}: {query}")
       print('='*50)

       if state is None:
           state = AgentState(user_message=query)
       else:
           state.user_message = query

       state = app.invoke(state)
       print(f"Response: {state.last_output_md}")
   ```

2. **Run the test**:
   ```bash
   python test_interactive.py
   ```

3. **Verify sophisticated workflow and debug checks**:
   - ✅ **Initial query**: Check state.parsed["scores"] contains original LLM scores; verify state.original_criteria is populated; ensure solutions DataFrame is stored in state
   - ✅ **First "safety" mention**: Look for "Detected new criteria: ['safety']" and "First time request for 'safety' - showing Pareto results" messages; verify state.pareto_shown_for["safety"] = True is set; check that solutions are filtered, not replaced
   - ✅ **Second "safety" mention**: Confirm "Subsequent request for 'safety' - re-running MC-RAPTOR with updated scores" appears; verify state.parsed["scores"]["safety"] = 1.0; check solution concatenation with "Concatenated X old + Y new = Z total solutions"
   - ✅ **Explicit Pareto request**: Verify column validation occurs; check "Running Pareto filter with preferences" message; ensure no crashes if requested columns are missing

### Test 3: Error Handling and Fallback Test

1. **Test with invalid inputs**:
   ```python
   # Test with non-existent stops
   state = AgentState(user_message="Get me from XYZ123 to ABC456 by 10:00")
   result = app.invoke(state)

   # Test with malformed time
   state = AgentState(user_message="Route from A to B by 25:99")
   result = app.invoke(state)
   ```

2. **Verify fallback behavior and debug checks**:
   - ✅ **Invalid stops**: Check state.stop_matching_error for "Could not find start/end stop" messages; verify node_plan_routes skips MC-RAPTOR and sets error message; confirm no crashes occur
   - ✅ **Malformed times**: Verify coerce_hhmm function corrects format; check that default "12:00" is used if no valid time found; ensure arrive_time variable is defined in run_mcraptor
   - ✅ **MC-RAPTOR failures**: Look for "Error running MC-RAPTOR: ..., using fallback data" message; verify fallback DataFrame has correct column names (num_transfers, not transfers); check solution_id column is present
   - ✅ **Pareto filter failures**: Confirm "Error running sophisticated Pareto filter: ..., using fallback" appears; verify basic O(n²) implementation runs; check column existence validation prevents crashes

### Test 4: Performance and Resource Usage

1. **Monitor resource usage**:
   ```bash
   # Monitor GPU memory
   nvidia-smi -l 1

   # Monitor system resources
   htop
   ```

2. **Time the workflow**:
   ```python
   import time
   start = time.time()
   result = app.invoke(AgentState(user_message="Route from A to B by 12:00"))
   duration = time.time() - start
   print(f"Total time: {duration:.2f} seconds")
   ```

3. **Performance expectations and debug checks**:
   - ✅ **First query timing**: Check model loading messages; verify no "torch.cuda.OutOfMemoryError"; monitor that 4-bit quantization is used for memory efficiency
   - ✅ **Follow-up queries**: Ensure state persistence works; verify no model reloading occurs; check that update_solutions_with_concat preserves solution history
   - ✅ **GPU memory usage**: Use nvidia-smi to confirm <8GB usage; verify models loaded with four_bit=True; check for memory cleanup after completion
   - ✅ **Multi-turn conversations**: Test 5+ turns to ensure state.turn_count increments; verify no exponential growth in state.solutions size; confirm no Python memory leaks with repeated testing

## Troubleshooting Guide

### Common Issues

1. **Import Error: "No module named 'main_caller'"**
   - **Solution**: Ensure the TPC directory is in the Python path
   - Check that `tools.py` correctly adds the parent directory to `sys.path`

2. **CUDA Out of Memory**
   - **Solution**: Reduce model precision or use CPU
   - Modify `four_bit=True` in model loading functions

3. **MC-RAPTOR Returns Empty Results**
   - **Check**: Stop name matching is working
   - **Check**: MC-RAPTOR data files exist
   - **Verify**: Fallback data is displayed correctly

4. **RAG Index Not Found**
   - **Solution**: Build the RAG index first:
   ```bash
   python -m agent.build_rag_index \
     --jsonl /mnt/TPC_LLMAgent/data/london_transit_rag_set_cleaned.jsonl \
     --model BAAI/bge-small-en-v1.5 \
     --out_dir /mnt/TPC_LLMAgent/data/rag_bge_small
   ```

5. **Pareto Filter Errors**
   - **Check**: DataFrame has required columns
   - **Verify**: Pareto_filter.py is importable
   - **Fallback**: Basic O(n²) implementation should work

### Debug Mode

Enable verbose output by modifying `tools.py`:
```python
# In run_mcraptor function, change:
caller = MCRAPTORCaller(verbose=True)  # Enable debug output
```

### Log Analysis

Check the console output for these key indicators:

**Core Functionality:**
- `"Running MC-RAPTOR with original parsed data:"` - MC-RAPTOR execution with preserved scores
- `"Running Pareto filter with preferences: ..."` - Pareto filtering operation
- `"MC-RAPTOR returned X solutions"` - Successful algorithm execution

**Sophisticated Workflow Logic:**
- `"Detected new criteria: ['criterion']"` - New criteria detection
- `"First time request for 'criterion' - showing Pareto results"` - Pareto display trigger
- `"Subsequent request for 'criterion' - re-running MC-RAPTOR with updated scores"` - MC-RAPTOR re-run trigger
- `"Concatenated X old + Y new = Z total solutions"` - Solution persistence working

**Error Handling and Robustness:**
- `"Could not find start/end stop: 'name'"` - Stop matching errors
- `"Error matching stops: ..."` - Stop matching exceptions
- `"Invalid solution ID: ..."` - Type safety for user inputs
- `"Cannot filter by ['column'] - these columns are not available"` - Column validation
- `"Transfers are already minimized by the routing algorithm"` - Special transfer handling
- `"No route solutions are available for your request"` - Graceful empty solution handling

**Data Flow Validation:**
- `"Added criterion 'X' - set score to 1.0"` - Criteria adjustment working
- `"Updated scores: {...}"` - Score modification tracking
- `"Using fallback data with X solutions"` - Fallback mechanisms active

### Enhanced Debug Mode

Add detailed debugging by modifying key functions:

```python
# In tools.py - Enhanced MC-RAPTOR debugging
def run_mcraptor(original_parsed_data: Dict[str, Any]) -> pd.DataFrame:
    print(f"[DEBUG] Input data: {original_parsed_data}")
    print(f"[DEBUG] Original scores preserved: {original_parsed_data.get('scores')}")

    # Your existing code...

    if isinstance(df, pd.DataFrame) and not df.empty:
        print(f"[DEBUG] MC-RAPTOR columns: {list(df.columns)}")
        print(f"[DEBUG] MC-RAPTOR shape: {df.shape}")

# In graph_full.py - Enhanced state debugging
def update_solutions_with_concat(state: AgentState, new_solutions: pd.DataFrame):
    print(f"[DEBUG] Old solutions: {len(state.solutions) if state.solutions is not None else 0}")
    print(f"[DEBUG] New solutions: {len(new_solutions)}")
    # Your existing code...
    print(f"[DEBUG] Final solutions: {len(state.solutions)}")
```

## Expected Test Results

### Successful Test Indicators

1. **JSON Parsing**: Clean JSON with all required fields
2. **Stop Matching**: Successful fuzzy matching or graceful fallback
3. **Route Planning**: Real or fallback solutions displayed
4. **Multi-turn Logic**: Proper state tracking across turns
5. **Pareto Filtering**: Sophisticated workflow working correctly

### Sample Output

```
--- Parsed JSON ---
{
  "start_stop": "London Bridge Station",
  "end_stop": "Hyde Park Corner",
  "requested_arrival_time": "15:30",
  "scores": {
    "accessibility": 0.85,
    "crowdedness": 0.40,
    "safety": 0.45,
    "sightseeing": 0.35
  }
}

--- Presented Solutions (Markdown) ---
## Route Options from London Bridge Station to Hyde Park Corner

| ID | Departure | Transfers | Accessibility | Crowdedness | Safety | Sightseeing |
|----|-----------|-----------|---------------|-------------|--------|-------------|
| 1  | 15:12     | 1         | 0.82          | 0.33        | 0.74   | 0.41        |
| 2  | 15:14     | 0         | 0.71          | 0.28        | 0.69   | 0.55        |

• Route 1 offers better accessibility with one transfer
• Route 2 provides direct service with lower crowdedness
```

## Contact and Support

If you encounter issues not covered in this guide:
1. Check the technical report for detailed system architecture
2. Review the implementation comments in each module
3. Verify all prerequisites are correctly installed
4. Test individual components (MC-RAPTOR, Pareto filter) separately

The system is designed to be robust with multiple fallback mechanisms, so most issues should not prevent basic functionality from working.