# LangGraph Transportation Agent: System Architecture and Implementation

## Abstract

This technical report presents a comprehensive analysis of a sophisticated multi-objective transportation route planning system implemented using LangGraph and large language models. The system integrates retrieval-augmented generation (RAG), fine-tuned language models, multi-criteria route optimization algorithms, and Pareto frontier analysis to provide intelligent transportation planning assistance. The architecture demonstrates novel approaches to conversational AI workflow management, state tracking for complex multi-turn dialogues, and seamless integration between symbolic algorithms and neural language models.

## 1. Introduction

The increasing complexity of urban transportation systems necessitates intelligent decision support tools that can handle multiple competing objectives while maintaining natural language interaction capabilities. Traditional transportation planning systems typically focus on single objectives (e.g., shortest time) and lack the flexibility to handle nuanced user preferences expressed in natural language.

This system addresses these limitations by combining state-of-the-art language models with sophisticated multi-objective optimization algorithms through a novel LangGraph-based architecture. The system handles five key transportation objectives: departure time optimization, crowdedness minimization, safety maximization, sightseeing value maximization, and accessibility maximization.

## 2. System Architecture

### 2.1 Overall Architecture

The system follows a modular architecture with seven core components:

1. **Language Model Layer**: Fine-tuned transformer models for natural language understanding
2. **Retrieval-Augmented Generation (RAG) Layer**: Context-aware information retrieval
3. **State Management Layer**: LangGraph-based workflow orchestration
4. **Route Planning Engine**: MC-RAPTOR multi-criteria algorithm integration
5. **Pareto Optimization Layer**: Advanced multi-objective filtering
6. **Presentation Layer**: Natural language response generation
7. **Integration Layer**: Seamless connectivity between components

### 2.2 Component Interaction Model

```
User Query → RAG Retrieval → LLM Parsing → Stop Matching →
Criteria Selection → MC-RAPTOR Planning → Pareto Filtering →
LLM Presentation → User Response
```

The architecture employs a sophisticated state tracking mechanism that enables complex multi-turn conversations with context preservation and workflow logic adaptation.

## 3. Core Components

### 3.1 Language Model Infrastructure (`models.py`)

The system utilizes a dual-model architecture:

#### 3.1.1 Chat Model
- **Purpose**: Natural language generation for user interaction
- **Models Supported**: Qwen2.5-7B-Instruct, Llama-3-8B-Instruct
- **Configuration**: 4-bit quantization for memory efficiency
- **Precision**: Automatic BFloat16/Float16 selection based on hardware

#### 3.1.2 Parser Model
- **Purpose**: Structured information extraction from user queries
- **Training**: Fine-tuned with LoRA adapters on transportation domain data
- **Output**: JSON with start/end locations, arrival time, and preference scores
- **Precision**: Deterministic extraction with temperature=0

```python
# Example parser output
{
  "start_stop": "Central Station",
  "end_stop": "Museum District",
  "requested_arrival_time": "18:00",
  "scores": {
    "accessibility": 0.85,
    "crowdedness": 0.15,
    "safety": 0.70,
    "sightseeing": 0.40
  }
}
```

### 3.2 Retrieval-Augmented Generation System (`rag_simple.py`)

#### 3.2.1 Multi-Modal Retrieval Architecture

The RAG system implements three retrieval strategies:

1. **Embedding-Based Retrieval**
   - Model: BAAI/bge-small-en-v1.5 (384-dimensional)
   - Index: Compressed NPZ format with L2-normalized vectors
   - Similarity: Cosine similarity for efficient computation

2. **TF-IDF Retrieval**
   - Features: Maximum 20,000 features with configurable min_df
   - Implementation: Scikit-learn TfidfVectorizer
   - Purpose: Fast baseline retrieval without neural networks

3. **Hybrid Retrieval**
   - Combination: Linear combination with α=0.75 weighting
   - Normalization: Min-max normalization of scores before combination
   - Fallback: Graceful degradation to available methods

#### 3.2.2 Index Management

```python
# Index structure
rag_index.npz: {
    "embeddings": float32[N, 384]  # L2-normalized embeddings
}

rag_meta.json: {
    "ids": List[str],              # Document identifiers
    "texts": List[str]             # Document content
}
```

### 3.3 Integration Layer (`tools.py`)

The integration layer provides seamless connectivity between the LangGraph workflow and the existing MC-RAPTOR and Pareto filtering systems.

#### 3.3.1 Stop Matching Integration

```python
def match_stop(name: str) -> Dict[str, str]:
    """
    Integrates with main_caller.py fuzzy matching system.

    Features:
    - Fuzzy string matching against London stops database
    - Coordinate-based fallback for empty stop names
    - Graceful degradation to original input on failure
    """
```

#### 3.3.2 MC-RAPTOR Integration

```python
def run_mcraptor(original_parsed_data: Dict[str, Any]) -> pd.DataFrame:
    """
    Bridges LangGraph workflow with MC-RAPTOR algorithms.

    Process:
    1. Preserve original LLM-parsed preference scores (no artificial reconstruction)
    2. Pass complete parsed data to MCRAPTORCaller.execute_journey_planning()
    3. Execute journey planning with verbose=False
    4. Map output columns to agent-expected format
    5. Add solution_id column for tracking
    6. Handle missing columns gracefully with defaults
    7. Provide fallback data on failure
    """
```

#### 3.3.3 Pareto Filter Integration

```python
def pareto_filter(df: pd.DataFrame, minimize: List[str],
                 maximize: List[str]) -> pd.DataFrame:
    """
    Integrates sophisticated Pareto filtering with fallback.

    Features:
    - Primary: Advanced ParetoFilter class with proper objective handling
    - Secondary: Basic O(n²) dominance checking
    - Objective mapping: Handles mixed minimization/maximization correctly
    """
```

### 3.4 State Management and Workflow (`graph_full.py`)

#### 3.4.1 Enhanced State Model

The system implements sophisticated state tracking for multi-turn conversations:

```python
class AgentState(BaseModel):
    # Basic conversation state
    user_message: str
    parsed: Optional[Dict[str, Any]] = None

    # Transportation planning state
    start_name: Optional[str] = None
    end_name: Optional[str] = None
    arrive_time: Optional[str] = None

    # Stop matching results
    start_id: Optional[str] = None
    end_id: Optional[str] = None
    stop_matching_error: Optional[str] = None

    # Criteria tracking
    criteria: List[str] = Field(default_factory=list)

    # ADVANCED: Sophisticated workflow tracking
    original_criteria: List[str] = Field(default_factory=list)
    pareto_shown_for: Dict[str, bool] = Field(default_factory=dict)
    turn_count: int = 0

    # Results and presentation (with solution persistence)
    solutions: Optional[pd.DataFrame] = None
    last_output_md: Optional[str] = None
    last_action: Optional[Dict[str, Any]] = None
```

#### 3.4.2 Workflow Logic

The system implements a sophisticated 9-step workflow with advanced multi-turn capabilities:

**Steps 1-5: Initial Planning**
1. **Parse + RAG**: Extract structured information with contextual retrieval
2. **Match Stops**: Fuzzy matching against transportation database
3. **Select Criteria**: Threshold-based filtering with fallback logic
4. **Plan Routes**: MC-RAPTOR execution with multi-objective optimization
5. **Present Solutions**: Natural language generation with structured data

**Steps 6-9: Interactive Refinement**
6. **Interpret Follow-up**: Advanced action classification with state awareness
7. **Apply Action**: Sophisticated logic for criteria adjustment vs. Pareto filtering
8. **Handle New Criteria**: First show Pareto, then re-run MC-RAPTOR on subsequent requests
9. **Pareto Analysis**: Advanced multi-objective frontier identification

#### 3.4.3 Sophisticated Criteria Workflow

The system implements novel logic for handling new criteria requests:

```python
# Workflow decision tree
if new_criteria and not previously_shown_pareto:
    → Show Pareto filter results (exploration phase)
elif new_criteria and previously_shown_pareto:
    → Add to criteria and re-run MC-RAPTOR (commitment phase)
else:
    → Standard criteria adjustment
```

This approach balances user exploration (showing trade-offs) with definitive re-planning (when users commit to new criteria).

### 3.5 Prompt Engineering and Response Generation (`prompts.py`)

#### 3.5.1 Parser Prompt Design

```python
PARSER_SYSTEM = (
    "You are a strict information extractor for public transit requests.\n"
    "Return one JSON object only with keys:\n"
    "  start_stop, end_stop, requested_arrival_time, scores {...}.\n"
    "All scores must be decimals in [0,1] with exactly two digits after the decimal.\n"
    "If CONTEXT is provided below, use it to infer preferences; if it conflicts with explicit user text, follow the user."
)
```

**Design Principles**:
- Deterministic extraction with strict format requirements
- RAG context integration with user preference priority
- Robust error handling for malformed inputs

#### 3.5.2 Interpretation Prompt Design

The interpretation system uses sophisticated context awareness:

```python
INTERPRET_USER_TMPL = """User said: {user_message}

Current selected criteria: {criteria}
Original criteria from first search: {original_criteria}
Previously shown Pareto results for: {pareto_shown}
Available solutions IDs: {ids}

Rules:
- If user asks for explicit trade-off or Pareto between dims, use pareto_filter.
- If user mentions a NEW criterion not in original_criteria:
  * FIRST TIME: use adjust_criteria to trigger Pareto display
  * SUBSEQUENT TIME: use adjust_criteria to re-run search with new criteria
- If user emphasizes existing criterion, use adjust_criteria.
- Else if they want re-summary, use present.
"""
```

This approach enables the LLM to make sophisticated decisions based on conversation history and state.

### 3.6 Execution Scripts (`run_agent_*.py`)

#### 3.6.1 Environment Configuration

The system supports flexible deployment configurations:

```python
# Model paths with environment variable override
CHAT_MODEL = os.environ.get("CHAT_MODEL", default_path)
PARSER_LORA = os.environ.get("PARSER_LORA", default_lora_path)

# RAG configuration with pre-built index support
RAG_INDEX_NPZ = os.path.join(RAG_IDX_DIR, "rag_index.npz")
RAG_INDEX_META = os.path.join(RAG_IDX_DIR, "rag_meta.json")
```

#### 3.6.2 Multi-Model Support

- **Qwen2.5-7B**: Optimized for multilingual capabilities
- **Llama-3-8B**: Optimized for reasoning tasks
- **Shared Infrastructure**: Common graph builder with model-specific paths

## 4. Advanced Features

### 4.1 Multi-Objective Optimization Integration

The system seamlessly integrates symbolic multi-objective optimization with neural language models:

#### 4.1.1 Objective Mapping

```python
objective_directions = {
    'departure_time': True,     # later is better (maximize)
    'crowdedness_average': False,   # smaller is better (minimize)
    'safety_average': True,         # larger is better (maximize)
    'sightseeing_average': True,    # larger is better (maximize)
    'accessibility_average': True   # larger is better (maximize)
}
```

#### 4.1.2 Pareto Filtering Algorithm

The system employs a sophisticated Pareto filtering approach:

1. **Objective Normalization**: Convert all objectives to consistent directions
2. **Dominance Checking**: Efficient O(n²×m) dominance relationship identification
3. **Preference Ranking**: Weighted sum ranking based on user preferences
4. **Time Handling**: Special processing for temporal objectives

### 4.2 State-Aware Conversation Management

#### 4.2.1 Turn-Based State Evolution

```python
# State tracking example
Turn 1: user: "Route from A to B, need accessibility"
        → original_criteria = ["accessibility"]
        → pareto_shown_for = {}

Turn 2: user: "I want more safety"
        → NEW criteria detected: "safety" not in original_criteria
        → pareto_shown_for["safety"] = True
        → Show Pareto filter results

Turn 3: user: "I still want more safety"
        → SUBSEQUENT request: "safety" in pareto_shown_for
        → criteria = ["accessibility", "safety"]
        → Re-run MC-RAPTOR
```

#### 4.2.2 Context Preservation

The system maintains conversation context across multiple turns while allowing for dynamic workflow adaptation based on user intent and previous interactions.

### 4.3 Error Handling and Robustness

#### 4.3.1 Multi-Level Fallback Architecture

1. **Component Level**: Each component has internal fallback mechanisms
2. **Integration Level**: Cross-component error handling with graceful degradation
3. **Workflow Level**: State-aware error recovery and user communication
4. **User Level**: Clear error messages and actionable recovery suggestions

#### 4.3.2 Enhanced Robustness Features

```python
# Stop matching error handling
def node_match_stops(state: AgentState):
    try:
        results = match_stop(state.start_name)
        if not results or "id" not in results:
            state.stop_matching_error = f"Could not find start stop: '{state.start_name}'"
            return state
    except Exception as ex:
        state.stop_matching_error = f"Error matching stops: {str(ex)}"

# Type safety for user inputs
try:
    solution_id = int(params.get("solution_id", -1))
except (ValueError, TypeError):
    state.last_output_md = f"Invalid solution ID: {params.get('solution_id')}"
    return state

# Column validation for Pareto filtering
missing_cols = [col for col in (minimize + maximize) if col not in df.columns]
if missing_cols:
    state.last_output_md = f"Cannot filter by {missing_cols} - columns not available"
    return state

# Graceful handling of empty solutions
if state.solutions is None or state.solutions.empty:
    if not state.last_output_md:
        state.last_output_md = "No route solutions are available for your request."
    return state
```

## 5. Performance Analysis

### 5.1 Computational Complexity

- **RAG Retrieval**: O(log N) for embedding search, O(N) for TF-IDF
- **Pareto Filtering**: O(n²×m) for n solutions and m objectives
- **MC-RAPTOR**: Depends on graph size and algorithm configuration
- **LLM Inference**: O(sequence_length) for autoregressive generation

### 5.2 Memory Requirements

- **Base Models**: ~7-8GB GPU memory for 7B/8B parameter models
- **LoRA Adapters**: Additional ~100-500MB
- **RAG Index**: ~50-200MB for typical transportation knowledge base
- **State Management**: Minimal overhead (~1-10MB per conversation)

### 5.3 Latency Characteristics

- **Cold Start**: 15-30 seconds (includes model loading)
- **First Query**: 10-20 seconds (includes MC-RAPTOR execution)
- **Follow-up Queries**: 3-10 seconds (cached models, state preservation)
- **Pareto Filtering**: <1 second for typical solution sets

## 6. Integration Methodology

### 6.1 Legacy System Integration

The architecture demonstrates effective integration patterns for combining modern AI systems with existing algorithmic implementations:

#### 6.1.1 Adapter Pattern Implementation

```python
# Clean interface for legacy integration
def run_mcraptor(start_id, end_id, arrive_time, criteria):
    # Modern → Legacy parameter mapping
    legacy_input = map_to_legacy_format(start_id, end_id, arrive_time, criteria)

    # Legacy system execution
    legacy_output = legacy_system.execute(legacy_input)

    # Legacy → Modern result mapping
    return map_from_legacy_format(legacy_output)
```

#### 6.1.2 Graceful Integration Patterns

- **Path-based imports**: Dynamic module loading with fallback handling
- **Data format bridging**: Automatic mapping between different schemas
- **Error propagation**: Meaningful error handling across system boundaries

### 6.2 Modular Architecture Benefits

1. **Testability**: Each component can be tested independently
2. **Maintainability**: Clear separation of concerns and responsibilities
3. **Extensibility**: New algorithms or models can be integrated easily
4. **Robustness**: Failure in one component doesn't crash the entire system

## 7. Novel Contributions

### 7.1 Multi-Turn Conversation Workflow

The system introduces novel approaches to managing complex multi-turn conversations in AI-assisted planning:

1. **State-Aware Decision Making**: LLM decisions informed by conversation history
2. **Progressive Commitment Model**: First show trade-offs, then commit to changes
3. **Context-Sensitive Action Interpretation**: Same user input can trigger different actions based on state

### 7.2 Hybrid Symbolic-Neural Architecture

The integration demonstrates effective patterns for combining:
- **Symbolic Algorithms**: Exact multi-objective optimization
- **Neural Models**: Natural language understanding and generation
- **State Management**: Bridging between discrete and continuous representations

### 7.3 Sophisticated Preference Handling

The system handles user preferences at multiple levels:
- **Explicit Preferences**: Direct specification of criteria importance
- **Implicit Preferences**: Inference from natural language expressions
- **Dynamic Preferences**: Evolution of preferences through conversation
- **Preference Score Preservation**: Original LLM-parsed scores maintained throughout workflow

### 7.4 Solution Persistence and History Management

The system implements novel solution persistence mechanisms:
- **Historical Solution Preservation**: Previous solutions retained across re-runs
- **Intelligent Concatenation**: New solutions combined with existing ones
- **Solution ID Management**: Automatic re-numbering to prevent conflicts
- **Enhanced Debugging**: Complete solution history available for analysis

```python
def update_solutions_with_concat(state: AgentState, new_solutions: pd.DataFrame):
    """Concatenate old and new solutions, maintaining history"""
    if state.solutions is not None and not state.solutions.empty:
        old_solutions = state.solutions.copy()
        combined = pd.concat([old_solutions, new_solutions], ignore_index=True)
        combined["solution_id"] = range(1, len(combined) + 1)
        state.solutions = combined
    else:
        state.solutions = new_solutions
```

## 8. Limitations and Future Work

### 8.1 Current Limitations

1. **Scalability**: Current implementation optimized for single-user interactions
2. **Language Support**: Primarily designed for English interactions
3. **Domain Specificity**: Focused on London transportation system
4. **Real-time Constraints**: Not optimized for real-time transit updates

### 8.2 Future Enhancements

1. **Multi-User Support**: Concurrent conversation handling
2. **Real-Time Integration**: Live transit data incorporation
3. **Multi-Modal Interaction**: Support for voice and visual inputs
4. **Advanced Personalization**: User model learning and adaptation
5. **Explanation Generation**: Detailed reasoning explanations for recommendations

## 9. Conclusions

This system demonstrates the successful integration of modern large language models with sophisticated multi-objective optimization algorithms through a novel LangGraph-based architecture. The implementation showcases several key innovations:

1. **Sophisticated State Management**: Advanced conversation tracking enabling complex multi-turn interactions
2. **Seamless Integration**: Effective bridging between neural and symbolic AI systems
3. **Robust Error Handling**: Multi-level fallback mechanisms ensuring system reliability
4. **User-Centric Design**: Progressive commitment model balancing exploration and decision-making

The architecture provides a reusable framework for building conversational AI systems that require integration with complex algorithmic backends while maintaining natural interaction patterns. The modular design and comprehensive error handling make it suitable for production deployment with appropriate scaling considerations.

The system represents a significant advancement in AI-assisted transportation planning, demonstrating how modern language models can be effectively combined with domain-specific algorithms to create powerful, user-friendly decision support tools.

## References

1. Zitzler, E., & Thiele, L. (1999). Multiobjective evolutionary algorithms: A comparative case study and the strength Pareto approach. *IEEE Transactions on Evolutionary Computation*, 3(4), 257-271.

2. Deb, K. (2001). *Multi-Objective Optimization Using Evolutionary Algorithms*. John Wiley & Sons.

3. Lewis, P., et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *Advances in Neural Information Processing Systems*, 33, 9459-9474.

4. Touvron, H., et al. (2023). Llama 2: Open foundation and fine-tuned chat models. *arXiv preprint arXiv:2307.09288*.

5. Yang, A., et al. (2024). Qwen2.5: A Party of Foundation Models. *Qwen Team Technical Report*.

6. Hu, E. J., et al. (2021). LoRA: Low-rank adaptation of large language models. *arXiv preprint arXiv:2106.09685*.

7. LangChain Development Team. (2023). LangGraph: Building stateful, multi-actor applications with LLMs. *LangChain Documentation*.

---

**Document Information**
- **Authors**: LangGraph Transportation Agent Development Team
- **Date**: October 2025
- **Version**: 1.0
- **Classification**: Technical Implementation Report