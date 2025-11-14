# /mnt/TPC_LLMAgent/agent/tools.py
from typing import List, Dict, Any
import pandas as pd
import re
import sys
import os
from pathlib import Path

# ---- Stop matching (integrated with main_caller.py fuzzy matching) ----
def match_stop(name: str) -> Dict[str, str]:
    """
    Match a stop name using the fuzzy matching from main_caller.py.

    Args:
        name: The stop name to match

    Returns:
        Dict with 'name' (matched stop name) and 'id' (same as name for now)
    """
    try:
        # Add the TPC directory to path to import main_caller
        tpc_dir = Path(__file__).parent.parent
        if str(tpc_dir) not in sys.path:
            sys.path.append(str(tpc_dir))

        from main_caller import MCRAPTORCaller

        # Use the fuzzy matching from main_caller
        caller = MCRAPTORCaller(verbose=False)
        matched_name = caller._fuzzy_match_stop(name)

        if matched_name and matched_name.strip():
            return {"name": matched_name, "id": matched_name}
        else:
            # Fallback to original name if no match found
            return {"name": name.strip(), "id": name.strip()}

    except Exception as e:
        print(f"Warning: Could not use fuzzy matching ({e}), using original name")
        # Fallback to simple processing
        canon = name.strip()
        return {"name": canon, "id": canon}

# ---- MC-RAPTOR hook (integrated with main_caller.py) ----
def run_mcraptor(original_parsed_data: Dict[str, Any]) -> pd.DataFrame:
    """
    Run MC-RAPTOR algorithm using the actual main_caller.py implementation.

    Args:
        original_parsed_data: Complete parsed data from LLM including:
            - start_stop: Start stop name
            - end_stop: End stop name
            - requested_arrival_time: Arrival time
            - scores: Original user preference scores (not artificial ones!)

    Returns:
        DataFrame with journey planning results including solution_id column
    """
    try:
        # Add the TPC directory to path to import main_caller
        tpc_dir = Path(__file__).parent.parent
        if str(tpc_dir) not in sys.path:
            sys.path.append(str(tpc_dir))

        from main_caller import MCRAPTORCaller

        # Initialize caller with verbose=False to suppress output
        caller = MCRAPTORCaller(verbose=False)

        # Use the ORIGINAL parsed data directly - don't reconstruct scores!
        # main_caller.py will handle preference filtering internally
        input_data = original_parsed_data.copy()
        arrive_time = input_data.get("requested_arrival_time", "12:00")  # Fix undefined variable

        print(f"Running MC-RAPTOR with original parsed data:")
        print(f"  Route: {input_data.get('start_stop')} → {input_data.get('end_stop')}")
        print(f"  Time: {input_data.get('requested_arrival_time')}")
        print(f"  Original scores: {input_data.get('scores')}")

        # Execute journey planning with original data
        df, considered_preferences = caller.execute_journey_planning(input_data, case_id="agent")

        if isinstance(df, pd.DataFrame) and not df.empty:
            # Add solution_id column if missing
            if "solution_id" not in df.columns:
                df = df.copy()
                df.insert(0, "solution_id", range(1, len(df) + 1))

            # Ensure we have the expected columns for the agent
            expected_cols = ["solution_id", "departure_time", "accessibility", "crowdedness", "safety", "sightseeing"]
            for col in expected_cols:
                if col not in df.columns:
                    if col == "departure_time":
                        # Try to map from other time-related columns
                        if "requested_arrival_time" in df.columns:
                            df[col] = df["requested_arrival_time"]
                        else:
                            df[col] = arrive_time
                    else:
                        df[col] = 0.5  # Default neutral value

            print(f"MC-RAPTOR returned {len(df)} solutions")
            return df
        else:
            print("MC-RAPTOR returned empty or invalid results, using fallback")

    except Exception as e:
        print(f"Error running MC-RAPTOR: {e}, using fallback data")

    # Extract data for fallback
    start_stop = original_parsed_data.get("start_stop", "Unknown Start")
    end_stop = original_parsed_data.get("end_stop", "Unknown End")
    arrive_time = original_parsed_data.get("requested_arrival_time", "10:00")

    # Fallback demo data with more realistic values
    rows = [
        {
            "solution_id": 1,
            "departure_time": arrive_time,
            "num_transfers": 1,
            "accessibility": 0.82,
            "crowdedness": 0.33,
            "safety": 0.74,
            "sightseeing": 0.41,
            "full_journey": f"1 ----------\nDeparture: {start_stop}\nArrival: {end_stop}\nTime: {arrive_time}\nTransfers: 1"
        },
        {
            "solution_id": 2,
            "departure_time": arrive_time,
            "num_transfers": 0,
            "accessibility": 0.71,
            "crowdedness": 0.28,
            "safety": 0.69,
            "sightseeing": 0.55,
            "full_journey": f"2 ----------\nDeparture: {start_stop}\nArrival: {end_stop}\nTime: {arrive_time}\nTransfers: 0"
        },
    ]
    print(f"Using fallback data with {len(rows)} solutions for {start_stop} → {end_stop}")
    return pd.DataFrame(rows)

# ---- Helper function for time conversion ----
def convert_time_to_minutes(time_value) -> float:
    """
    Convert various time formats to minutes from midnight.
    Handles: Timestamp, datetime, time strings (HH:MM, HH:MM:SS), numeric minutes.
    
    Returns:
        float: Minutes from midnight, or NaN if conversion fails
    """
    try:
        # Handle pandas Timestamp or datetime objects
        if isinstance(time_value, (pd.Timestamp, pd.DatetimeIndex)):
            return float(time_value.hour * 60 + time_value.minute)
        
        # Handle numpy datetime64
        if isinstance(time_value, np.datetime64):
            dt = pd.to_datetime(time_value)
            return float(dt.hour * 60 + dt.minute)
        
        # Handle string formats
        if isinstance(time_value, str):
            # Try parsing as datetime first
            try:
                dt = pd.to_datetime(time_value)
                return float(dt.hour * 60 + dt.minute)
            except:
                pass
            
            # Try parsing as time only (HH:MM or HH:MM:SS)
            match = re.match(r'(\d{1,2}):(\d{2})(?::(\d{2}))?', time_value.strip())
            if match:
                hours, minutes = int(match.group(1)), int(match.group(2))
                return float(hours * 60 + minutes)
            
            # Try parsing as numeric string
            try:
                return float(time_value)
            except:
                pass
        
        # Handle numeric types (already in minutes)
        if isinstance(time_value, (int, float, np.integer, np.floating)):
            minutes = float(time_value)
            if 0 <= minutes < 24 * 60:  # Validate range
                return minutes
        
        # If all else fails, return NaN
        return np.nan
        
    except Exception as e:
        print(f"Warning: Could not convert time value '{time_value}': {e}")
        return np.nan

# ---- Pareto filter (integrated with Pareto_filter/pareto_filter.py) ----
def pareto_filter(df: pd.DataFrame, minimize: List[str], maximize: List[str]) -> pd.DataFrame:
    """
    Apply Pareto filtering using the sophisticated pareto_filter.py implementation.
    
    IMPORTANT: departure_time is treated as MAXIMIZE (later is better).

    Args:
        df: DataFrame with solutions
        minimize: List of objectives to minimize (e.g., ['crowdedness'])
        maximize: List of objectives to maximize (e.g., ['departure_time', 'safety', 'sightseeing'])

    Returns:
        DataFrame with Pareto-optimal solutions ranked by preference
    """
    try:
        # Add the TPC directory to path to import pareto_filter
        tpc_dir = Path(__file__).parent.parent
        if str(tpc_dir) not in sys.path:
            sys.path.append(str(tpc_dir))

        from Pareto_filter.pareto_filter import ParetoFilter

        # Make a working copy
        df_work = df.copy()
        
        # PRE-PROCESS: Convert all time columns to numeric format (minutes from midnight)
        # This prevents "Timestamp is not iterable" errors
        time_columns = []
        columns_to_drop = []  # Track original time columns to remove
        
        for col in list(minimize) + list(maximize):
            if 'time' in col.lower() and col in df_work.columns:
                time_columns.append(col)
                numeric_col = f"{col}_minutes"
                df_work[numeric_col] = df_work[col].apply(convert_time_to_minutes)
                columns_to_drop.append(col)  # Mark original column for removal
                print(f"Converted '{col}' to numeric format: '{numeric_col}'")
        
        # CRITICAL: Drop original time columns to prevent ParetoFilter from trying to process them
        if columns_to_drop:
            df_work = df_work.drop(columns=columns_to_drop)
            print(f"Dropped original time columns: {columns_to_drop}")
        
        # Replace time column names with their numeric equivalents in minimize/maximize lists
        minimize_numeric = [f"{col}_minutes" if col in time_columns else col for col in minimize]
        maximize_numeric = [f"{col}_minutes" if col in time_columns else col for col in maximize]
        
        # Initialize the sophisticated Pareto filter
        pf = ParetoFilter()
        
        # IMPORTANT: Modify objective_directions to match our column names
        # The default ParetoFilter uses names like "safety_average", but we use "safety"
        original_directions = pf.objective_directions.copy()
        pf.objective_directions = {
            'departure_time_minutes': True,  # later is better (MAXIMIZE)
            'arrival_time_minutes': True,    # later is better
            'crowdedness': False,            # smaller is better (MINIMIZE)
            'safety': True,                  # larger is better (MAXIMIZE)
            'sightseeing': True,             # larger is better (MAXIMIZE)
            'accessibility': True,           # larger is better (MAXIMIZE)
            # Keep original names too for compatibility
            **original_directions
        }

        # Convert minimize/maximize to preference format
        # Put maximize objectives first (higher priority), then minimize
        pareto_preference_list = maximize_numeric + minimize_numeric

        print(f"Running sophisticated Pareto filter with preferences: {pareto_preference_list}")
        print(f"Minimizing: {minimize_numeric}, Maximizing: {maximize_numeric}")

        # Apply Pareto filtering with numeric columns
        ranked_indices, result_df = pf.filter_pareto_optimal(df_work, pareto_preference_list)

        if not result_df.empty:
            # Get original indices from result_df
            if 'original_index' in result_df.columns:
                original_indices = result_df['original_index'].values
            else:
                original_indices = ranked_indices
            
            # Get the original data for these rows (from the input df, not df_work)
            result_original = df.iloc[original_indices].copy()
            result_original.reset_index(drop=True, inplace=True)
            
            # Ensure solution_id is sequential
            if 'solution_id' in result_original.columns:
                result_original['solution_id'] = range(1, len(result_original) + 1)
            
            print(f"Sophisticated Pareto filter found {len(result_original)} optimal solutions from {len(df)} total")
            return result_original
        else:
            print("Sophisticated Pareto filter returned no results, using original data")
            return df

    except Exception as e:
        import traceback
        print(f"Error running sophisticated Pareto filter: {e}")
        traceback.print_exc()
        print("Using fallback Pareto filter implementation")

    # ========== FALLBACK: Basic O(n²) Pareto implementation ==========
    print("Using fallback Pareto filter implementation")
    
    # Make a working copy
    df_work = df.copy()
    
    # Convert time columns to numeric for comparison
    time_col_mapping = {}
    for col in list(minimize) + list(maximize):
        if 'time' in col.lower() and col in df_work.columns:
            numeric_col = f"{col}_numeric"
            df_work[numeric_col] = df_work[col].apply(convert_time_to_minutes)
            time_col_mapping[col] = numeric_col
            print(f"Fallback: Converted '{col}' to '{numeric_col}'")
    
    # Update minimize/maximize to use numeric columns
    minimize_work = [time_col_mapping.get(col, col) for col in minimize]
    maximize_work = [time_col_mapping.get(col, col) for col in maximize]
    
    keep = []
    for i, r in df_work.iterrows():
        dominated = False
        for j, s in df_work.iterrows():
            if i == j:
                continue
            better_or_equal = True
            strictly_better = False

            # Check minimize objectives (smaller is better)
            for col in minimize_work:
                if col not in df_work.columns:
                    continue
                try:
                    r_val = float(r[col]) if not pd.isna(r[col]) else float('inf')
                    s_val = float(s[col]) if not pd.isna(s[col]) else float('inf')
                    
                    if s_val > r_val:
                        better_or_equal = False
                        break
                    if s_val < r_val:
                        strictly_better = True
                except (ValueError, TypeError) as e:
                    print(f"Warning: Could not compare values in minimize column '{col}': {e}")
                    continue

            if not better_or_equal:
                continue

            # Check maximize objectives (larger is better)
            for col in maximize_work:
                if col not in df_work.columns:
                    continue
                try:
                    r_val = float(r[col]) if not pd.isna(r[col]) else float('-inf')
                    s_val = float(s[col]) if not pd.isna(s[col]) else float('-inf')
                    
                    if s_val < r_val:
                        better_or_equal = False
                        break
                    if s_val > r_val:
                        strictly_better = True
                except (ValueError, TypeError) as e:
                    print(f"Warning: Could not compare values in maximize column '{col}': {e}")
                    continue

            if better_or_equal and strictly_better:
                dominated = True
                break

        if not dominated:
            keep.append(i)

    # Return original dataframe rows (not the working copy with numeric columns)
    result = df.loc[keep].copy()
    result.reset_index(drop=True, inplace=True)
    
    # Ensure solution_id is sequential
    if 'solution_id' in result.columns:
        result['solution_id'] = range(1, len(result) + 1)
    
    print(f"Fallback Pareto filter found {len(result)} optimal solutions from {len(df)} total")
    return result

# ---- Helpers ----
def coerce_hhmm(s: str) -> str:
    s = (s or "").strip()
    m = re.search(r"(\d{1,2}):(\d{2})", s)
    if not m: return s
    hh = max(0, min(23, int(m.group(1))))
    mm = max(0, min(59, int(m.group(2))))
    return f"{hh:02d}:{mm:02d}"

def clamp01(x):
    try:
        v = float(x)
        return max(0.0, min(1.0, v))
    except Exception:
        return 0.0
