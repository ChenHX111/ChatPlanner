#!/usr/bin/env python3
#/mnt/TPC_LLMAgent/main_caller.py
"""
Main Caller for MC-RAPTOR Journey Planning
==========================================

This script serves as the main orchestrator for the MC-RAPTOR multi-criteria journey planning system.
It processes structured input with start/end stops, arrival time, and preference scores to determine
which specific MC-RAPTOR algorithm variant to execute.

Input Format:
{
  "start_stop": "Hotel",
  "end_stop": "Restaurant",
  "requested_arrival_time": "11:15",
  "scores": {
    "accessibility": 0.44,
    "crowdedness": 0.38,
    "safety": 0.58,
    "sightseeing": 0.65
  }
}

The system filters preferences with scores > 0.5, ranks them, selects the top 2,
and executes the appropriate MC-RAPTOR variant.
"""

import json
import sys
import os
import importlib.util
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
import tempfile
import uuid
import pickle
from difflib import SequenceMatcher
from collections import Counter
import contextlib
import io


class CompletePrintSuppressor:
    """
    Comprehensive print suppression context manager.
    Suppresses all print output including stdout, stderr, and built-in print function.
    """

    def __init__(self):
        self.original_stdout = None
        self.original_stderr = None
        self.original_print = None
        self.devnull = None

    def __enter__(self):
        # Save original streams and print function
        self.original_stdout = sys.stdout
        self.original_stderr = sys.stderr

        # Redirect to StringIO (devnull alternative that's more reliable)
        self.devnull = io.StringIO()
        sys.stdout = self.devnull
        sys.stderr = self.devnull

        # Also monkey-patch the built-in print function as a backup
        import builtins
        self.original_print = builtins.print
        builtins.print = lambda *args, **kwargs: None

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # Restore original streams and print function
        sys.stdout = self.original_stdout
        sys.stderr = self.original_stderr

        import builtins
        builtins.print = self.original_print

        # Clean up
        if self.devnull:
            self.devnull.close()


class MCRAPTORCaller:
    """Main caller class that orchestrates MC-RAPTOR execution based on preferences."""

    def __init__(self,
                 mcr_scripts_dir: str = "/mnt/TPC_LLMAgent/scripts/MCR_by_Objs",
                 stops_info_path: str = "/mnt/TPC_LLMAgent/data/London_Stops_Info.pkl",
                 verbose: bool = False):
        """
        Initialize the MC-RAPTOR caller.

        Args:
            mcr_scripts_dir: Directory containing the MC-RAPTOR .py scripts
            stops_info_path: Path to London_Stops_Info.pkl file for fuzzy matching
            verbose: If True, show all print statements from MC-RAPTOR scripts; if False, suppress them
        """
        self.mcr_scripts_dir = Path(mcr_scripts_dir)
        self.preference_threshold = 0.5
        self.verbose = verbose

        # Load London stops information for fuzzy matching
        self.stops_info_path = Path(stops_info_path)
        self.london_stops_df = None
        self._load_stops_info()

        # Mapping of preference combinations to script files
        self.preference_to_script = {
            (): "MC_R_Raw.py",  # No preferences above threshold
            ("accessibility",): "MC_R_Accessibility.py",
            ("crowdedness",): "MC_R_Crowdedness.py",
            ("safety",): "MC_R_Safety.py",
            ("sightseeing",): "MC_R_Sightseeing.py",
            ("accessibility", "crowdedness"): "MC_R_Crowding_Accessibility.py",
            ("accessibility", "safety"): "MC_R_Safety_Accessibility.py",
            ("accessibility", "sightseeing"): "MC_R_Sightseeing_Accessibility.py",
            ("crowdedness", "safety"): "MC_R_Crowding_Safety.py",
            ("crowdedness", "sightseeing"): "MC_R_Crowding_Sightseeing.py",
            ("safety", "sightseeing"): "MC_R_Safety_Sightseeing.py"
        }

        # Mapping of preferences to their parameter names in run_mc_raptor functions
        self.preference_params = {
            "accessibility": "min_accessibility",
            "crowdedness": "max_crowdedness",
            "safety": "min_safety",
            "sightseeing": "min_sightseeing"
        }

        # Mapping of script files to their run_mc_raptor function names
        self.script_to_function = {
            "MC_R_Raw.py": "run_mc_raptor_raw",
            "MC_R_Accessibility.py": "run_mc_raptor_accessibility",
            "MC_R_Crowdedness.py": "run_mc_raptor_crowdedness",
            "MC_R_Safety.py": "run_mc_raptor_safety",
            "MC_R_Sightseeing.py": "run_mc_raptor_sightseeing",
            "MC_R_Crowding_Accessibility.py": "run_mc_raptor_crowdedness_accessibility",
            "MC_R_Safety_Accessibility.py": "run_mc_raptor_safety_accessibility",
            "MC_R_Sightseeing_Accessibility.py": "run_mc_raptor_sightseeing_accessibility",
            "MC_R_Crowding_Safety.py": "run_mc_raptor_crowdedness_safety",
            "MC_R_Crowding_Sightseeing.py": "run_mc_raptor_crowdedness_sightseeing",
            "MC_R_Safety_Sightseeing.py": "run_mc_raptor_safety_sightseeing"
        }

    def _print(self, *args, **kwargs):
        """Print only if verbose mode is enabled."""
        if self.verbose:
            print(*args, **kwargs)

    def _load_stops_info(self):
        """Load London stops information for fuzzy matching."""
        try:
            if self.stops_info_path.exists():
                self.london_stops_df = pd.read_pickle(self.stops_info_path)
                self._print(f"Loaded {len(self.london_stops_df)} stops from {self.stops_info_path}")
            else:
                self._print(f"Warning: Stops info file not found at {self.stops_info_path}")
                self.london_stops_df = None
        except Exception as e:
            self._print(f"Error loading stops info: {e}")
            self.london_stops_df = None
    
    def _geocode_to_latlon(self, query: str, timeout: int = 5):
        """
        Geocode a free-text query to (lat, lon). Returns None if geocoding fails.
        """
        try:
            from geopy.geocoders import Nominatim
            geolocator = Nominatim(user_agent="cyril_london_transport_analyzer_v1", timeout=timeout)
            # Prefer GB; you can also add a London viewbox to constrain results.
            loc = geolocator.geocode(query, addressdetails=False, country_codes="gb")
            if loc is not None:
                return (float(loc.latitude), float(loc.longitude))
        except Exception as e:
            self._print(f"Geocode error for '{query}': {e}")
        return None


    def _find_closest_row_with_stop_name(self, target_row) -> Optional[str]:
        """
        Find the closest row with non-empty stop_name based on longitude and latitude coordinates.
        Only returns a match if the closest row is within 500 meters.

        Args:
            target_row: Row with empty stop_name but valid stop_lon and stop_lat

        Returns:
            stop_name from the closest row, or None if no suitable row found within 500m
        """
        if self.london_stops_df is None:
            return None

        # Check if target row has valid coordinates
        if pd.isna(target_row['stop_lon']) or pd.isna(target_row['stop_lat']):
            self._print("Target row has invalid coordinates, cannot find closest match")
            return None

        target_lon = target_row['stop_lon']
        target_lat = target_row['stop_lat']

        # Filter rows with non-empty stop_name and valid coordinates
        valid_rows = self.london_stops_df[
            (self.london_stops_df['stop_name'].notna()) &
            (self.london_stops_df['stop_name'].str.strip() != '') &
            (self.london_stops_df['stop_lon'].notna()) &
            (self.london_stops_df['stop_lat'].notna())
        ].copy()

        if valid_rows.empty:
            self._print("No valid rows with stop_name found for coordinate matching")
            return None

        # Calculate distance in meters using Haversine formula (more accurate for geographic coordinates)
        import math

        def haversine_distance(lat1, lon1, lat2, lon2):
            """Calculate the great circle distance between two points on Earth in meters"""
            # Convert latitude and longitude from degrees to radians
            lat1_rad = math.radians(lat1)
            lon1_rad = math.radians(lon1)
            lat2_rad = math.radians(lat2)
            lon2_rad = math.radians(lon2)

            # Haversine formula
            dlat = lat2_rad - lat1_rad
            dlon = lon2_rad - lon1_rad
            a = math.sin(dlat/2)**2 + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon/2)**2
            c = 2 * math.asin(math.sqrt(a))

            # Radius of Earth in meters
            earth_radius_m = 6371000
            distance_m = earth_radius_m * c
            return distance_m

        # Calculate distance in meters for all valid rows
        valid_rows['distance_m'] = valid_rows.apply(
            lambda row: haversine_distance(target_lat, target_lon, row['stop_lat'], row['stop_lon']),
            axis=1
        )

        # Find the closest row
        closest_row = valid_rows.loc[valid_rows['distance_m'].idxmin()]
        closest_stop_name = closest_row['stop_name']
        distance_m = closest_row['distance_m']

        # Only return match if within 1000 meters
        if distance_m <= 1000:
            self._print(f"Found closest row with stop_name: '{closest_stop_name}' (distance: {distance_m:.1f}m)")
            return closest_stop_name
        else:
            self._print(f"Closest row is {distance_m:.1f}m away (> 500m limit), no valid coordinate match found")
            return None
    
    def _find_closest_stopname_by_coord(self, lat: float, lon: float, max_distance_m: int = 1000):
        """
        Given a coordinate, return the nearest non-empty stop_name within max_distance_m, else None.
        """
        if self.london_stops_df is None:
            return None

        valid_rows = self.london_stops_df[
            (self.london_stops_df['stop_name'].notna()) &
            (self.london_stops_df['stop_name'].str.strip() != '') &
            (self.london_stops_df['stop_lon'].notna()) &
            (self.london_stops_df['stop_lat'].notna())
        ].copy()

        if valid_rows.empty:
            self._print("No valid rows with stop_name found for coordinate matching")
            return None

        import math
        def haversine_distance(lat1, lon1, lat2, lon2):
            lat1_rad, lon1_rad = math.radians(lat1), math.radians(lon1)
            lat2_rad, lon2_rad = math.radians(lat2), math.radians(lon2)
            dlat = lat2_rad - lat1_rad
            dlon = lon2_rad - lon1_rad
            a = math.sin(dlat/2)**2 + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon/2)**2
            c = 2 * math.asin(math.sqrt(a))
            return 6371000 * c  # meters

        valid_rows['distance_m'] = valid_rows.apply(
            lambda r: haversine_distance(lat, lon, r['stop_lat'], r['stop_lon']),
            axis=1
        )

        closest_row = valid_rows.loc[valid_rows['distance_m'].idxmin()]
        closest_stop_name = closest_row['stop_name']
        distance_m = float(closest_row['distance_m'])

        if distance_m <= max_distance_m:
            self._print(f"Geocode-nearest: '{closest_stop_name}' at {distance_m:.1f}m")
            return closest_stop_name
        else:
            self._print(f"Geocode-nearest is {distance_m:.1f}m away (> {max_distance_m}m), rejecting")
            return None

    def _geocode_last_resort(self, query: str):
        """
        Last-resort: geocode the query and snap to nearest known stop within 1000m.
        Returns a stop_name if found, else the original query.
        """
        coords = self._geocode_to_latlon(query)
        if coords:
            lat, lon = coords
            snapped = self._find_closest_stopname_by_coord(lat, lon, max_distance_m=1000)
            if snapped:
                self._print(f"Fuzzy matching '{query}': geocode fallback -> '{snapped}'")
                return snapped
        # Couldn’t geocode or no nearby stop
        return query

    def _fuzzy_match_stop(self, stop_name: str) -> Optional[str]:
        """
        Fuzzy match a stop name against London stops database (optimized version).

        Args:
            stop_name: The stop name to match

        Returns:
            Best matching stop_name from the database, or None if no good match
        """
        if self.london_stops_df is None:
            self._print("Warning: London stops data not loaded, cannot perform fuzzy matching")
            return stop_name

        stop_name_clean = stop_name.strip().lower()

        # First try exact match (case insensitive)
        exact_matches = self.london_stops_df[
            self.london_stops_df['stop_name_noID'].str.lower() == stop_name_clean
        ]
        if not exact_matches.empty:
            matched_row = exact_matches.iloc[0]
            result_name = matched_row['stop_name']

            # Check if stop_name is empty or null
            if pd.isna(result_name) or str(result_name).strip() == '':
                self._print(f"Exact match found but stop_name is empty, searching for closest match by coordinates")
                closest_stop_name = self._find_closest_row_with_stop_name(matched_row)
                if closest_stop_name:
                    self._print(f"Fuzzy matching '{stop_name}': exact match found with coordinate fallback -> '{closest_stop_name}'")
                    return closest_stop_name
                else:
                    self._print(f"No valid coordinate match found within 500m, returning original stop name")
                    return self._geocode_last_resort(stop_name)
            else:
                self._print(f"Fuzzy matching '{stop_name}': exact match found -> '{result_name}'")
                return result_name

        # Try partial string matching first (much faster)
        partial_matches = self.london_stops_df[
            self.london_stops_df['stop_name_noID'].str.lower().str.contains(stop_name_clean, case=False, na=False, regex=False)
        ]

        if not partial_matches.empty:
            # Use the first partial match if only one exists
            if len(partial_matches) == 1:
                matched_row = partial_matches.iloc[0]
                result_name = matched_row['stop_name']

                # Check if stop_name is empty or null
                if pd.isna(result_name) or str(result_name).strip() == '':
                    self._print(f"Partial match found but stop_name is empty, searching for closest match by coordinates")
                    closest_stop_name = self._find_closest_row_with_stop_name(matched_row)
                    if closest_stop_name:
                        self._print(f"Fuzzy matching '{stop_name}': partial match found with coordinate fallback -> '{closest_stop_name}'")
                        return closest_stop_name
                    else:
                        self._print(f"No valid coordinate match found within 500m, returning original stop name")
                        return self._geocode_last_resort(stop_name)
                else:
                    self._print(f"Fuzzy matching '{stop_name}': partial match found -> '{result_name}'")
                    return result_name

            # If multiple partial matches, use the shortest one (likely most specific)
            partial_matches = partial_matches.copy()  # Fix SettingWithCopyWarning
            partial_matches['name_length'] = partial_matches['stop_name_noID'].str.len()
            best_partial = partial_matches.loc[partial_matches['name_length'].idxmin()]
            result_name = best_partial['stop_name']

            # Check if stop_name is empty or null
            if pd.isna(result_name) or str(result_name).strip() == '':
                self._print(f"Best partial match found but stop_name is empty, searching for closest match by coordinates")
                closest_stop_name = self._find_closest_row_with_stop_name(best_partial)
                if closest_stop_name:
                    self._print(f"Fuzzy matching '{stop_name}': best partial match found with coordinate fallback -> '{closest_stop_name}'")
                    return closest_stop_name
                else:
                    self._print(f"No valid coordinate match found within 500m, returning original stop name")
                    return self._geocode_last_resort(stop_name)
            else:
                self._print(f"Fuzzy matching '{stop_name}': best partial match -> '{result_name}'")
                return result_name

        # If no partial matches, try fuzzy matching on a subset (top 1000 most common stops)
        # Sort by stop_count to get most frequently used stops first
        if 'stop_count' in self.london_stops_df.columns:
            top_stops = self.london_stops_df.nlargest(1000, 'stop_count')
        else:
            # Fallback: just take first 1000 stops
            top_stops = self.london_stops_df.head(1000)

        self._print(f"Fuzzy matching '{stop_name}': trying fuzzy match on top {len(top_stops)} stops...")

        # Calculate similarity scores for top stops only
        similarities = []
        for idx, row in top_stops.iterrows():
            stop_name_noid = str(row['stop_name_noID']).strip().lower()
            similarity = SequenceMatcher(None, stop_name_clean, stop_name_noid).ratio()
            similarities.append((idx, similarity, row['stop_int'], row['stop_name']))

        if not similarities:
            self._print(f"No fuzzy matches found for '{stop_name}', returning original")
            return self._geocode_last_resort(stop_name)

        # Find maximum similarity score
        max_similarity = max(sim[1] for sim in similarities)

        # Only accept matches with similarity > 0.6
        if max_similarity < 0.6:
            self._print(f"Best similarity {max_similarity:.3f} too low, returning original")
            return self._geocode_last_resort(stop_name)

        # Get all rows with maximum similarity (potential ties)
        best_matches = [(idx, sim, stop_int, stop_name_final)
                       for idx, sim, stop_int, stop_name_final in similarities
                       if sim == max_similarity]

        self._print(f"Fuzzy matching '{stop_name}': found {len(best_matches)} matches with similarity {max_similarity:.3f}")

        if len(best_matches) == 1:
            # Single best match
            idx, _, _, final_stop_name = best_matches[0]

            # Check if stop_name is empty or null
            if pd.isna(final_stop_name) or str(final_stop_name).strip() == '':
                matched_row = self.london_stops_df.loc[idx]
                self._print(f"Best fuzzy match found but stop_name is empty, searching for closest match by coordinates")
                closest_stop_name = self._find_closest_row_with_stop_name(matched_row)
                if closest_stop_name:
                    self._print(f"  -> Best match with coordinate fallback: '{closest_stop_name}'")
                    return closest_stop_name
                else:
                    self._print(f"No valid coordinate match found within 500m, returning original stop name")
                    return self._geocode_last_resort(stop_name)
            else:
                self._print(f"  -> Best match: '{final_stop_name}'")
                return final_stop_name

        # Handle ties by stop_int frequency
        stop_ints = [stop_int for _, _, stop_int, _ in best_matches]
        stop_int_counts = Counter(stop_ints)

        # Find the most frequent stop_int
        most_common_stop_int = stop_int_counts.most_common(1)[0][0]

        # Get all matches with the most common stop_int
        final_candidates = [(idx, sim, stop_int, stop_name_final)
                          for idx, sim, stop_int, stop_name_final in best_matches
                          if stop_int == most_common_stop_int]

        # Return the first match (tie-breaking by original order)
        idx, _, _, final_stop_name = final_candidates[0]

        # Check if stop_name is empty or null
        if pd.isna(final_stop_name) or str(final_stop_name).strip() == '':
            matched_row = self.london_stops_df.loc[idx]
            self._print(f"Tie-broken match found but stop_name is empty, searching for closest match by coordinates")
            closest_stop_name = self._find_closest_row_with_stop_name(matched_row)
            if closest_stop_name:
                self._print(f"  -> Tie-broken match with coordinate fallback: '{closest_stop_name}' (stop_int: {most_common_stop_int})")
                return closest_stop_name
            else:
                self._print(f"No valid coordinate match found within 500m, returning original stop name")
                return self._geocode_last_resort(stop_name)
        else:
            self._print(f"  -> Tie-broken match: '{final_stop_name}' (stop_int: {most_common_stop_int})")
            return final_stop_name

    def set_verbose(self, verbose: bool):
        """
        Set verbose mode for MC-RAPTOR execution.

        Args:
            verbose: If True, show all prints from MC-RAPTOR scripts; if False, suppress them
        """
        self.verbose = verbose
        self._print(f"Verbose mode {'enabled' if verbose else 'disabled'}")

    def convert_stop_names_to_ids_fuzzy(self, start_stop: str, end_stop: str, module) -> Tuple[str, str]:
        """
        Convert stop names to stop IDs using fuzzy matching first, then module lookup.

        Args:
            start_stop: Name of start stop
            end_stop: Name of end stop
            module: Loaded MC-RAPTOR module

        Returns:
            Tuple of (start_station_ID, end_station_ID)
        """
        try:
            # First, perform fuzzy matching to get better stop names
            fuzzy_start_stop = self._fuzzy_match_stop(start_stop)
            fuzzy_end_stop = self._fuzzy_match_stop(end_stop)

            self._print(f"Fuzzy matching results:")
            self._print(f"  Original start: '{start_stop}' -> Matched: '{fuzzy_start_stop}'")
            self._print(f"  Original end: '{end_stop}' -> Matched: '{fuzzy_end_stop}'")

            # Use the original convert function with fuzzy-matched names
            return self.convert_stop_names_to_ids(fuzzy_start_stop, fuzzy_end_stop, module)

        except Exception as e:
            self._print(f"Error in fuzzy matching: {e}")
            # Fallback to original method
            return self.convert_stop_names_to_ids(start_stop, end_stop, module)

    def filter_and_rank_preferences(self, scores: Dict[str, float]) -> List[str]:
        """
        Filter preferences with scores > threshold and return top 2 ranked by score.

        Args:
            scores: Dictionary of preference names to scores (0-1)

        Returns:
            List of top 2 preference names sorted alphabetically for consistent mapping
        """
        # Filter preferences above threshold
        valid_preferences = {
            pref: score for pref, score in scores.items()
            if score > self.preference_threshold
        }

        if not valid_preferences:
            return []

        # Sort by score (descending) and take top 2
        sorted_prefs = sorted(valid_preferences.items(), key=lambda x: x[1], reverse=True)
        top_preferences = [pref for pref, _ in sorted_prefs[:2]]

        # Sort alphabetically for consistent script mapping
        return sorted(top_preferences)

    def get_script_path(self, preferences: List[str]) -> Path:
        """
        Get the script path for the given preference combination.

        Args:
            preferences: List of preference names (max 2, sorted alphabetically)

        Returns:
            Path to the appropriate MC-RAPTOR script
        """
        pref_tuple = tuple(preferences)

        if pref_tuple not in self.preference_to_script:
            raise ValueError(f"No script available for preference combination: {preferences}")

        script_name = self.preference_to_script[pref_tuple]
        script_path = self.mcr_scripts_dir / script_name

        if not script_path.exists():
            raise FileNotFoundError(f"Script not found: {script_path}")

        return script_path

    def load_script_module(self, script_path: Path):
        """
        Dynamically load a Python script as a module.

        Args:
            script_path: Path to the Python script

        Returns:
            Loaded module object
        """
        module_name = f"mcraptor_{uuid.uuid4().hex}"
        spec = importlib.util.spec_from_file_location(module_name, script_path)
        module = importlib.util.module_from_spec(spec)

        # Add to sys.modules to make imports work
        sys.modules[module_name] = module
        spec.loader.exec_module(module)

        return module

    def convert_stop_names_to_ids(self, start_stop: str, end_stop: str, module) -> Tuple[str, str]:
        """
        Convert stop names to stop IDs using the stop mapping from the loaded module.

        Args:
            start_stop: Name of start stop
            end_stop: Name of end stop
            module: Loaded MC-RAPTOR module

        Returns:
            Tuple of (start_station_ID, end_station_ID)
        """
        try:
            # Access stop names and IDs from the module
            stop_names = module.stop_names
            stop_ids = module.stop_ids

            # Find matching stop indices
            start_indices = [i for i, name in enumerate(stop_names) if start_stop.lower() in name.lower()]
            end_indices = [i for i, name in enumerate(stop_names) if end_stop.lower() in name.lower()]

            if not start_indices:
                raise ValueError(f"Start stop '{start_stop}' not found in stop names")
            if not end_indices:
                raise ValueError(f"End stop '{end_stop}' not found in stop names")

            # Use first match for each
            start_station_ID = str(stop_ids[start_indices[0]])
            end_station_ID = str(stop_ids[end_indices[0]])

            return start_station_ID, end_station_ID

        except AttributeError as e:
            raise RuntimeError(f"Could not access stop data from module: {e}")

    def run_mc_raptor_and_parse_results(self, module, script_name: str, start_station_ID: str,
                                      end_station_ID: str, arrival_time: str, case_id: int) -> List[Dict]:
        """
        Run the appropriate MC-RAPTOR function and parse results into list of dictionaries.
        This follows the exact structure from the notebooks' run_single_test function.

        Args:
            module: Loaded MC-RAPTOR module
            script_name: Name of the script file (e.g., "MC_R_Raw.py")
            start_station_ID: Start station ID
            end_station_ID: End station ID
            arrival_time: Requested arrival time
            case_id: Case ID for this test

        Returns:
            List of dictionaries containing journey options (one row per complete journey)
        """
        import time
        import sys
        from io import StringIO

        try:
            start_time = time.time()

            # Get the function name for this script
            function_name = self.script_to_function.get(script_name)
            if not function_name:
                raise ValueError(f"No function mapping found for script: {script_name}")

            # Get the function from the module
            mc_raptor_function = getattr(module, function_name)
            self._print(f"Calling {function_name} with start={start_station_ID}, end={end_station_ID}, arrival={arrival_time}")

            # Call the MC-RAPTOR function - following notebook structure exactly
            bags_p_s, _ = mc_raptor_function(start_station_ID, end_station_ID, arrival_time)

            # Apply post-processing steps as in notebooks
            if hasattr(module, 'fix_alighting_stops'):
                fixed_bags_p_s = module.fix_alighting_stops(bags_p_s)
            else:
                fixed_bags_p_s = bags_p_s

            if hasattr(module, 'filter_dominated_solutions'):
                fixed_bags_p_s = module.filter_dominated_solutions(fixed_bags_p_s)

            run_time = time.time() - start_time

            # Capture journey output ONCE for all options (following successful pattern exactly)
            journey_output = StringIO()
            old_stdout = sys.stdout
            sys.stdout = journey_output

            # Call print_solutions directly (not as module method)
            if hasattr(module, 'print_solutions'):
                module.print_solutions(fixed_bags_p_s)
            elif 'print_solutions' in globals():
                print_solutions(fixed_bags_p_s)

            texts = []
            if hasattr(module, "export_solution_texts"):
                texts = module.export_solution_texts(fixed_bags_p_s)

            # sys.stdout = old_stdout
            # journey_text = journey_output.getvalue()

            # # DEBUG: Print the captured journey text
            # self._print(f"[DEBUG] Captured journey text length: {len(journey_text)}")
            # self._print(f"[DEBUG] Journey text first 500 chars: {journey_text[:500]}")
            # if len(journey_text) > 500:
            #     self._print(f"[DEBUG] Journey text last 200 chars: {journey_text[-200:]}")

            results = []

            # # Parse journey text using successful pattern exactly like notebook
            # options = journey_text.split('---------- OPTION')
            # self._print(f"[DEBUG] Split into {len(options)} parts")

            # Check if we have solutions in bags (regardless of text parsing success)
            if fixed_bags_p_s and len(fixed_bags_p_s) > 0 and len(fixed_bags_p_s[-1]) > 0:
                num_solutions = len(fixed_bags_p_s[-1])
                self._print(f"Found {num_solutions} solutions in final bag")

                # Process each solution directly from bags
                for i, label in enumerate(fixed_bags_p_s[-1], 1):
                    # Calculate averages from label totals (as in successful code)
                    if hasattr(label, 'total_stops_count') and label.total_stops_count > 0:
                        crowdedness_avg = getattr(label, 'total_crowdedness_sum', 0.0) / label.total_stops_count
                        safety_avg = getattr(label, 'total_safety_sum', 0.0) / label.total_stops_count
                        sightseeing_avg = getattr(label, 'total_sightseeing_sum', 0.0) / label.total_stops_count
                        accessibility_avg = getattr(label, 'total_accessibility_sum', 0.0) / label.total_stops_count
                    else:
                        crowdedness_avg = 0.0
                        safety_avg = 0.0
                        sightseeing_avg = 0.0
                        accessibility_avg = 0.0

                    # Extract stop indices and route info from label chain
                    stop_indices, route_segments = self._extract_label_chain_info(label)

                    # # Generate detailed journey text matching notebook format
                    # full_journey_text = self._generate_detailed_journey_text(
                    #     label, i, start_station_ID, end_station_ID, arrival_time
                    # )
                    # full_journey text (simple: take i-1 from texts if present)
                    full_journey = texts[i-1].strip() if i-1 < len(texts) else ""

                    # Create result dictionary with all 27 expected columns
                    result = {
                        'case_id': case_id,
                        'solution_id': i,
                        'start_station': start_station_ID,
                        'end_station': end_station_ID,
                        'start_station_ID': start_station_ID,
                        'end_station_ID': end_station_ID,
                        'requested_arrival_time': arrival_time,
                        'run_time_seconds': run_time,
                        'max_k': 0,  # Default value
                        'rounds_searched': 0,  # Default value
                        'found_solution': True,
                        'num_transfers': getattr(label, 'n_trips', 0),
                        'num_stop_ids': getattr(label, 'total_stops_count', 0),
                        'num_walks': 0,  # Calculate from route segments if needed
                        'final_segment_crowdedness': getattr(label, 'crowdedness', None),
                        'final_segment_safety': getattr(label, 'safety', None),
                        'final_segment_sightseeing': getattr(label, 'sightseeing', None),
                        'final_segment_accessibility': getattr(label, 'accessibility', None),
                        'total_stops_count': getattr(label, 'total_stops_count', 0),
                        'departure_time': getattr(label, 'tau_dep', None),
                        'crowdedness': crowdedness_avg,
                        'safety': safety_avg,
                        'sightseeing': sightseeing_avg,
                        'accessibility': accessibility_avg,
                        'full_journey': full_journey, # full_journey_text,
                        'stop_indices': stop_indices,
                        'route_segments': route_segments
                    }

                    results.append(result)

                self._print(f"Successfully generated {len(results)} journey options with detailed journey text")

            else:
                # No solution found - create single row with found_solution=False and all 27 columns
                result = {
                    'case_id': case_id,
                    'solution_id': 0,
                    'start_station': start_station_ID,
                    'end_station': end_station_ID,
                    'start_station_ID': start_station_ID,
                    'end_station_ID': end_station_ID,
                    'requested_arrival_time': arrival_time,
                    'run_time_seconds': run_time,
                    'max_k': 0,
                    'rounds_searched': 0,
                    'found_solution': False,
                    'num_transfers': 0,
                    'num_stop_ids': 0,
                    'num_walks': 0,
                    'final_segment_crowdedness': None,
                    'final_segment_safety': None,
                    'final_segment_sightseeing': None,
                    'final_segment_accessibility': None,
                    'total_stops_count': 0,
                    'departure_time': None,
                    'crowdedness': None,
                    'safety': None,
                    'sightseeing': None,
                    'accessibility': None,
                    'full_journey': '',
                    'stop_indices': [],
                    'route_segments': []
                }
                results.append(result)

            self._print(f"Parsed {len(results)} journey options from MC-RAPTOR results")
            return results

        except AttributeError as e:
            raise RuntimeError(f"Function '{function_name}' not found in module {script_name}: {e}")
        except Exception as e:
            raise RuntimeError(f"Error executing MC-RAPTOR function: {e}")

    def _extract_label_chain_info(self, label):
        """
        Extract stop indices and route information from a label chain.
        Follows the extract_stop_indices_from_label function from notebooks.
        """
        stop_indices = []
        route_info = []

        def trace_label(current_label):
            if current_label is None:
                return

            label_type = type(current_label).__name__

            if label_type == 'TargetLabel':
                stop_indices.append(getattr(current_label, 'stop', None))

            elif label_type == 'WalkLabel':
                stop_indices.append(getattr(current_label, 'stop', None))
                route_info.append({
                    'type': 'walk',
                    'is_walk': True,
                    'walking_duration': str(getattr(current_label, 'tau_walk', '')) if hasattr(current_label, 'tau_walk') else '',
                    'from_stop': getattr(current_label, 'stop', None)
                })
                if hasattr(current_label, 'next_label'):
                    trace_label(current_label.next_label)

            elif label_type == 'RouteLabel':
                stop_indices.append(getattr(current_label, 'stop', None))

                route_info.append({
                    'type': 'route',
                    'is_walk': False,
                    'route_id': getattr(current_label, 'r', None),
                    'trip_id': getattr(current_label, 't', None),
                    'offset_p_in': getattr(current_label, 'offset_p_in', None),
                    'offset_p_out': getattr(current_label, 'offset_p_out', None),
                    'boarding_stop_index': getattr(current_label, 'stop', None),
                    'alighting_stop_index': None,  # Could extract from route_stops if available
                    'is_timetable_walk': getattr(current_label, 'is_timetable_walk', False)
                })

                if hasattr(current_label, 'next_label'):
                    trace_label(current_label.next_label)

        trace_label(label)
        return stop_indices, route_info

    def _generate_detailed_journey_text(self, label, option_number, start_station_ID, end_station_ID, arrival_time):
        """Generate detailed journey text matching the notebook format exactly."""
        try:
            # Extract basic information
            departure_time = getattr(label, 'tau_dep', None)
            n_trips = getattr(label, 'n_trips', 0)
            total_stops_count = getattr(label, 'total_stops_count', 0)

            # Calculate averages
            if total_stops_count > 0:
                crowdedness_avg = getattr(label, 'total_crowdedness_sum', 0.0) / total_stops_count
                safety_avg = getattr(label, 'total_safety_sum', 0.0) / total_stops_count
                sightseeing_avg = getattr(label, 'total_sightseeing_sum', 0.0) / total_stops_count
                accessibility_avg = getattr(label, 'total_accessibility_sum', 0.0) / total_stops_count
            else:
                crowdedness_avg = safety_avg = sightseeing_avg = accessibility_avg = 0.0

            # Format departure time
            if departure_time:
                if hasattr(departure_time, 'strftime'):
                    dep_time_str = departure_time.strftime('%H:%M')
                else:
                    dep_time_str = str(departure_time)[-8:-3] if len(str(departure_time)) > 8 else str(departure_time)
            else:
                dep_time_str = "Unknown"

            # Start building the detailed journey text
            journey_lines = [
                f"{option_number} ----------",
                f"Departure stop:         {start_station_ID} (stop {start_station_ID})",
                f"Departure time:         {dep_time_str}",
                f"Number of trips used:   {n_trips}",
                f"Crowdedness level:     {crowdedness_avg*100:.2f}%",
                f"Safety level:          {safety_avg*100:.2f}% (tracked)",
                f"Sightseeing level:     {sightseeing_avg*100:.2f}% (tracked)",
                f"Accessibility level:   {accessibility_avg*100:.2f}% (tracked)",
                f"Total stops in journey: {total_stops_count}",
                f"Average crowdedness:   {getattr(label, 'total_crowdedness_sum', 0.0):.4f} / {total_stops_count} = {crowdedness_avg:.4f}",
                f"Average safety:        {getattr(label, 'total_safety_sum', 0.0):.4f} / {total_stops_count} = {safety_avg:.4f} (tracked)",
                f"Average sightseeing:   {getattr(label, 'total_sightseeing_sum', 0.0):.4f} / {total_stops_count} = {sightseeing_avg:.4f} (tracked)",
                f"Average accessibility: {getattr(label, 'total_accessibility_sum', 0.0):.4f} / {total_stops_count} = {accessibility_avg:.4f} (tracked)",
            ]

            # Add detailed journey segments (walks and routes)
            # This would require traversing the label chain, but for now add basic info
            current_label = label
            segment_count = 0

            while current_label and segment_count < 10:  # Limit to prevent infinite loops
                if hasattr(current_label, 'next_label') and current_label.next_label:
                    segment_count += 1
                    # Add basic segment info - this could be expanded to show detailed route/walk info
                    journey_lines.append(f"    Segment {segment_count}: {type(current_label).__name__}")
                    current_label = current_label.next_label
                else:
                    break

            # Add target information
            journey_lines.extend([
                f"Target stop:            {end_station_ID} (stop {end_station_ID})",
                f"Requested arrival time: {arrival_time}"
            ])

            return "\\n".join(journey_lines)

        except Exception as e:
            self._print(f"Error generating detailed journey text: {e}")
            return f"{option_number} ----------\\nError generating journey details"

    def _extract_journey_metrics_from_text(self, full_journey):
        """Extract metrics from journey text matching the notebook's extract_journey_metrics function."""
        import re

        metrics = {
            'num_route_ids': 0,
            'num_stop_ids': 0,
            'num_walks': 0,
            'requested_arrival_time': None,
            'final_segment_crowdedness': None,
            'final_segment_safety': None,
            'final_segment_sightseeing': None,
            'final_segment_accessibility': None,
            'max_k': 0,
            'rounds_searched': 0
        }

        # Find all parentheses content
        parentheses_contents = re.findall(r'\((.*?)\)', full_journey)

        # Count route IDs and stop IDs
        for content in parentheses_contents:
            if 'route id:' in content:
                metrics['num_route_ids'] += 1
            elif any(content.startswith(prefix) for prefix in ['490', '940']):
                metrics['num_stop_ids'] += 1

        # Count walks
        metrics['num_walks'] = len(re.findall(r'Walk \d+\.?\d* minutes', full_journey))

        # Extract requested arrival time
        arrival_time_match = re.search(r'Requested arrival time: (\d{2}:\d{2})', full_journey)
        if arrival_time_match:
            metrics['requested_arrival_time'] = arrival_time_match.group(1)

        # Extract segment levels (excluding walking segments)
        crowdedness_levels = re.findall(r'Crowdedness level: (\d+\.?\d*)%(?!\s*\(walking\))', full_journey)
        if crowdedness_levels:
            metrics['final_segment_crowdedness'] = float(crowdedness_levels[-1]) / 100

        safety_levels = re.findall(r'Safety level: (\d+\.?\d*)%(?!\s*\(walking\))', full_journey)
        if safety_levels:
            metrics['final_segment_safety'] = float(safety_levels[-1]) / 100

        sightseeing_levels = re.findall(r'Sightseeing level: (\d+\.?\d*)%(?!\s*\(walking\))', full_journey)
        if sightseeing_levels:
            metrics['final_segment_sightseeing'] = float(sightseeing_levels[-1]) / 100

        accessibility_levels = re.findall(r'Accessibility level: (\d+\.?\d*)%(?!\s*\(walking\))', full_journey)
        if accessibility_levels:
            metrics['final_segment_accessibility'] = float(accessibility_levels[-1]) / 100

        return metrics

    def execute_journey_planning(self,
                                input_data: Dict[str, Any],
                                case_id: int = 1) -> Tuple[pd.DataFrame, List[str]]:
        """
        Execute the complete journey planning process.

        Args:
            input_data: Structured input with start_stop, end_stop, requested_arrival_time, scores
            case_id: Unique identifier for this test case

        Returns:
            Tuple of (DataFrame with journey planning results, List of considered preferences)
        """
        try:
            # Extract input data
            start_stop = input_data["start_stop"]
            end_stop = input_data["end_stop"]
            arrival_time = input_data["requested_arrival_time"]
            scores = input_data["scores"]

            self._print(f"Processing journey from '{start_stop}' to '{end_stop}' at {arrival_time}")
            self._print(f"Preference scores: {scores}")

            # Filter and rank preferences
            top_preferences = self.filter_and_rank_preferences(scores)
            self._print(f"Top preferences (>{self.preference_threshold}): {top_preferences}")

            # Get appropriate script
            script_path = self.get_script_path(top_preferences)
            self._print(f"Selected script: {script_path.name}")

            # Load the script module
            self._print("Loading MC-RAPTOR module...")
            module = self.load_script_module(script_path)

            # Convert stop names to IDs with fuzzy matching
            self._print("Converting stop names to IDs with fuzzy matching...")
            start_station_ID, end_station_ID = self.convert_stop_names_to_ids_fuzzy(
                start_stop, end_stop, module
            )
            self._print(f"Start station ID: {start_station_ID}")
            self._print(f"End station ID: {end_station_ID}")

            # Execute MC-RAPTOR function and parse results
            self._print("Executing journey planning...")

            if self.verbose:
                # Verbose mode: show all prints from MC-RAPTOR scripts
                results = self.run_mc_raptor_and_parse_results(
                    module=module,
                    script_name=script_path.name,
                    start_station_ID=start_station_ID,
                    end_station_ID=end_station_ID,
                    arrival_time=arrival_time,
                    case_id=case_id
                )
            else:
                # Quiet mode: suppress ALL prints from MC-RAPTOR scripts
                with CompletePrintSuppressor():
                    results = self.run_mc_raptor_and_parse_results(
                        module=module,
                        script_name=script_path.name,
                        start_station_ID=start_station_ID,
                        end_station_ID=end_station_ID,
                        arrival_time=arrival_time,
                        case_id=case_id
                    )

            if results:
                df = pd.DataFrame(results)
                self._print(f"Journey planning completed. Found {len(results)} solution(s).")
                return df, top_preferences
            else:
                self._print("No solutions found.")
                return pd.DataFrame(), top_preferences

        except Exception as e:
            self._print(f"Error in journey planning: {e}")
            import traceback
            traceback.print_exc()
            return pd.DataFrame(), []


def process_structured_input(input_json: str, verbose: bool = False) -> Tuple[pd.DataFrame, List[str]]:
    """
    Process structured JSON input and return journey planning results.

    Args:
        input_json: JSON string with journey planning parameters
        verbose: If True, show all prints from MC-RAPTOR scripts; if False, suppress them

    Returns:
        Tuple of (DataFrame with journey planning results, List of considered preferences)
    """
    try:
        # Parse input JSON
        input_data = json.loads(input_json)

        # Validate required fields
        required_fields = ["start_stop", "end_stop", "requested_arrival_time", "scores"]
        for field in required_fields:
            if field not in input_data:
                raise ValueError(f"Missing required field: {field}")

        # Create caller and execute
        caller = MCRAPTORCaller(verbose=verbose)
        results_df, preference_list = caller.execute_journey_planning(input_data)

        return results_df, preference_list

    except json.JSONDecodeError as e:
        print(f"Invalid JSON input: {e}")
        return pd.DataFrame(), []
    except Exception as e:
        print(f"Error processing input: {e}")
        return pd.DataFrame(), []


def main():
    """Main entry point for command-line usage."""
    import argparse

    parser = argparse.ArgumentParser(description="MC-RAPTOR Journey Planning System")
    parser.add_argument("input_json", help="JSON string with journey planning parameters")
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Show all print statements from MC-RAPTOR scripts (default: quiet mode)")

    # Handle the case where no arguments are provided
    if len(sys.argv) == 1:
        print("Usage: python main_caller.py '<json_input>' [--verbose]")
        print("\nExample:")
        example_input = {
            "start_stop": "Hotel",
            "end_stop": "Restaurant",
            "requested_arrival_time": "11:15",
            "scores": {
                "accessibility": 0.44,
                "crowdedness": 0.38,
                "safety": 0.58,
                "sightseeing": 0.65
            }
        }
        print(f"python main_caller.py '{json.dumps(example_input)}'")
        print(f"python main_caller.py '{json.dumps(example_input)}' --verbose")
        return

    args = parser.parse_args()

    print(f"MC-RAPTOR Journey Planning - {'Verbose' if args.verbose else 'Quiet'} Mode")
    print("-" * 60)

    results_df, preference_list = process_structured_input(args.input_json, verbose=args.verbose)

    print(f"\nConsidered preferences: {preference_list if preference_list else 'None (using raw algorithm)'}")

    if not results_df.empty:
        print("\n" + "="*60)
        print("JOURNEY PLANNING RESULTS")
        print("="*60)
        print(results_df.to_string(index=False))

        # Save results to CSV and PKL
        timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
        output_csv = f"journey_results_{timestamp}.csv"
        output_pkl = f"journey_results_{timestamp}.pkl"
        preference_pkl = f"preferences_{timestamp}.pkl"

        results_df.to_csv(output_csv, index=False)
        results_df.to_pickle(output_pkl)

        import pickle
        with open(preference_pkl, 'wb') as f:
            pickle.dump(preference_list, f)

        print(f"\nResults saved to:")
        print(f"  CSV: {output_csv}")
        print(f"  PKL: {output_pkl}")
        print(f"  Preferences: {preference_pkl}")
    else:
        print("\nNo results to display.")


if __name__ == "__main__":
    main()