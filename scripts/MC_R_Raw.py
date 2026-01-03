import numpy as np
import os
import pickle

def pkload(file_path):
    if os.path.exists(file_path):
        try:
            with open(file_path, "rb") as file:
                obj = pickle.load(file)
        except (pickle.UnpicklingError, EOFError, FileNotFoundError):
            print("Invalid pickle file. The file may be corrupted.")
        else:
            print("Pickle file is valid.")
    else:
        print("Pickle file does not exist.")
    return obj
def generate_stop_crowdedness(stops_count, mean=0.5, std=0.2):
    """
    Generate crowdedness levels for stops using normal distribution
    Parameters:
    - stops_count: number of stops
    - mean: mean crowdedness level (default 0.5 representing 50% capacity)
    - std: standard deviation (default 0.2)
    Returns: Array of crowdedness levels between 0 and 1
    """
    crowdedness = np.random.normal(mean, std, stops_count)
    # Clip values to be between 0 and 1
    crowdedness = np.clip(crowdedness, 0, 1)
    return crowdedness
import pandas as pd
stops_crowdedness_df = pd.read_pickle('D:/Oxford/Extra/Transportation/TPC/MCRaptor_Data/stops_crowdedness_df_fixed.pkl')
stop_crowdedness = stops_crowdedness_df.sort_index()['crowdedness'].to_numpy()
import pandas as pd
stops_safety_df = pd.read_pickle('D:/Oxford/Extra/Transportation/TPC/MCRaptor_Data/stops_safety_df.pkl')
stop_safety = stops_safety_df.sort_index()['safety'].to_numpy()
import pandas as pd
stops_sightseeing_df = pd.read_pickle('D:/Oxford/Extra/Transportation/TPC/MCRaptor_Data/stops_sightseeing_df.pkl')
stop_sightseeing = stops_sightseeing_df.sort_index()['sightseeing'].to_numpy()
import pandas as pd
stops_accessibility_df = pd.read_pickle('D:/Oxford/Extra/Transportation/TPC/MCRaptor_Data/stops_accessibility_df.pkl')
stop_accessibility = stops_accessibility_df.sort_index()['accessibility'].to_numpy()
routes = pkload("D:/Oxford/Extra/Transportation/MCARRAY/routes_array_cyril.pkl").astype(np.uint32)
print(routes.shape)
routes

routeStops = pkload("D:/Oxford/Extra/Transportation/MCARRAY/route_stops_array_cyril.pkl").astype(np.uint16)
print(routeStops.shape)
print(routeStops.max())
routeStops

stopTimes = pkload("D:/Oxford/Extra/Transportation/MCARRAY/stop_times_array_cyril.pkl")
print(stopTimes.shape)
stopTimes

print(np.isnat(stopTimes[0]))

stopRoutes = pkload("D:/Oxford/Extra/Transportation/MCARRAY/stop_routes_array_cyril.pkl").flatten().astype(np.uint32)
print(stopRoutes.shape)
stopRoutes

transfers = pkload("D:/Oxford/Extra/Transportation/MCARRAY/transfer_array_cyril_NewWalk.pkl").astype(np.uint16)
print(transfers.shape)
transfers

stops = pkload("D:/Oxford/Extra/Transportation/MCARRAY/stops_array_cyril_NewWalk.pkl")
stopRoutes = pkload("D:/Oxford/Extra/Transportation/MCARRAY/stop_routes_array_cyril.pkl")
print(np.isnan(stops.astype(np.float64)).sum(axis=0))
print(np.equal(stops, None).sum(axis=0))
print(stops.shape)
# stops = stops[:,[0,0,1,1]]
# # Make column 1 contain the start_index of the next stop in stopRoutes
# stops[:-1,1] = stops[1:,0]
# stops[-1, 1] = stopRoutes.shape[0]
# # Deal with NaN's in column 2 (for stops with 0 foot transfers within 500m)
# if np.isnan(stops[-1,2]).item():
#     stops[-1,2] = transfers.shape[0]
# for i in np.isnan(stops[:-1,2].astype(np.float64)).nonzero()[0][::-1]:
#     stops[i,2] = stops[i+1,2]
# print(np.isnan(stops.astype(np.float64)).sum(axis=0))
# # Make column 3 contain the start_index of the next stop in stopRoutes
# stops[:-1,3] = stops[1:,2]
# stops[-1, 3] = transfers.shape[0]
# # Convert to int
# stops = stops.astype(np.uint32)
# stops
import pandas as pd
p = 0
routes_serving_p = stopRoutes[stops[p][0]:stops[p][1]]
print("routes serving stop 0:", routes_serving_p)
for r in routes_serving_p:
    print("stops of route {}:".format(r), routeStops[routes[r][2]:routes[r][2]+routes[r][1]])
for pPrime, walking_seconds in transfers[stops[p][2]:stops[p][3]]:
    print("stop {} can be reached from stop {} by walking for {} seconds.".format(p, pPrime, walking_seconds))

# Load and process stop times data
stop_times_df = pd.read_pickle("D:/Oxford/Extra/Transportation/MCARRAY/stop_times_df_cyril.pkl")
stop_times_df = stop_times_df[['route_id', 'stop_id_general', 'stop_name', 'trip_headsign', 'route_int', 'stop_int', 'route_desc']]
stop_times_df.head()

# Process stop IDs and names
stop_ids_names = stop_times_df[['stop_id_general', 'stop_int', 'stop_name']].drop_duplicates()
assert np.all(stop_ids_names == stop_ids_names.drop_duplicates(subset='stop_int'))
assert np.all(stop_ids_names == stop_ids_names.drop_duplicates(subset='stop_id_general'))
assert np.all(stop_ids_names == stop_ids_names.drop_duplicates(subset='stop_name'))
stop_ids_names = stop_ids_names.sort_values(by='stop_int')
stop_ids = stop_ids_names['stop_id_general'].to_numpy()
stop_names = stop_ids_names['stop_name'].to_numpy()
print(stop_ids, stop_names)
# (1) make sure your crowdedness DF is keyed by stop_id
df_crow = stops_crowdedness_df.set_index('stop_id')

# (2) reindex it to the exact sequence in stop_ids (which came from stop_ids_names)
#     this will reorder the rows (and insert NaN if any ID is missing)
aligned_crowdedness = (
    df_crow
    .reindex(stop_ids)                # stop_ids is your array of stop_id_general
    ['crowdedness']                   # pick the crowdedness column
    .to_numpy()                       # back to a NumPy array
)

print(aligned_crowdedness.shape)      # should == stop_names.shape
stop_crowdedness = aligned_crowdedness
# (1) make sure your safety DF is keyed by stop_id
df_safe = stops_safety_df.set_index('stop_id')

# (2) reindex it to the exact sequence in stop_ids (which came from stop_ids_names)
#     this will reorder the rows (and insert NaN if any ID is missing)
aligned_safety = (
    df_safe
    .reindex(stop_ids)                # stop_ids is your array of stop_id_general
    ['safety']                   # pick the safety column
    .to_numpy()                       # back to a NumPy array
)

print(aligned_safety.shape)      # should == stop_names.shape
stop_safety = aligned_safety
# (1) make sure your sightseeing DF is keyed by stop_id
df_sightseeing = stops_sightseeing_df.set_index('stop_id')

# (2) reindex it to the exact sequence in stop_ids (which came from stop_ids_names)
#     this will reorder the rows (and insert NaN if any ID is missing)
aligned_sightseeing = (
    df_sightseeing
    .reindex(stop_ids)                # stop_ids is your array of stop_id_general
    ['sightseeing']                   # pick the sightseeing column
    .to_numpy()                       # back to a NumPy array
)

print(aligned_sightseeing.shape)      # should == stop_names.shape
stop_sightseeing = aligned_sightseeing
# (1) make sure your accessibility DF is keyed by stop_id
df_accessibility = stops_accessibility_df.set_index('stop_id')

# (2) reindex it to the exact sequence in stop_ids (which came from stop_ids_names)
#     this will reorder the rows (and insert NaN if any ID is missing)
aligned_accessibility = (
    df_accessibility
    .reindex(stop_ids)                # stop_ids is your array of stop_id_general
    ['accessibility']                   # pick the accessibility column
    .to_numpy()                       # back to a NumPy array
)

print(aligned_accessibility.shape)      # should == stop_names.shape
stop_accessibility = aligned_accessibility
p = np.random.randint(stops.shape[0])
print(p, stop_ids[p], stop_names[p])
stop_times_df[stop_times_df['stop_int'] == p].head(2)

tau_change_platform = np.timedelta64(2, 'm')
np.datetime64('2025-06-12T15:30') - tau_change_platform
def gen_random_stop_id():
    """Generate a random stop_id to test the journey planner."""
    return str(stop_ids[np.random.randint(stops.shape[0])])+':0:5DE'


def stop_id_to_int(p_id):
    """
    Convert a stop_id_general to its corresponding stop_int value.
    
    Args:
        p_id: The stop_id_general to look up
        
    Returns:
        int: The corresponding stop_int value
    
    Raises:
        ValueError: If stop_id not found in stop_times_df
    """
    # Find matching rows in stop_times_df
    matching_stops = stop_times_df[stop_times_df['stop_id_general'] == p_id][['stop_id_general', 'stop_int']].drop_duplicates()
    
    if matching_stops.empty:
        raise ValueError(f"Stop ID {p_id} not found in stop_times_df")
    
    # Get the stop_int value
    stop_int = matching_stops.iloc[0]['stop_int']
    
    return stop_int

def get_stops(r):
    """Returns the stops of route r"""
    idx_first_stop = routes[r][2]
    return routeStops[idx_first_stop:idx_first_stop+routes[r][1]] # n_stops = routes[r][1]

def calc_stopTimes_idx(r, t, offset_p):
    """Returns the index of the entry in stopTimes
    corresponding to the offset_p-th stop of the t-th trip
    of route r.
    """
    return (routes[r][3]       # 1st trip of route
            + t * routes[r][1] # offset for the right trip
            + offset_p         # offset for the right stop
           )

def get_arrival_time(r, t, offset_p):
    """Returns 2000 (instead of 0) if t is None.
    Otherwise, returns the arrival time of the t-th trip of route r
    at the offset_p-th stop of route r.
    trips and stops of route r start at t=0, offset_p=0.
    """
    if t is None:
        return np.datetime64('2000-01-01T01:00')
    
    return stopTimes[calc_stopTimes_idx(r,t,offset_p)][0] # 0 for arrival time
def get_arrival_time(r, t, offset_p):
    """Returns 2000 (instead of 0) if t is None.
    Otherwise, returns the arrival time of the t-th trip of route r
    at the offset_p-th stop of route r.
    trips and stops of route r start at t=0, offset_p=0.
    """
    if t is None:
        return np.datetime64('2025-06-12T01:00')
    
    return stopTimes[calc_stopTimes_idx(r,t,offset_p)][0] # 0 for arrival time

def get_departure_time(r, t, offset_p):
    """Throws TypeError if t is None.
    Otherwise, returns the departure time of the t-th trip of route r
    at the offset_p-th stop of route r.
    trips and stops of route r start at t=0 & offset_p=0.
    """
    if t is None:
        raise TypeError("Requested departure time of None trip!")
    
    return stopTimes[calc_stopTimes_idx(r,t,offset_p)][1] # 1 for departure time

# This one isn't indexing related. Forgive us.
def time2str(t):
    """Prints the hour and minutes of np.datetime64 t."""
    return str(t.astype('datetime64[m]')).split('T')[1]

class InstantiationException(Exception):
    pass

def is_timetable_walk_route(r, t, offset_p):
    """
    Check if route r is a timetable walk route by examining route_id using exact trip and stop
    
    Args:
        r: route index in the routes array
        t: trip index (the actual trip being taken)
        offset_p: stop offset (the actual stop position in the route)
        
    Returns:
        bool: True if it's a timetable walk route, False if regular transport
    """
    try:
        # Get the EXACT stop_times entry for this specific route/trip/stop combination
        stopTimes_idx = calc_stopTimes_idx(r, t, offset_p)
        route_id = str(stop_times_df.iloc[stopTimes_idx]['route_id']).lower().strip()
        
        # Use exact suffix matching to identify walk routes
        is_walk = route_id.endswith('_walk')
        
        # Debug output for problematic routes (optional - remove if not needed)
        if '1DISy051540113' in route_id:
            print(f"🔍 Walk detection: route={r}, trip={t}, stop_offset={offset_p}")
            print(f"   stopTimes_idx={stopTimes_idx}")
            print(f"   route_id='{route_id}'")
            print(f"   is_walk={is_walk}")
        
        return is_walk
        
    except (IndexError, KeyError) as e:
        # If we can't determine, assume it's regular transport
        print(f"Warning: Could not determine walk status for route {r}, trip {t}, offset {offset_p}: {e}")
        return False
class BaseLabel:
    """An abstract base class for Labels. Do not instantiate."""
    indent = " "*4
    def __init__(self, stop, tau_dep, n_trips,
                 total_stops_count=0,
                 crowdedness=0.0, safety=0.0, sightseeing=0.0, accessibility=0.0,
                 total_crowdedness_sum=0.0, total_safety_sum=0.0, total_sightseeing_sum=0.0, total_accessibility_sum=0.0):
        self.stop = stop
        self.tau_dep = tau_dep
        self.crowdedness = crowdedness
        self.safety = safety  # Tracked but not optimized
        self.sightseeing = sightseeing  # Tracked but not optimized
        self.accessibility = accessibility  # Tracked but not optimized
        self.n_trips = n_trips
        # Add tracking for complete journey
        self.total_crowdedness_sum = total_crowdedness_sum
        self.total_safety_sum = total_safety_sum  # Tracked but not optimized
        self.total_sightseeing_sum = total_sightseeing_sum  # Tracked but not optimized
        self.total_accessibility_sum = total_accessibility_sum  # Tracked but not optimized
        self.total_stops_count = total_stops_count
    
    def dominates(self, other):
        """Returns True if self dominates other, else returns False."""
        if  self.tau_dep >= other.tau_dep \
        and self.n_trips <= other.n_trips:
            return True
        return False
    
    def stop2str(self):
        """Returns a printable str representing self.stop"""
        return "{stopN} (stop {stopI})".format(
                    stopN = stop_names[self.stop],
                    stopI = stop_ids[self.stop]
        )
        
    def print_journey(self):
        print("Departure stop:        ", self.stop2str())
        print("Departure time:        ", time2str(self.tau_dep))
        print("Number of trips used:  ", self.n_trips)
        print("Crowdedness level:     {:.2%}".format(self.crowdedness))
        print("Safety level:          {:.2%} (tracked)".format(self.safety))
        print("Sightseeing level:     {:.2%} (tracked)".format(self.sightseeing))
        print("Accessibility level:   {:.2%} (tracked)".format(self.accessibility))
        print("Total stops in journey:", self.total_stops_count)
        print("Average crowdedness:   {:.4f} / {} = {:.4f}".format(
            self.total_crowdedness_sum, self.total_stops_count, self.crowdedness))
        print("Average safety:        {:.4f} / {} = {:.4f} (tracked)".format(
            self.total_safety_sum, self.total_stops_count, self.safety))
        print("Average sightseeing:   {:.4f} / {} = {:.4f} (tracked)".format(
            self.total_sightseeing_sum, self.total_stops_count, self.sightseeing))
        print("Average accessibility: {:.4f} / {} = {:.4f} (tracked)".format(
            self.total_accessibility_sum, self.total_stops_count, self.accessibility))
        self.print_instructions()
    
    def to_str(self):
        s = "Departure at {0} from stop {1} (id: {2}, int: {3}).".format(
            self.tau_dep,
            stop_names[self.stop],
            stop_ids[self.stop],
            self.stop
        )
        return repr(type(self)) + s
    
    def pprint(self, indent=''):
        print(indent, self.to_str())
    
    def copy(self):
        raise InstantiationException("class BaseLabel should never be instantiated.")

class ImmutableLabel(BaseLabel):
    """Base class for immutable Labels"""
    def copy(self):
        return self

class TargetLabel(ImmutableLabel):
    """A special type of label reserved for the target stop."""
    def __init__(self, stop, tau_dep):
        # Target has no crowdedness, safety, sightseeing, or accessibility - journey ends here
        BaseLabel.__init__(self, stop, tau_dep, n_trips=0,
                          total_stops_count=0,
                          crowdedness=0, safety=0, sightseeing=0, accessibility=0,
                          total_crowdedness_sum=0.0, total_safety_sum=0.0, total_sightseeing_sum=0.0, total_accessibility_sum=0.0)
        
    def print_instructions(self):
        """Finish printing instructions for the journey."""
        print("Target stop:           ", self.stop2str())
        print("Requested arrival time:", time2str(self.tau_dep))

class WalkLabel(ImmutableLabel):
    """A special type of label for walking connections."""
    def __init__(self, stop, tau_walk, next_label):
        if isinstance(next_label, WalkLabel):
            raise ValueError("Cannot chain two consecutive WalkLabels!")
        tau_dep = next_label.tau_dep - tau_walk - tau_change_platform
        
        # Walking adds 1 stop with 0 crowdedness and stop's safety, sightseeing, accessibility
        total_crowdedness_sum = next_label.total_crowdedness_sum + 0.0  # Walking = 0 crowdedness
        total_safety_sum = next_label.total_safety_sum + stop_safety[stop]  # Walking uses stop safety
        total_sightseeing_sum = next_label.total_sightseeing_sum + stop_sightseeing[stop]  # Walking uses stop sightseeing
        total_accessibility_sum = next_label.total_accessibility_sum + stop_accessibility[stop]  # Walking uses stop accessibility
        total_stops_count = next_label.total_stops_count + 1  # Walking = 1 stop
        
        # Calculate final averages
        if total_stops_count > 0:
            final_crowdedness = total_crowdedness_sum / total_stops_count
            final_safety = total_safety_sum / total_stops_count
            final_sightseeing = total_sightseeing_sum / total_stops_count
            final_accessibility = total_accessibility_sum / total_stops_count
        else:
            final_crowdedness = 0.0
            final_safety = 0.0
            final_sightseeing = 0.0
            final_accessibility = 0.0
            
        BaseLabel.__init__(self, stop, tau_dep, crowdedness=final_crowdedness, 
                          safety=final_safety, n_trips=next_label.n_trips,
                          total_crowdedness_sum=total_crowdedness_sum,
                          total_safety_sum=total_safety_sum,
                          total_stops_count=total_stops_count,
                          sightseeing=final_sightseeing, accessibility=final_accessibility,
                          total_sightseeing_sum=total_sightseeing_sum,
                          total_accessibility_sum=total_accessibility_sum)
        self.tau_walk = tau_walk
        self.next_label = next_label
        
        print(f"WalkLabel: Added 1 stop with 0% crowdedness, safety: {stop_safety[stop]:.2%}, sightseeing: {stop_sightseeing[stop]:.2%}, accessibility: {stop_accessibility[stop]:.2%}")
        print(f"  Total crowdedness sum: {self.total_crowdedness_sum}")
        print(f"  Total safety sum: {self.total_safety_sum}")
        print(f"  Total sightseeing sum: {self.total_sightseeing_sum}")
        print(f"  Total accessibility sum: {self.total_accessibility_sum}")
        print(f"  Total stops count: {self.total_stops_count}")
        print(f"  Final average crowdedness: {self.crowdedness:.4f} ({self.crowdedness:.2%})")
        print(f"  Final average safety: {self.safety:.4f} ({self.safety:.2%})")
        print(f"  Final average sightseeing: {self.sightseeing:.4f} ({self.sightseeing:.2%})")
        print(f"  Final average accessibility: {self.accessibility:.4f} ({self.accessibility:.2%})")
        
    def print_instructions(self):
        print(self.indent + "Walk {:.1f} minutes from".format(
                self.tau_walk / np.timedelta64(1,'m')
                ),
              self.stop2str()
             )
        print(self.indent*2 + "to", self.next_label.stop2str())
        print(self.indent*2 + "Crowdedness level: 0% (walking)")
        print(self.indent*2 + "Safety level: {:.2%} (walking)".format(stop_safety[self.stop]))
        print(self.indent*2 + "Sightseeing level: {:.2%} (walking)".format(stop_sightseeing[self.stop]))
        print(self.indent*2 + "Accessibility level: {:.2%} (walking)".format(stop_accessibility[self.stop]))
        self.next_label.print_instructions()

class RouteLabel(BaseLabel):
    """A type of label for regular transports that counts ALL individual stops."""
    def __init__(self,
                 tau_dep,
                 r,
                 t,
                 offset_p,
                 next_label
                ):
        
        self.tau_dep = tau_dep
        self.r = r
        self.t = t
        self.offset_p_in = offset_p
        self.offset_p_out = offset_p  # Will be updated during post-processing
        self.next_label = next_label
        
        self.route_stops = get_stops(self.r)
        self.stop = self.route_stops[self.offset_p_in]
        
        # Check if this is a timetable walk route
        self.is_timetable_walk = is_timetable_walk_route(self.r, self.t, self.offset_p_in)

        # During construction, we don't know the actual alighting stop yet
        # So we temporarily calculate for just the boarding stop
        self._temp_calculate_initial()
        
        # Initialize BaseLabel with temporary values
        BaseLabel.__init__(self, self.stop, tau_dep, 
                          crowdedness=self.crowdedness, 
                          safety=self.safety,
                          n_trips=next_label.n_trips + 1,
                          total_crowdedness_sum=self.total_crowdedness_sum,
                          total_safety_sum=self.total_safety_sum,
                          total_stops_count=self.total_stops_count,
                          sightseeing=self.sightseeing,
                          accessibility=self.accessibility,
                          total_sightseeing_sum=self.total_sightseeing_sum,
                          total_accessibility_sum=self.total_accessibility_sum)
    
    def _temp_calculate_initial(self):
        """Temporary calculation for initial construction"""
        # For now, just count the boarding stop
        if self.is_timetable_walk:
            segment_crowdedness = 0.0
            segment_safety = stop_safety[self.stop]
            segment_sightseeing = stop_sightseeing[self.stop]
            segment_accessibility = stop_accessibility[self.stop]
        else:
            segment_crowdedness = stop_crowdedness[self.stop]
            segment_safety = stop_safety[self.stop]
            segment_sightseeing = stop_sightseeing[self.stop]
            segment_accessibility = stop_accessibility[self.stop]
        
        self.total_crowdedness_sum = self.next_label.total_crowdedness_sum + segment_crowdedness
        self.total_safety_sum = self.next_label.total_safety_sum + segment_safety
        self.total_sightseeing_sum = self.next_label.total_sightseeing_sum + segment_sightseeing
        self.total_accessibility_sum = self.next_label.total_accessibility_sum + segment_accessibility
        self.total_stops_count = self.next_label.total_stops_count + 1
        
        if self.total_stops_count > 0:
            self.crowdedness = self.total_crowdedness_sum / self.total_stops_count
            self.safety = self.total_safety_sum / self.total_stops_count
            self.sightseeing = self.total_sightseeing_sum / self.total_stops_count
            self.accessibility = self.total_accessibility_sum / self.total_stops_count
        else:
            self.crowdedness = 0.0
            self.safety = 0.0
            self.sightseeing = 0.0
            self.accessibility = 0.0
    
    def _calculate_full_segment_metrics(self):
        """Calculate crowdedness, safety, sightseeing, and accessibility for the FULL route segment"""
        segment_stops = self.route_stops[self.offset_p_in:self.offset_p_out+1]
        num_stops = len(segment_stops)

        if self.is_timetable_walk:
            segment_crowdedness_sum = 0.0
            segment_safety_sum = sum(stop_safety[stop] for stop in segment_stops)
            segment_sightseeing_sum = sum(stop_sightseeing[stop] for stop in segment_stops)
            segment_accessibility_sum = sum(stop_accessibility[stop] for stop in segment_stops)
        else:
            # Calculate for EACH individual stop
            segment_crowdedness_sum = sum(stop_crowdedness[stop] for stop in segment_stops)
            segment_safety_sum = sum(stop_safety[stop] for stop in segment_stops)
            segment_sightseeing_sum = sum(stop_sightseeing[stop] for stop in segment_stops)
            segment_accessibility_sum = sum(stop_accessibility[stop] for stop in segment_stops)
        
        # Update totals
        prev_sum_crowd = self.next_label.total_crowdedness_sum
        prev_sum_safety = self.next_label.total_safety_sum
        prev_sum_sightseeing = self.next_label.total_sightseeing_sum
        prev_sum_accessibility = self.next_label.total_accessibility_sum
        prev_count = self.next_label.total_stops_count
        
        self.total_crowdedness_sum = prev_sum_crowd + segment_crowdedness_sum
        self.total_safety_sum = prev_sum_safety + segment_safety_sum
        self.total_sightseeing_sum = prev_sum_sightseeing + segment_sightseeing_sum
        self.total_accessibility_sum = prev_sum_accessibility + segment_accessibility_sum
        self.total_stops_count = prev_count + num_stops
        
        # Recalculate final averages
        if self.total_stops_count > 0:
            self.crowdedness = self.total_crowdedness_sum / self.total_stops_count
            self.safety = self.total_safety_sum / self.total_stops_count
            self.sightseeing = self.total_sightseeing_sum / self.total_stops_count
            self.accessibility = self.total_accessibility_sum / self.total_stops_count
        else:
            self.crowdedness = 0.0
            self.safety = 0.0
            self.sightseeing = 0.0
            self.accessibility = 0.0
            
    def set_alighting_stop(self, alighting_offset):
        """Set the actual alighting stop and recalculate with ALL stops"""
        if alighting_offset != self.offset_p_out:
            print(f"\n{'='*40}")
            print(f"Setting alighting stop for route {self.r}")
            print(f"Updating from offset {self.offset_p_out} to {alighting_offset}")
            self.offset_p_out = alighting_offset
            self._calculate_full_segment_metrics()
            print(f"{'='*40}")
    
    def update_stop(self, stop):
        """Extend the route segment backwards (boarding earlier)"""
        self.stop = stop
        old_offset_p_in = self.offset_p_in
        self.offset_p_in = self.offset_p_in - 1
        
        # Sanity check:
        assert self.offset_p_in >= 0
        assert self.route_stops[self.offset_p_in] == stop
        self.tau_dep = get_departure_time(self.r, self.t, self.offset_p_in)
        
        # For now, just update temporary calculation
        # The full recalculation will happen in post-processing
        self._temp_calculate_initial()
        
    def print_instructions(self):
        stopTimes_idx = calc_stopTimes_idx(self.r, self.t, self.offset_p_in)
        
        print(self.indent + "At", self.stop2str())

        if self.is_timetable_walk:
            print(self.indent*2 + "Walk via timetable route",
                stop_times_df['route_desc'][stopTimes_idx])
            print(self.indent*2 + "starting at", time2str(self.tau_dep),
                "(route id: {})".format(stop_times_df['route_id'][stopTimes_idx]))
            print(self.indent*2 + "Crowdedness level: 0% (timetable walk)")
        else:
            print(self.indent*2 + "take the",
                stop_times_df['route_desc'][stopTimes_idx], "to",
                stop_times_df['trip_headsign'][stopTimes_idx])
            print(self.indent*2 + "leaving at", time2str(self.tau_dep),
                "(route id: {})".format(stop_times_df['route_id'][stopTimes_idx]))
            
            # Show detailed segment information
            segment_stops = self.route_stops[self.offset_p_in:self.offset_p_out+1]
            num_stops = len(segment_stops)
            
            if num_stops > 1:
                segment_crowd_levels = [stop_crowdedness[stop] for stop in segment_stops]
                segment_safety_levels = [stop_safety[stop] for stop in segment_stops]
                segment_sightseeing_levels = [stop_sightseeing[stop] for stop in segment_stops]
                segment_accessibility_levels = [stop_accessibility[stop] for stop in segment_stops]
                segment_crowd_avg = sum(segment_crowd_levels) / len(segment_crowd_levels)
                segment_safety_avg = sum(segment_safety_levels) / len(segment_safety_levels)
                segment_sightseeing_avg = sum(segment_sightseeing_levels) / len(segment_sightseeing_levels)
                segment_accessibility_avg = sum(segment_accessibility_levels) / len(segment_accessibility_levels)
                print(self.indent*2 + f"Traveling through {num_stops} stops")
                print(self.indent*2 + "Segment crowdedness: {:.2%} (avg of {} stops)".format(
                    segment_crowd_avg, num_stops))
                print(self.indent*2 + "Segment safety: {:.2%} (avg of {} stops)".format(
                    segment_safety_avg, num_stops))
                print(self.indent*2 + "Segment sightseeing: {:.2%} (avg of {} stops)".format(
                    segment_sightseeing_avg, num_stops))
                print(self.indent*2 + "Segment accessibility: {:.2%} (avg of {} stops)".format(
                    segment_accessibility_avg, num_stops))
            
            print(self.indent*2 + "Journey crowdedness: {:.2%} (complete trip average)".format(self.crowdedness))
            print(self.indent*2 + "Journey safety: {:.2%} (complete trip average, tracked)".format(self.safety))
            print(self.indent*2 + "Journey sightseeing: {:.2%} (complete trip average, tracked)".format(self.sightseeing))
            print(self.indent*2 + "Journey accessibility: {:.2%} (complete trip average, tracked)".format(self.accessibility))

        tau_arr = get_arrival_time(self.r, self.t, self.offset_p_out)
        alighting_stop = self.route_stops[self.offset_p_out]
        
        if self.is_timetable_walk:
            print(self.indent + f"Arrive at {stop_names[alighting_stop]} (stop {stop_ids[alighting_stop]})")
        else:
            print(self.indent + f"Get out at {stop_names[alighting_stop]} (stop {stop_ids[alighting_stop]})")

        print(self.indent*2 + "at", time2str(tau_arr)+".")
        self.next_label.print_instructions()
        
    def copy(self):
        l = RouteLabel(self.tau_dep, self.r, self.t, self.offset_p_in, self.next_label)
        l.offset_p_out = self.offset_p_out
        # Copy the current calculation state
        l.total_crowdedness_sum = self.total_crowdedness_sum
        l.total_safety_sum = self.total_safety_sum
        l.total_sightseeing_sum = self.total_sightseeing_sum
        l.total_accessibility_sum = self.total_accessibility_sum
        l.total_stops_count = self.total_stops_count
        l.crowdedness = self.crowdedness
        l.safety = self.safety
        l.sightseeing = self.sightseeing
        l.accessibility = self.accessibility
        return l

    
def fix_alighting_stops(bags_p_s):
    """
    Post-process the solutions to set correct alighting stops.
    This ensures we count ALL individual stops in each route segment.
    """
    print("\n" + "="*60)
    print("POST-PROCESSING: Fixing route segments to count ALL stops")
    print("="*60)
    
    def fix_label_chain(label, depth=0):
        """Recursively fix alighting stops in the label chain"""
        indent = "  " * depth
        
        if isinstance(label, TargetLabel):
            print(f"{indent}TargetLabel: {label.stop2str()}")
            return label
        
        elif isinstance(label, WalkLabel):
            print(f"{indent}WalkLabel: {label.stop2str()} -> next")
            # Fix the next label first
            fixed_next = fix_label_chain(label.next_label, depth + 1)
            # Recreate WalkLabel with fixed next label
            return WalkLabel(label.stop, label.tau_walk, fixed_next)
            
        elif isinstance(label, RouteLabel):
            print(f"{indent}RouteLabel: Route {label.r}")
            
            # First, fix the next label in the chain
            fixed_next = fix_label_chain(label.next_label, depth + 1)
            
            # Find where we actually get off this route
            next_stop = fixed_next.stop
            route_stops = label.route_stops
            
            # Find the correct alighting offset
            matching_indices = np.where(route_stops == next_stop)[0]
            
            if len(matching_indices) > 0:
                # Find the first valid alighting stop at or after our boarding stop
                valid_alighting = None
                for idx in matching_indices:
                    if idx >= label.offset_p_in:
                        valid_alighting = idx
                        break
                
                if valid_alighting is not None:
                    print(f"{indent}  [DEBUG] Boarding offset BEFORE fix: {label.offset_p_in}")
                    print(f"{indent}  [DEBUG] Alighting offset BEFORE fix: {label.offset_p_out}")
                    print(f"{indent}  [DEBUG] Setting alighting at offset {valid_alighting}")

                    print(f"{indent}  Setting alighting at offset {valid_alighting}")
                    # Create new RouteLabel with correct alighting
                    new_label = RouteLabel(label.tau_dep, label.r, label.t, 
                                         label.offset_p_in, fixed_next)
                    new_label.set_alighting_stop(valid_alighting)
                    return new_label
                else:
                    print(f"{indent}  WARNING: No valid alighting found after boarding")
            else:
                print(f"{indent}  WARNING: Next stop {next_stop} not found in route")
            
            # If we can't find proper alighting, return original with fixed next
            new_label = RouteLabel(label.tau_dep, label.r, label.t, 
                                 label.offset_p_in, fixed_next)
            new_label.offset_p_out = label.offset_p_out
            return new_label
        
        return label
    
    # Process all solutions
    fixed_bags = []
    total_solutions = 0
    
    for k, bag in enumerate(bags_p_s):
        fixed_bag = []
        if bag:  # If this bag has solutions
            print(f"\nProcessing solutions with {k} trips:")
            for i, label in enumerate(bag):
                print(f"\n  Fixing solution {i + 1}:")
                fixed_label = fix_label_chain(label, depth=2)
                fixed_bag.append(fixed_label)
                total_solutions += 1
                
                # Verify the fix
                print(f"\n  Solution {i + 1} after fixing:")
                print(f"    Total stops: {fixed_label.total_stops_count}")
                print(f"    Average crowdedness: {fixed_label.crowdedness:.2%}")
                print(f"    Average safety: {fixed_label.safety:.2%}")
                print(f"    Average sightseeing: {fixed_label.sightseeing:.2%}")
                print(f"    Average accessibility: {fixed_label.accessibility:.2%}")
        
        fixed_bags.append(fixed_bag)
    
    print(f"\n{'='*60}")
    print(f"Post-processing complete. Fixed {total_solutions} solutions.")
    print(f"{'='*60}\n")
    
    return fixed_bags 

def filter_dominated_solutions(fixed_bags):
    """Remove dominated solutions after post-processing with correct values"""
    if not fixed_bags or not fixed_bags[-1]:
        return fixed_bags
        
    solutions = fixed_bags[-1]
    print(f"\n{'='*60}")
    print(f"DOMINANCE FILTERING: Checking {len(solutions)} solutions")
    print(f"{'='*60}")
    
    non_dominated = []
    removed_count = 0
    
    for i, candidate in enumerate(solutions):
        is_dominated = False
        candidate_time = time2str(candidate.tau_dep)
        
        print(f"\nChecking Solution {i+1}:")
        print(f"  Time: {candidate_time}, Crowdedness: {candidate.crowdedness:.2%}, Trips: {candidate.n_trips}")
        
        for j, other in enumerate(solutions):
            if i != j and other.dominates(candidate):
                other_time = time2str(other.tau_dep)
                print(f"    -> DOMINATED by Solution {j+1}")
                print(f"      Other: {other_time}, {other.crowdedness:.2%}, {other.n_trips} trips")
                is_dominated = True
                break
        
        if not is_dominated:
            non_dominated.append(candidate)
            print(f"    -> NON-DOMINATED OK")
        else:
            removed_count += 1
            print(f"    -> REMOVED X")
    
    print(f"\n{'='*60}")
    print(f"FILTERING COMPLETE:")
    print(f"  Original: {len(solutions)} solutions")
    print(f"  Removed:  {removed_count} dominated solutions") 
    print(f"  Final:    {len(non_dominated)} non-dominated solutions")
    print(f"{'='*60}")
    
    # Replace with filtered solutions
    fixed_bags[-1] = non_dominated
    return fixed_bags


def debug_crowdedness_calculation(label):
    """Debug function to trace crowdedness calculation step by step"""
    print("\n" + "="*50)
    print("   METRICS CALCULATION DEBUG")
    print("="*50)
    
    def trace_label(current_label, depth=0):
        indent = "  " * depth
        label_type = type(current_label).__name__
        
        print(f"{indent}┌─ {label_type}")
        if hasattr(current_label, 'stop'):
            try:
                stop_name = stop_names[current_label.stop] if current_label.stop in stop_names else f"Stop {current_label.stop}"
                print(f"{indent}│  Stop: {stop_name}")
            except:
                print(f"{indent}│  Stop: {current_label.stop}")
        
        print(f"{indent}│  Crowdedness: {current_label.crowdedness:.4f} ({current_label.crowdedness:.2%})")
        print(f"{indent}│  Safety: {current_label.safety:.4f} ({current_label.safety:.2%})")
        print(f"{indent}│  Sightseeing: {current_label.sightseeing:.4f} ({current_label.sightseeing:.2%})")
        print(f"{indent}│  Accessibility: {current_label.accessibility:.4f} ({current_label.accessibility:.2%})")
        print(f"{indent}│  Total crowdedness sum: {current_label.total_crowdedness_sum:.4f}")
        print(f"{indent}│  Total safety sum: {current_label.total_safety_sum:.4f}")
        print(f"{indent}│  Total sightseeing sum: {current_label.total_sightseeing_sum:.4f}")
        print(f"{indent}│  Total accessibility sum: {current_label.total_accessibility_sum:.4f}")
        print(f"{indent}│  Total stops count: {current_label.total_stops_count}")
        
        # Show segment details for RouteLabel
        if isinstance(current_label, RouteLabel):
            segment_stops = current_label.route_stops[current_label.offset_p_in:current_label.offset_p_out+1]
            for s in segment_stops:
                print(f"{indent}│  [DEBUG STOP] {stop_names[s]} = crowd:{stop_crowdedness[s]:.4f}, safety:{stop_safety[s]:.4f}, sightseeing:{stop_sightseeing[s]:.4f}, accessibility:{stop_accessibility[s]:.4f}")
            print(f"{indent}│  Route segment: {len(segment_stops)} stops")
            if not current_label.is_timetable_walk:
                try:
                    route_crowd_levels = [stop_crowdedness[stop] for stop in segment_stops]
                    route_safety_levels = [stop_safety[stop] for stop in segment_stops]
                    route_sightseeing_levels = [stop_sightseeing[stop] for stop in segment_stops]
                    route_accessibility_levels = [stop_accessibility[stop] for stop in segment_stops]
                    segment_crowd_sum = sum(route_crowd_levels)
                    segment_safety_sum = sum(route_safety_levels)
                    segment_sightseeing_sum = sum(route_sightseeing_levels)
                    segment_accessibility_sum = sum(route_accessibility_levels)
                    print(f"{indent}│  Segment contribution: crowd:{segment_crowd_sum:.4f}, safety:{segment_safety_sum:.4f}, sightseeing:{segment_sightseeing_sum:.4f}, accessibility:{segment_accessibility_sum:.4f}")
                except:
                    print(f"{indent}│  Segment contribution: (unable to calculate)")
        
        if hasattr(current_label, 'next_label') and current_label.next_label:
            print(f"{indent}│")
            trace_label(current_label.next_label, depth + 1)
        else:
            print(f"{indent}└─ (End of journey)")
        
    trace_label(label)
    
    # Final verification
    print("\n" + "-"*30)
    print("VERIFICATION:")
    if label.total_stops_count > 0:
        calculated_crowdedness = label.total_crowdedness_sum / label.total_stops_count
        calculated_safety = label.total_safety_sum / label.total_stops_count
        calculated_sightseeing = label.total_sightseeing_sum / label.total_stops_count
        calculated_accessibility = label.total_accessibility_sum / label.total_stops_count
        print(f"  Manual calculation:")
        print(f"    Crowdedness: {label.total_crowdedness_sum:.4f} ÷ {label.total_stops_count} = {calculated_crowdedness:.4f}")
        print(f"    Safety: {label.total_safety_sum:.4f} ÷ {label.total_stops_count} = {calculated_safety:.4f}")
        print(f"    Sightseeing: {label.total_sightseeing_sum:.4f} ÷ {label.total_stops_count} = {calculated_sightseeing:.4f}")
        print(f"    Accessibility: {label.total_accessibility_sum:.4f} ÷ {label.total_stops_count} = {calculated_accessibility:.4f}")
        print(f"  Stored values:")
        print(f"    Crowdedness: {label.crowdedness:.4f}")
        print(f"    Safety: {label.safety:.4f}")
        print(f"    Sightseeing: {label.sightseeing:.4f}")
        print(f"    Accessibility: {label.accessibility:.4f}")
        
        is_crowd_match = abs(calculated_crowdedness - label.crowdedness) < 0.0001
        is_safety_match = abs(calculated_safety - label.safety) < 0.0001
        is_sightseeing_match = abs(calculated_sightseeing - label.sightseeing) < 0.0001
        is_accessibility_match = abs(calculated_accessibility - label.accessibility) < 0.0001
        all_match = is_crowd_match and is_safety_match and is_sightseeing_match and is_accessibility_match
        
        print(f"  Values match: crowdedness:{is_crowd_match}, safety:{is_safety_match}, sightseeing:{is_sightseeing_match}, accessibility:{is_accessibility_match}")
        if not all_match:
            print("  ❌ ERROR: Calculation mismatch detected!")
        else:
            print("  ✅ All calculations are correct")
    else:
        print("  No stops in journey")
    print("="*50 + "\n")
# !pip install ipywidgets
def run_mc_raptor_raw(stop_id_start,
                  stop_id_destination,
                  arrival_time_max,

                 ):
    """Run MC RAPTOR, using the data defined in cells above (stopRoutes etc.).
    Inputs:
        stop_id_start:       source stop id
                             str (format: '1234567')
        stop_id_destination: target stop id
                             str (format: '1234567')
        arrival_time_max:    latest acceptable arrival time
                             str (format: '14:56')
        max_crowdedness:     maximum acceptable crowdedness level
                             float between 0 and 1
    Outputs:
        bags_p_s: bags_p_s[k] contains the Pareto set of non-dominated journeys
                  from stop_id_start to stop_id_destination that use at most
                  k different trips, considering departure time, crowdedness,
                  and number of trips.
        bags:     bags[k][stop_id_to_int(stop_id)] contains the Pareto set of
                  non-dominated journeys from stop_id to stop_id_destination
                  that use at most k different trips.
    """
    # Input sanitization:
    try:
        tau_0 = np.datetime64('2025-06-12T'+arrival_time_max)
        p_s   = stop_id_to_int(stop_id_start)
        p_t   = stop_id_to_int(stop_id_destination)
    except Exception as e:
        print("ERROR parsing input! Please make sure that:")
        print("- stop_id_start and stop_id_destination are strings "
              "beginning with 7 or more digits.")
        print("- arrival_time_max is in the format 'hh:mm'. Example: '09:42'.")
        raise e
    
    # initialization
    k_max = 10 # Maximum number of rounds
    
    # Initialize empty bags for each stop for round 0:
    n_stops = stops.shape[0]
    bags = [
        [
            [] # an empty bag
        for _ in range(n_stops)] # one empty bag per stop
    ]

    # Create a TargetLabel for p_t, and mark p_t
    bags[0][p_t].append(TargetLabel(p_t, tau_0))
    marked = {p_t}

    print("Searching for journeys from",
          stop_names[p_s],
          "(stop {})".format(stop_ids[p_s]),
          "to", bags[0][p_t][0].stop2str())

    def update_bag(bag, label, k, target_pruning=True):
        """Add label to bag and remove dominated labels."""
        print(f"\n[UPDATE_BAG] Adding label: time={time2str(label.tau_dep)}, crowd={label.crowdedness:.4f}, trips={label.n_trips}")
        print(f"[UPDATE_BAG] Current bag size: {len(bag)}")
        
        if target_pruning:
            
            for L_star in bags[k][p_s]:
                if L_star.dominates(label):
                    print(f"[UPDATE_BAG] Rejected: dominated by existing solution")
                    return False

        # Check dominance against existing labels
        changed = False
        dominated_labels = []  # Track labels to remove safely
        
        print(f"[UPDATE_BAG] Checking against {len(bag)} existing labels:")
        
        for i, L_old in enumerate(bag):
            print(f"  Label {i}: time={time2str(L_old.tau_dep)}, crowd={L_old.crowdedness:.4f}, trips={L_old.n_trips}")
            
            if L_old.dominates(label):
                print(f"    -> New label DOMINATED by Label {i}")
                return changed
                
            if label.dominates(L_old):
                print(f"    -> Label {i} DOMINATED by new label (will remove)")
                dominated_labels.append(L_old)
                changed = True
            else:
                print(f"    -> No dominance")
        
        # Remove dominated labels safely
        for dominated in dominated_labels:
            print(f"[UPDATE_BAG] Removing: time={time2str(dominated.tau_dep)}")
            bag.remove(dominated)
        
        bag.append(label.copy())
        print(f"[UPDATE_BAG] Final bag size: {len(bag)}")
        return True

    def merge_bags(bag1, bag2, k, target_pruning=True):
        """Merge bag2 into bag1 in-place."""
        changed = False
        for label in bag2:
            changed = update_bag(bag1, label, k, target_pruning) or changed
        return changed
    
    globals().update({'merge_bags': merge_bags})
    
    # Define the footpaths-checking function
    def check_footpaths(bags, marked, k):
        """Modify bags and marked in-place to account for foot-paths."""
        q = []
        for p in marked:
            for pPrime, delta_seconds in transfers[stops[p][2]:stops[p][3]]:
                q.append((p, pPrime, delta_seconds))
        for p, pPrime, delta_seconds in q:
            for L_k in bags[k][p]:
                if not isinstance(L_k, WalkLabel):
                    L_new = WalkLabel(pPrime, np.timedelta64(delta_seconds, 's'), L_k)
                    if update_bag(bags[k][pPrime], L_new, k):
                        marked.add(pPrime)
                        
    # Main loop
    k = 0
    check_footpaths(bags, marked, k)
    
    while k < k_max:
        k += 1
        bags.append([bags[-1][p].copy() for p in range(n_stops)])

        print('\n', ' '*30, 'STARTING round k =', k)
        if len(marked) < 50:
            print('Marked stops at the start of the round:', [stop_ids[p] for p in marked])
        else:
            print('Number of marked stops at the start of the round:', len(marked))
        
        # Route accumulation and traversal
        q = []
        for p in marked:
            for r in stopRoutes[stops[p][0]:stops[p][1]]:
                append_r_p = True
                for idx, (rPrime, pPrime) in enumerate(q):
                    if rPrime == r:
                        append_r_p = False
                        p_pos_in_r = np.where(get_stops(r) == p)[0][-1]
                        pPrime_pos_in_r = np.where(get_stops(r) == pPrime)[0][-1]
                        if p_pos_in_r > pPrime_pos_in_r:
                            q[idx] = (r, p)
                if append_r_p:
                    q.append((r, p))
        marked.clear()

        # Route traversal
        for (r, p) in q:
            B_route = []
            stops_of_current_route = get_stops(r)
            offset_p = np.asarray(stops_of_current_route == p).nonzero()[0]
            if offset_p.size < 1:
                print("WARNING: route {r} is said to serve stop {p} in stopRoutes, but stop {p} "
                      "is not included as a stop of route {r} in routeStops...".format(p=p, r=r))
                offset_p = -1
            else:
                offset_p = offset_p[-1]
                
            for offset_p_i in range(offset_p, -1, -1):
                p_i = stops_of_current_route[offset_p_i]

                for L in B_route:
                    L.update_stop(p_i)

                if merge_bags(bags[k][p_i], B_route, k):
                    marked.add(p_i)

                for L_k in bags[k-1][p_i]:
                    for t in range(routes[r][0]-1, -1, -1):
                        tau_arr = get_arrival_time(r, t, offset_p_i)
                        if tau_arr <= L_k.tau_dep - tau_change_platform:
                            L_new = RouteLabel(get_departure_time(r, t, offset_p_i),
                                             r,
                                             t,
                                             offset_p_i,
                                             L_k)
                            update_bag(B_route, L_new, k)
                            break
        
        check_footpaths(bags, marked, k)
        
        n_new_journeys = len(bags[k][p_s]) - len(bags[k-1][p_s])
        if n_new_journeys:
            print("Found", n_new_journeys, "non-dominated journeys with", k, "trips.")
            if not bags[k-1][p_s]:
                print("Will search for journeys with up to", k+1, "trips.")
                k_max = k+1

        if not marked:
            print("\n", ' '*15, "*"*15, " THE END ", "*"*15)
            print("Equilibrium reached with" + "out"*(not bags[k][p_s]),
                  "finding a solution. The end.")
            return [bags[K][p_s] for K in range(len(bags))], bags
    
    print("\n" + "*"*15 + " THE END " + "*"*15)
    if bags[k][p_s]:
        print("There is a solution with", k-1, "trips.")
    else:
        print("There are no solutions with up to", k, "trips.")
    print("We shall not search for journeys with", k+1, "or more trips.")

    return [bags[K][p_s] for K in range(len(bags))], bags

def time_sorted_pareto(bags_p):
    """Input: list of bags, e.g. for one stop and various k.
    Output: A Pareto set of non-dominated labels, sorted by decreasing departure time.
    """
    res_bag = []
    for bag in bags_p:
        globals()['merge_bags'](res_bag, bag, 0, target_pruning=False)
    res = np.array(res_bag)
    return res[np.argsort([label.tau_dep for label in res])[::-1]]

def print_solutions(bags_p):
    print("Showing Pareto set of non-dominated journeys")
    if not bags_p[-1]:
        print("There are no journeys to print.")
        return
    L_s = bags_p[-1][0]
    L_t = L_s
    while not isinstance(L_t, TargetLabel):
        L_t = L_t.next_label
    print("from", L_s.stop2str(), "to", L_t.stop2str())
    print("with criteria:")
    print("  - maximize departure time")

    print("  - minimize number of individual trips")
    print("and additional metrics tracked:")
    print("  - safety level (tracked but not optimized)")
    print("  - sightseeing level (tracked but not optimized)")
    print("  - accessibility level (tracked but not optimized)")
    print("and constraints:")
    print("  - arrival time at least", tau_change_platform,
              "minutes before", time2str(L_t.tau_dep))

    print("\nJourneys are sorted by descending departure time.")
    
    for i, label in enumerate(bags_p[-1]): # oldoldold
        print('\n'*2, '-'*10, 'OPTION', i+1, '-'*10)
        label.print_journey()


def export_solution_texts(bags_p_s):
    """
    Return a list of 'full_journey' strings, one per OPTION,
    without requiring stdout capture in the caller.
    Uses the same label.print_journey() logic, but builds strings directly.
    """
    if not bags_p_s or not bags_p_s[-1]:
        return []

    texts = []
    for i, label in enumerate(bags_p_s[-1], 1):
        lines = []
        # Header matches your print_solutions banner
        lines.append("\n\n" + "-"*10 + f" OPTION {i} " + "-"*10)

        try:
            # Top summary
            lines.append(f"Departure stop:         {label.stop2str()}")
            lines.append(f"Departure time:         {time2str(label.tau_dep)}")
            lines.append(f"Number of trips used:   {label.n_trips}")
            lines.append(f"Total stops in journey: {label.total_stops_count}")

            # Walk/ride segments by traversing the chain
            cur = label
            step_idx = 1
            while not isinstance(cur, TargetLabel):
                if isinstance(cur, WalkLabel):
                    lines.append(f"\nStep {step_idx}: WALK")
                    lines.append(f"  From: {stop_names[cur.stop]} (id: {stop_ids[cur.stop]}, int: {cur.stop})")
                    lines.append(f"  To:   {stop_names[cur.next_label.stop]} (id: {stop_ids[cur.next_label.stop]}, int: {cur.next_label.stop})")
                    lines.append(f"  Arrive by: {time2str(cur.next_label.tau_dep)}")

                elif isinstance(cur, RouteLabel):
                    board_stop_name = stop_names[cur.route_stops[cur.offset_p_in]]
                    alight_stop_name = stop_names[cur.route_stops[cur.offset_p_out]]

                    lines.append(f"\nStep {step_idx}: RIDE")
                    lines.append(f"  Route id: {cur.r}, trip: {cur.t}")
                    lines.append(f"  Board:  {board_stop_name}  (idx: {cur.offset_p_in})  at {time2str(get_departure_time(cur.r, cur.t, cur.offset_p_in))}")

                    # --- NEW: traveling-through count (inclusive) ---
                    try:
                        bi = int(cur.offset_p_in)
                        ai = int(cur.offset_p_out)
                        n_stops = (ai - bi + 1) if ai >= bi else (bi - ai + 1)
                        lines.append(f"        Traveling through {n_stops} stops")
                    except Exception:
                        pass
                    # --- END NEW ---

                    lines.append(f"  Alight: {alight_stop_name} (idx: {cur.offset_p_out}) at {time2str(get_arrival_time(cur.r, cur.t, cur.offset_p_out))}")

                else:
                    lines.append(f"\nStep {step_idx}: [Unknown segment type: {type(cur).__name__}]")

                step_idx += 1
                cur = cur.next_label

            # Target
            lines.append("\nTarget stop:            " + cur.stop2str())
            lines.append("Requested arrival time: " + time2str(cur.tau_dep))

        except Exception as e:
            lines.append(f"\n[WARN] Failed to format one segment: {e}")

        texts.append("\n".join(lines))

    return texts


# # UI Components
# import ipywidgets as widgets
# from ipywidgets import HBox, Label
# style_wi_desc = {'description_width': 'initial'}
# departure_stop_input = widgets.Text(description='departure stop ID',
#                                     style = style_wi_desc)
# arrival_stop_input = widgets.Text(description='arrival stop ID',
#                                   style = style_wi_desc)
# arrival_time_input = widgets.Text(description = 'arrival time (HH:mm)',
#                                   value='17:30',
#                                   style = style_wi_desc)


# from IPython.display import display
# find_journey_button = widgets.Button(description="Find journey")
# random_stops_button = widgets.Button(description="Pick random stops")
# log    = widgets.Output()
# output = widgets.Output()

# def on_find_journey_button_clicked(b):
#     # Clear previous output panes
#     log.clear_output()
#     output.clear_output()
    
#     # -------------------------
#     # 1. Basic input validation
#     # -------------------------
#     depart_id      = departure_stop_input.value.strip()
#     arrive_id      = arrival_stop_input.value.strip()
#     desired_arrive = arrival_time_input.value.strip()
    
#     if not depart_id:
#         with output:
#             print("ERROR: Please enter a departure stop ID")
#         return
#     if not arrive_id:
#         with output:
#             print("ERROR: Please enter an arrival stop ID")
#         return
#     if not desired_arrive:
#         with output:
#             print("ERROR: Please enter an arrival time (HH:mm)")
#         return
    
#     # -------------------------
#     # 2. Compute journeys  
#     # -------------------------
#     try:
#         # Show processing message in log
#         with log:
#             print(f"Processing journey from {depart_id} to {arrive_id} at {desired_arrive}...")
#             print("Running multi-criteria RAPTOR algorithm...")
        
#         # Capture verbose output from run_mc_raptor_raw to prevent notebook crash
#         import sys
#         from io import StringIO
        
#         log_output = StringIO()
#         old_stdout = sys.stdout
#         sys.stdout = log_output
        
#         try:
#             # Run multi‑criteria RAPTOR with captured output
#             bags_p_s, bags = run_mc_raptor_raw(
#                 depart_id,
#                 arrive_id,
#                 desired_arrive,
#             )
            
#             # Post‑process so each route segment counts *all* stops
#             fixed_bags = fix_alighting_stops(bags_p_s)
#             fixed_bags = filter_dominated_solutions(fixed_bags)
            
#         finally:
#             # Always restore stdout
#             sys.stdout = old_stdout
        
#         # Show completion in log
#         with log:
#             print("Algorithm completed successfully!")
#             if fixed_bags and fixed_bags[-1]:
#                 print(f"Found {len(fixed_bags[-1])} journey options")
        
#         # -------------------------
#         # 3. Present results
#         # -------------------------
#         with output:
#             if fixed_bags and fixed_bags[-1]:
#                 print_solutions(fixed_bags)
#             else:
#                 print("No journey found for the given parameters.")
    
#     except Exception as e:
#         # Restore stdout in case of error
#         if 'old_stdout' in locals():
#             sys.stdout = old_stdout
#         with output:
#             print(f"ERROR: {type(e).__name__}: {e}")
#             import traceback
#             traceback.print_exc()

# find_journey_button.on_click(on_find_journey_button_clicked)

# def on_random_stops_clicked(b):
#     departure_stop_input.value = gen_random_stop_id()[:10]
#     arrival_stop_input.value = gen_random_stop_id()[:10]

# # random_stops_button.on_click(on_random_stops_clicked)

# # from ipywidgets import GridspecLayout
# # grid = GridspecLayout(4, 2)
# # grid[0, 0] = departure_stop_input
# # grid[0, 1] = arrival_stop_input
# # grid[1, 0] = arrival_time_input
# # grid[3, 0] = find_journey_button
# # grid[3, 1] = random_stops_button
# # display(grid)