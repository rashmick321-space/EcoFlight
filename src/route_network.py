import networkx as nx
import numpy as np
import pandas as pd

from src.preprocessing import haversine_km

# ASSUMPTION, not fitted from data: fuel flow scales with speed^2.2.
# Cite a source (e.g. an aircraft performance manual) or label it as an assumption in the report.
AERO_EXPONENT = 2.2
CO2_PER_KG_FUEL = 3.16  # kg CO2 per kg Jet-A


class RouteNetwork:
    def __init__(self, df, min_flights=3):
        flights = (df.groupby('flight_id')
                     .agg(origin=('origin_icao', 'first'),
                          destination=('destination_icao', 'first'),
                          aircraft=('aircraft_type', 'first'),
                          fuel_kg=('fuel_kg', 'sum'),
                          duration_min=('flight_duration_min', 'first'),
                          distance_km=('route_distance_km', 'first'))
                     .reset_index())
        flights = flights[
            (flights['origin'] != flights['destination'])
            & (flights['distance_km'] > 0)
            & (flights['fuel_kg'] > 0)
            & (flights['duration_min'] > 0)
        ].copy()

        # Fuel per km, per flight, then normalised by each aircraft's typical value.
        # efficiency = 1.0 means "typical for this aircraft type".
        flights['kg_per_km'] = flights['fuel_kg'] / flights['distance_km']
        self.aircraft_ref = flights.groupby('aircraft')['kg_per_km'].median().to_dict()
        flights['efficiency'] = flights['kg_per_km'] / flights['aircraft'].map(self.aircraft_ref)

        # Data-based cruise speed (block speed: includes taxi and climb, so it is an average)
        self.cruise_kmh = float((flights['distance_km'] / (flights['duration_min'] / 60.0)).median())

        # One undirected edge per airport pair
        flights['a'] = np.where(flights['origin'] < flights['destination'], flights['origin'], flights['destination'])
        flights['b'] = np.where(flights['origin'] < flights['destination'], flights['destination'], flights['origin'])
        pairs = (flights.groupby(['a', 'b'])
                        .agg(n_flights=('flight_id', 'size'),
                             distance_km=('distance_km', 'median'),
                             efficiency=('efficiency', 'median'))
                        .reset_index())
        kept = pairs[pairs['n_flights'] >= min_flights]

        G = nx.Graph()
        for r in kept.itertuples(index=False):
            G.add_edge(r.a, r.b, distance_km=float(r.distance_km), efficiency=float(r.efficiency))

        # Keep only the largest connected component so every dropdown pair is routable
        comps = sorted(nx.connected_components(G), key=len, reverse=True)
        if not comps:
            raise ValueError("No airport pairs meet the minimum flight count")
        self.graph = G.subgraph(comps[0]).copy()

        # Airport names and coordinates, taken from the dataset
        cols = ['icao', 'name', 'lat', 'lon']
        o = df[['origin_icao', 'origin_name', 'origin_lat', 'origin_lon']].copy()
        d = df[['destination_icao', 'destination_name', 'destination_lat', 'destination_lon']].copy()
        o.columns = cols
        d.columns = cols
        ap = pd.concat([o, d]).drop_duplicates('icao').set_index('icao')
        self.airports = {
            c: {'name': str(ap.loc[c, 'name']), 'lat': float(ap.loc[c, 'lat']), 'lon': float(ap.loc[c, 'lon'])}
            for c in self.graph.nodes
        }

        # Smallest fuel-per-km on any edge. Used to keep the A* heuristic admissible.
        self.min_efficiency = min(d_['efficiency'] for _, _, d_ in self.graph.edges(data=True))

        self.stats = {
            'flights': int(len(flights)),
            'pairs_total': int(len(pairs)),
            'pairs_used': int(self.graph.number_of_edges()),
            'airports': int(self.graph.number_of_nodes()),
        }

    def _dist(self, a, b):
        pa, pb = self.airports[a], self.airports[b]
        return float(haversine_km(pa['lat'], pa['lon'], pb['lat'], pb['lon']))

    def route(self, origin, destination, criterion='fuel', aircraft='A320'):
        if criterion not in ('fuel', 'distance'):
            raise ValueError("criterion must be 'fuel' or 'distance'")
        if origin == destination:
            raise ValueError("Departure and arrival airports must be different")
        for c in (origin, destination):
            if c not in self.graph:
                raise ValueError(f"{c} is not in the connected route network")
        if aircraft not in self.aircraft_ref:
            raise ValueError(f"No flights in the data for aircraft '{aircraft}'")

        ref = self.aircraft_ref[aircraft]

        if criterion == 'fuel':
            def cost(u, v, dat):
                return dat['efficiency'] * ref * dat['distance_km']

            def h(a, b):
                # Straight-line distance x cheapest edge rate never overestimates
                return self._dist(a, b) * self.min_efficiency * ref
        else:
            cost = 'distance_km'

            def h(a, b):
                return self._dist(a, b)

        try:
            path = nx.astar_path(self.graph, origin, destination, heuristic=h, weight=cost)
        except nx.NetworkXNoPath:
            raise ValueError(f"No route between {origin} and {destination}")

        legs = list(zip(path[:-1], path[1:]))
        distance = sum(self.graph[u][v]['distance_km'] for u, v in legs)
        fuel = sum(self.graph[u][v]['efficiency'] * ref * self.graph[u][v]['distance_km'] for u, v in legs)

        return {
            'path': path,
            'distance_km': float(distance),
            'fuel_kg': float(fuel),
            'time_min': float(distance / self.cruise_kmh * 60.0),
            'criterion': criterion,
            'aircraft': aircraft,
        }

    def speed_profile(self, route, fuel_priority_percent=70, multipliers=None):
        """
        Fuel scales as rate x time = m^AERO_EXPONENT x (1/m) = m^(AERO_EXPONENT - 1).
        Time scales as 1/m. Both are normalised to the nominal (1.0x) trip,
        so the slider weights are on the same scale.
        """
        if multipliers is None:
            multipliers = np.linspace(0.6, 1.2, 61)
        m = np.asarray(multipliers, dtype=float)

        F0 = route['fuel_kg']
        T0 = route['time_min']
        w_fuel = fuel_priority_percent / 100.0
        w_time = 1.0 - w_fuel

        fuel = F0 * m ** (AERO_EXPONENT - 1.0)
        time = T0 / m
        cost = w_fuel * (fuel / F0) + w_time * (time / T0)

        table = pd.DataFrame({
            'speed_multiplier': m,
            'speed_kmh': self.cruise_kmh * m,
            'time_min': time,
            'fuel_kg': fuel,
            'cost': cost,
        })
        best = table.loc[table['cost'].idxmin()]
        best_m = float(best['speed_multiplier'])

        return {
            'best_multiplier': best_m,
            'speed_kmh': float(best['speed_kmh']),
            'optimized_fuel_kg': float(best['fuel_kg']),
            'optimized_time_min': float(best['time_min']),
            'at_limit': bool(np.isclose(best_m, m[0]) or np.isclose(best_m, m[-1])),
            'table': table,
        }