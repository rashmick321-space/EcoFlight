from src.pipeline import build_system
from src.route_network import CO2_PER_KG_FUEL


def main():
    print("--- EcoFlight AI Execution Pipeline ---")
    system = build_system()
    network = system['network']
    m = system['metrics']

    print(f"Rows after filter: {system['n_rows']:,} | Flights: {system['n_flights']:,}")
    print(f"Test R2: {m['R2 Score']:.3f} | RMSE: {m['RMSE']:.5f} kg/s ")
    print(f"Network: {network.stats}")

    codes = sorted(network.airports)
    origin, dest = codes[0], codes[1]
    route = network.route(origin, dest, criterion='fuel', aircraft='A320')
    profile = network.speed_profile(route, fuel_priority_percent=70)

    print(f"Route: {origin} -> {dest} | {' -> '.join(route['path'])} | {route['distance_km']:,.0f} km")
    print(f"Best speed multiplier: {profile['best_multiplier']:.2f}x ({profile['speed_kmh']:.0f} km/h)")
    print(f"Fuel: {route['fuel_kg']:,.0f} kg (nominal) -> {profile['optimized_fuel_kg']:,.0f} kg (optimized)")
    print(f"Optimized CO2: {profile['optimized_fuel_kg'] * CO2_PER_KG_FUEL:,.0f} kg")


if __name__ == "__main__":
    main()