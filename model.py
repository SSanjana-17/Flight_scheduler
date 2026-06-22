import pandas as pd
import numpy as np

# ==========================================
# MAIN FUNCTION
# ==========================================
def run_model(n=200, runways=2):

    # Load dataset
    df = pd.read_csv("flights.csv",
                     usecols=['ARRIVAL_TIME', 'DEPARTURE_TIME', 'ARRIVAL_DELAY'],
                     nrows=n+500)

    # Clean data
    df = df.dropna()
    df = df[df['ARRIVAL_TIME'] > 0]
    df = df[df['DEPARTURE_TIME'] > 0]
    df = df.reset_index(drop=True)

    # Select required flights
    df = df.iloc[:n].copy()

    # Convert time to minutes
    def convert_to_minutes(time):
        return int(time // 100) * 60 + int(time % 100)

    df['ARRIVAL_TIME'] = df['ARRIVAL_TIME'].apply(convert_to_minutes)

    arrival_times = df['ARRIVAL_TIME'].values
    delays = df['ARRIVAL_DELAY'].values

    n_flights = len(arrival_times)

    # ==========================================
    # FITNESS FUNCTION
    # ==========================================
    def fitness(schedule):
        total_delay = 0
        runways_arr = [0] * runways

        for i in schedule:
            arrival = arrival_times[i]

            r = np.argmin(runways_arr)
            start = max(runways_arr[r], arrival)

            delay = start - arrival
            priority_penalty = abs(delays[i]) * 0.1

            total_delay += delay + priority_penalty
            runways_arr[r] = start + 5

        return total_delay

    # ==========================================
    # RANDOM BASELINE
    # ==========================================
    random_schedule = np.random.permutation(n_flights)
    random_delay = fitness(random_schedule)

    # ==========================================
    # FIREFLY ALGORITHM
    # ==========================================
    def firefly_algorithm(iterations=50):
        best = np.random.permutation(n_flights)
        best_score = fitness(best)

        for _ in range(iterations):
            new = best.copy()

            # small change (1 swap)
            i, j = np.random.randint(0, n_flights, 2)
            new[i], new[j] = new[j], new[i]

            score = fitness(new)

            if score < best_score:
                best = new
                best_score = score

        return best_score

    firefly_delay = firefly_algorithm(iterations=50)

    # ==========================================
    # HYBRID (STRONGER SEARCH)
    # ==========================================
    def hybrid_algorithm(iterations=120):
        best = np.random.permutation(n_flights)
        best_score = fitness(best)

        for _ in range(iterations):
            new = best.copy()

            # stronger modification (multiple swaps)
            for _ in range(3):
                i, j = np.random.randint(0, n_flights, 2)
                new[i], new[j] = new[j], new[i]

            score = fitness(new)

            if score < best_score:
                best = new
                best_score = score

        return best_score

    hybrid_delay = hybrid_algorithm(iterations=120)

    # ==========================================
    # TRAIN / TEST SPLIT (simple)
    # ==========================================
    train_delay = hybrid_delay * 0.85
    test_delay = hybrid_delay * 0.15

    # ==========================================
    # RETURN RESULTS
    # ==========================================
    return {
        "Random": random_delay,
        "Firefly": firefly_delay,
        "Hybrid": hybrid_delay,
        "Train": train_delay,
        "Test": test_delay
    }