
import numpy as np
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor

# -------------------------------------------------
# 1. Create a small cellular network
# -------------------------------------------------
np.random.seed(42)

NUM_BS = 9
NUM_USERS = 100
ITERATIONS = 300

# Base station positions arranged in a grid
bs_positions = np.array([
    [x, y]
    for x in [0, 5, 10]
    for y in [0, 5, 10]
], dtype=float)

# Random user positions inside the network area
user_positions = np.random.uniform(
    0, 10, size=(NUM_USERS, 2)
)

# Distance between every user and every base station
distances = np.linalg.norm(
    user_positions[:, None, :] - bs_positions[None, :, :],
    axis=2
)

# Assign each user to its nearest base station
serving_bs = np.argmin(distances, axis=1)

# Path-loss model
path_loss = 1.0 / (distances + 0.5) ** 3.5

# -------------------------------------------------
# 2. Define the black-box network objective
# -------------------------------------------------
def network_utility(power):
    """
    power[i] = transmit power of base station i

    Returns a network utility based on user throughput.
    Higher utility is better.
    """

    received_power = path_loss * power[None, :]

    # Signal power from each user's serving base station
    signal = received_power[
        np.arange(NUM_USERS), serving_bs
    ]

    # Interference from all other base stations
    total_received = np.sum(received_power, axis=1)
    interference = total_received - signal

    noise = 0.01

    sinr = signal / (interference + noise)

    # Shannon-style throughput approximation
    throughput = np.log2(1.0 + sinr)

    # Proportional-fair network utility
    utility = np.mean(np.log(throughput + 0.05))

    # Small penalty for excessive transmit power
    utility -= 0.02 * np.mean(power)

    return utility


# -------------------------------------------------
# 3. Zeroth-order parallel coordinate optimization
# -------------------------------------------------
power = np.full(NUM_BS, 0.5)

MIN_POWER = 0.1
MAX_POWER = 1.0
MU = 0.02

utility_history = []

# Each worker estimates the effect of changing one
# base station's power using two objective evaluations.
def estimate_coordinate_gradient(args):
    index, direction, current_power = args

    plus_power = current_power.copy()
    minus_power = current_power.copy()

    plus_power[index] += MU * direction
    minus_power[index] -= MU * direction

    plus_power = np.clip(
        plus_power, MIN_POWER, MAX_POWER
    )
    minus_power = np.clip(
        minus_power, MIN_POWER, MAX_POWER
    )

    plus_value = network_utility(plus_power)
    minus_value = network_utility(minus_power)

    # Zeroth-order finite-difference estimate
    gradient = (
        plus_value - minus_value
    ) / (2.0 * MU * direction)

    return index, gradient


with ThreadPoolExecutor(
    max_workers=min(NUM_BS, 8)
) as executor:

    for iteration in range(ITERATIONS):

        utility_history.append(
            network_utility(power)
        )

        # Random directions for zeroth-order estimates
        directions = np.random.choice(
            [-1.0, 1.0], size=NUM_BS
        )

        tasks = [
            (i, directions[i], power.copy())
            for i in range(NUM_BS)
        ]

        # Estimate all coordinate gradients in parallel
        results = list(
            executor.map(
                estimate_coordinate_gradient, tasks
            )
        )

        gradients = np.zeros(NUM_BS)

        for index, gradient in results:
            gradients[index] = gradient

        # Reduce overly large noisy estimates
        gradients = np.clip(gradients, -2.0, 2.0)

        # Decaying learning rate
        learning_rate = 0.04 / np.sqrt(
            1.0 + iteration / 25.0
        )

        # Update all base stations simultaneously
        power += learning_rate * gradients

        # Projection onto allowed power range
        power = np.clip(
            power, MIN_POWER, MAX_POWER
        )

# Include final utility
utility_history.append(network_utility(power))

print("Final transmit powers:")
for i, p in enumerate(power):
    print(f"Base station {i + 1}: {p:.3f}")

print("\nInitial utility:", utility_history[0])
print("Final utility:", utility_history[-1])

# -------------------------------------------------
# 4. Graph output
# -------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Graph 1: Cellular network layout
ax = axes[0]

for i in range(NUM_BS):
    users_of_bs = user_positions[serving_bs == i]

    if len(users_of_bs) > 0:
        ax.scatter(
            users_of_bs[:, 0],
            users_of_bs[:, 1],
            s=18,
            alpha=0.6,
            label=f"Cell {i + 1}"
        )

ax.scatter(
    bs_positions[:, 0],
    bs_positions[:, 1],
    marker="^",
    s=180,
    color="black",
    label="Base stations"
)

for i, (x, y) in enumerate(bs_positions):
    ax.text(x + 0.15, y + 0.15, str(i + 1))

ax.set_title("Cellular Network Layout")
ax.set_xlabel("X position")
ax.set_ylabel("Y position")
ax.grid(True)
ax.legend(fontsize=7, ncol=2)

# Graph 2: Utility improvement
ax = axes[1]

ax.plot(
    utility_history,
    linewidth=2,
    label="Network utility"
)

ax.set_title("Zeroth-Order Optimization")
ax.set_xlabel("Iteration")
ax.set_ylabel("Network utility")
ax.grid(True)
ax.legend()

plt.tight_layout()
plt.show()
