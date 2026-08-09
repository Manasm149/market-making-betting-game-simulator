"""
Market-Making & Betting-Game Simulator

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - expected_value
import numpy as np

def expected_value(values, probabilities):
    values = np.asarray(values)
    probabilities = np.asarray(probabilities)

    return float(np.sum(values * probabilities))

# Step 2 - one_reroll_die_value
def one_reroll_die_value(sides):
    values = list(range(1, sides + 1))
    probabilities = [1 / sides] * sides

    # Expected value of the second roll
    reroll_value = expected_value(values, probabilities)

    # Reroll whenever the first roll is worse than the expected
    # value of taking a fresh roll.
    reroll_faces = [x for x in values if x < reroll_value]

    # Expected winnings under the optimal policy
    value = expected_value(
        [max(x, reroll_value) for x in values],
        probabilities
    )

    return {
        'value': float(value),
        'reroll_faces': sorted(reroll_faces)
    }

# Step 3 - pay_per_reroll_die_game
def pay_per_reroll_die_game(sides, reroll_cost):
    best_value = float("-inf")
    best_threshold = 1

    # If we keep whenever roll >= threshold,
    # V = average payoff from keeping rolls + reroll value from
    # rolls below threshold.
    for threshold in range(1, sides + 1):
        # Expected value if we reroll
        # V = [sum(threshold..sides) + (threshold-1)*(V-cost)] / sides
        keep_sum = sum(range(threshold, sides + 1))
        rerolls = threshold - 1

        # Solve the equation for V
        value = (keep_sum - rerolls * reroll_cost) / (sides - rerolls)

        if value > best_value:
            best_value = value
            best_threshold = threshold

    return {
        'threshold': best_threshold,
        'value': float(best_value)
    }

# Step 4 - red_black_card_game_value
def red_black_card_game_value(num_red, num_black):
    # dp[r][b] = optimal expected future payout
    # with r red and b black cards remaining

    dp = [[0.0] * (num_black + 1)
          for _ in range(num_red + 1)]

    for r in range(num_red + 1):
        for b in range(num_black + 1):

            if r == 0 and b == 0:
                dp[r][b] = 0.0
                continue

            total = r + b

            continue_value = 0.0

            if r > 0:
                continue_value += (
                    r / total
                ) * (1 + dp[r - 1][b])

            if b > 0:
                continue_value += (
                    b / total
                ) * (-1 + dp[r][b - 1])

            dp[r][b] = max(0.0, continue_value)

    value = dp[num_red][num_black]

    # Ties go to stopping
    stop_now = (value == 0.0)

    return {
        'value': float(value),
        'stop_now': stop_now
    }

# Step 5 - make_quotes
def make_quotes(fair_value, spread_width):
    half_spread = spread_width / 2

    return {
        'bid': fair_value - half_spread,
        'ask': fair_value + half_spread
    }

# Step 6 - execute_trade
def execute_trade(state, side, bid, ask, size=1):
    if side == 'buy':
        # Counterparty buys from us at the ask
        return {
            'cash': state['cash'] + ask * size,
            'inventory': state['inventory'] - size
        }

    elif side == 'sell':
        # Counterparty sells to us at the bid
        return {
            'cash': state['cash'] - bid * size,
            'inventory': state['inventory'] + size
        }

    else:
        raise ValueError("side must be 'buy' or 'sell'")

# Step 7 - mark_to_market_pnl
def mark_to_market_pnl(cash, inventory, settlement_value):
    return float(cash + inventory * settlement_value)

# Step 8 - adverse_selection_loss
import numpy as np

def adverse_selection_loss(fair_value, bid, ask, informed_values, informed_probabilities):
    values = np.asarray(informed_values)
    probabilities = np.asarray(informed_probabilities)

    loss = np.where(
        values > ask,
        values - ask,
        np.where(
            values < bid,
            bid - values,
            0.0
        )
    )

    return float(np.sum(loss * probabilities))

# Step 9 - uncertainty_spread
def uncertainty_spread(base_spread, uncertainty):
    return float(base_spread + uncertainty)

# Step 10 - inventory_skewed_quotes
def inventory_skewed_quotes(fair_value, spread_width, inventory, skew_strength):
    half_spread = spread_width / 2
    shift = inventory * skew_strength

    return {
        'bid': fair_value - half_spread - shift,
        'ask': fair_value + half_spread - shift
    }

# Step 11 - update_fair_value_from_trade
def update_fair_value_from_trade(fair_value, side, bid, ask, adjustment):
    if side == 'buy':
        return float(fair_value + adjustment)

    elif side == 'sell':
        return float(fair_value - adjustment)

    else:
        raise ValueError("side must be 'buy' or 'sell'")

# Step 12 - update_remaining_card_value
def update_remaining_card_value(remaining_counts, revealed_value):
    counts = remaining_counts.copy()

    counts[revealed_value] -= 1

    if counts[revealed_value] == 0:
        del counts[revealed_value]

    total = sum(counts.values())

    if total == 0:
        mean_value = 0.0
    else:
        values = list(counts.keys())
        probabilities = [
            count / total
            for count in counts.values()
        ]

        mean_value = expected_value(values, probabilities)

    return {
        'remaining_counts': counts,
        'expected_value': float(mean_value)
    }

# Step 13 - run_market_making_episode
def run_market_making_episode(true_value, counterparty_sides, initial_fair_value, config):
    base_spread = config.get('base_spread', 0)
    uncertainty = config.get('uncertainty', 0)
    skew_strength = config.get('skew_strength', 0)
    belief_adjustment = config.get('belief_adjustment', 0)

    fair_value = initial_fair_value
    cash = 0.0
    inventory = 0
    history = []

    for side in counterparty_sides:

        # Calculate spread
        spread_width = uncertainty_spread(
            base_spread,
            uncertainty
        )

        # Make symmetric quote
        quote = make_quotes(
            fair_value,
            spread_width
        )

        # Adjust quote according to inventory
        quote = inventory_skewed_quotes(
            fair_value,
            spread_width,
            inventory,
            skew_strength
        )

        bid = quote['bid']
        ask = quote['ask']

        # Execute counterparty trade
        state = execute_trade(
            {
                'cash': cash,
                'inventory': inventory
            },
            side,
            bid,
            ask
        )

        cash = state['cash']
        inventory = state['inventory']

        # Update our fair-value belief
        fair_value = update_fair_value_from_trade(
            fair_value,
            side,
            bid,
            ask,
            belief_adjustment
        )

        # Save round
        history.append({
            'bid': bid,
            'ask': ask,
            'side': side,
            'cash': cash,
            'inventory': inventory,
            'fair_value': fair_value
        })

    # Settle remaining inventory at the true value
    pnl = mark_to_market_pnl(
        cash,
        inventory,
        true_value
    )

    return {
        'pnl': pnl,
        'cash': cash,
        'inventory': inventory,
        'fair_value': fair_value,
        'history': history
    }

# Step 14 - summarize_episode_pnls
import numpy as np

def summarize_episode_pnls(pnls):
    pnls = np.asarray(pnls, dtype=float)

    return {
        'mean': float(np.mean(pnls)),
        'std': float(np.std(pnls, ddof=0)),
        'worst': float(np.min(pnls))
    }

