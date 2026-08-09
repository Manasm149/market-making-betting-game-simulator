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

# Step 3 - pay_per_reroll_die_game (not yet solved)
# TODO: implement

# Step 4 - red_black_card_game_value (not yet solved)
# TODO: implement

# Step 5 - make_quotes (not yet solved)
# TODO: implement

# Step 6 - execute_trade (not yet solved)
# TODO: implement

# Step 7 - mark_to_market_pnl (not yet solved)
# TODO: implement

# Step 8 - adverse_selection_loss (not yet solved)
# TODO: implement

# Step 9 - uncertainty_spread (not yet solved)
# TODO: implement

# Step 10 - inventory_skewed_quotes (not yet solved)
# TODO: implement

# Step 11 - update_fair_value_from_trade (not yet solved)
# TODO: implement

# Step 12 - update_remaining_card_value (not yet solved)
# TODO: implement

# Step 13 - run_market_making_episode (not yet solved)
# TODO: implement

# Step 14 - summarize_episode_pnls (not yet solved)
# TODO: implement

