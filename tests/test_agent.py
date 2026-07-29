import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from Agent import Agent


def make_market_data(rows=240):
    close = np.linspace(100.0, 130.0, rows)
    return pd.DataFrame(
        {
            "open": close - 0.2,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": np.linspace(1000.0, 2000.0, rows),
        }
    )


class AgentTests(unittest.TestCase):
    def make_agent(self, **overrides):
        settings = {
            "epochs": 1,
            "lr": 0.001,
            "GAMMA": 0.9,
            "feature_profile": "price_only",
            "hidden_layers": [16, 8],
            "seed": 7,
        }
        settings.update(overrides)
        return Agent(**settings)

    def test_feature_values_do_not_change_when_future_rows_are_added(self):
        agent = self.make_agent(feature_profile="full")
        prefix = make_market_data(150)
        future = make_market_data(90)
        future[["open", "high", "low", "close"]] += prefix.iloc[-1]["close"]
        full = pd.concat([prefix, future], ignore_index=True)
        prefix_features = agent.add_features(prefix)
        full_features = agent.add_features(full).iloc[: len(prefix_features)]

        columns = agent.features
        np.testing.assert_allclose(
            prefix_features[columns].to_numpy(),
            full_features[columns].to_numpy(),
            rtol=1e-6,
            atol=1e-7,
        )

    def test_test_cycle_uses_configured_position_size(self):
        data = make_market_data(80)
        agent = self.make_agent(start_cash=1000.0)
        agent.positionsize = 0.5
        agent.transaction_cost = 0.0
        agent.slippage = 0.0
        featured = agent.add_features(data)
        first_close = featured.iloc[0]["close"]
        second_close = featured.iloc[1]["close"]
        actions = iter([0, 3])
        agent.get_action = lambda state, is_training=False: next(actions, 2)

        profit = agent.test(data)

        expected = 1000.0 * 0.5 * ((second_close - first_close) / first_close)
        self.assertAlmostEqual(profit, expected, places=6)

    def test_stacking_tracks_and_closes_multiple_layers(self):
        agent = self.make_agent(allow_stacking=True)
        prices = pd.DataFrame(
            {
                "open": [100.0, 102.0, 110.0],
                "close": [100.0, 102.0, 110.0],
                "high": [101.0, 103.0, 111.0],
                "low": [99.0, 101.0, 109.0],
            }
        )
        agent.prepare_fast_data(prices)
        agent.last_price = 100.0
        agent.transaction_cost = 0.0
        agent.slippage = 0.0

        agent.step_environment(0, 0)
        agent.step_environment(0, 1)
        _, realized, _ = agent.step_environment(3, 2)

        self.assertEqual(agent.position_layers, 0)
        self.assertIsNone(agent.current_position)
        self.assertAlmostEqual(agent.entry_price, 101.0)
        self.assertAlmostEqual(realized, 2 * ((110.0 - 101.0) / 101.0))

    def test_checkpoint_restores_trainer_hyperparameters(self):
        source = self.make_agent(lr=0.0025, GAMMA=0.87)
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = os.path.join(temp_dir, "agent.pth")
            source.save(checkpoint)
            loaded = self.make_agent(lr=0.01, GAMMA=0.5)
            loaded.load(checkpoint)

        self.assertEqual(loaded.LR, 0.0025)
        self.assertEqual(loaded.gamma, 0.87)
        self.assertEqual(loaded.trainer.gamma, 0.87)
        self.assertEqual(loaded.trainer.optimizer.param_groups[0]["lr"], 0.0025)

    def test_multiple_symbols_train_without_joining_price_series(self):
        histories = []
        agent = self.make_agent(
            update_plots=lambda profits, rewards: histories.append(
                (list(profits), list(rewards))
            )
        )
        datasets = {
            "AAA": make_market_data(60),
            "BBB": make_market_data(60).assign(
                open=lambda frame: frame["open"] * 10,
                high=lambda frame: frame["high"] * 10,
                low=lambda frame: frame["low"] * 10,
                close=lambda frame: frame["close"] * 10,
            ),
        }

        agent.run_training(datasets)
        result = agent.test_multiple(datasets)

        self.assertTrue(histories)
        self.assertEqual(len(histories[-1][0]), 1)
        self.assertIsInstance(result, float)

    def test_invalid_dataset_is_rejected_early(self):
        invalid = make_market_data(40).drop(columns=["volume"])
        with self.assertRaisesRegex(ValueError, "missing required columns"):
            Agent.validate_data(invalid)

    def test_dotted_year_first_timestamps_are_accepted(self):
        data = make_market_data(40)
        data.insert(
            0,
            "date",
            pd.date_range("2022-01-03", periods=len(data), freq="30min").strftime(
                "%Y.%m.%d %H:%M"
            ),
        )
        Agent.validate_data(data)


if __name__ == "__main__":
    unittest.main()
