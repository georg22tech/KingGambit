import os

import pandas as pd
import torch

from Agent import Agent


def _parse_layers(value):
    layers = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not layers or any(size <= 0 for size in layers):
        raise ValueError("Hidden layers must be comma-separated positive integers.")
    return layers


def _split_data(data):
    Agent.validate_data(data, minimum_rows=200)
    train_end = int(len(data) * 0.70)
    validation_end = int(len(data) * 0.85)
    return (
        data.iloc[:train_end].reset_index(drop=True),
        data.iloc[train_end:validation_end].reset_index(drop=True),
        data.iloc[validation_end:].reset_index(drop=True),
    )


def run_headless(args):
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    if args.epochs <= 0 or args.cash <= 0 or args.lr <= 0:
        raise ValueError("Epochs, cash, and learning rate must be greater than zero.")
    if not 0 <= args.gamma <= 1:
        raise ValueError("Gamma must be between 0 and 1.")
    if not 0 < args.position_size <= 1:
        raise ValueError("Position size must be between 0 and 1.")

    data = pd.read_csv(args.dataset)
    train_data, validation_data, test_data = _split_data(data)
    agent = Agent(
        epochs=args.epochs,
        lr=args.lr,
        GAMMA=args.gamma,
        allow_stacking=args.allow_stacking,
        start_cash=args.cash,
        feature_profile=args.profile,
        hidden_layers=_parse_layers(args.hidden_layers),
        seed=args.seed,
    )
    agent.positionsize = args.position_size

    if args.model:
        agent.load(args.model)
        agent.start_cash = args.cash
        agent.positionsize = args.position_size
    else:
        agent.run_training(train_data)
        validation_profit = agent.test(validation_data)
        print(f"Validation profit: ${validation_profit:.2f}")
        if args.save:
            save_dir = os.path.dirname(os.path.abspath(args.save))
            os.makedirs(save_dir, exist_ok=True)
            agent.save(args.save)
            print(f"Saved checkpoint: {os.path.abspath(args.save)}")

    test_profit = agent.test(test_data)
    print(f"Held-out test profit: ${test_profit:.2f}")
    return 0
