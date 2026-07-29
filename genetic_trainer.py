import copy
import random

import numpy as np


class GeneticOptimizer:
    def __init__(
        self,
        data,
        agent_class,
        population_size=10,
        epochs_per_agent=20,
        generations=5,
        seed=42,
    ):
        self.agent_class = agent_class
        self.agent_class.validate_data(data, minimum_rows=200)
        if population_size < len(agent_class.get_feature_profiles()):
            raise ValueError("Population must be large enough to represent every feature profile.")
        if epochs_per_agent <= 0 or generations <= 0:
            raise ValueError("Epochs and generations must be greater than zero.")

        train_end = int(len(data) * 0.70)
        validation_end = int(len(data) * 0.85)
        self.train_data = data.iloc[:train_end].reset_index(drop=True)
        self.validation_data = data.iloc[train_end:validation_end].reset_index(drop=True)
        self.test_data = data.iloc[validation_end:].reset_index(drop=True)
        self.pop_size = population_size
        self.epochs = epochs_per_agent
        self.generations = generations
        self.rng = random.Random(seed)
        self.seed = seed
        self.allowed_profiles = list(agent_class.get_feature_profiles())
        self.population = self.generate_initial_population()

    def generate_initial_population(self):
        profiles = list(self.allowed_profiles)
        self.rng.shuffle(profiles)
        population = []
        for idx in range(self.pop_size):
            population.append(
                {
                    "genes": {
                        "w_unrealized": self.rng.uniform(0.1, 5.0),
                        "w_realized": self.rng.uniform(10.0, 200.0),
                        "w_invalid": self.rng.uniform(0.0001, 0.01),
                        "w_idle": self.rng.uniform(0.0, 0.005),
                    },
                    "feature_profile": profiles[idx % len(profiles)],
                    "hidden_layers": [256, 128, 64],
                    "seed": self.seed + idx,
                }
            )
        return population

    def evaluate_fitness(self, agent_config):
        agent = self.agent_class(
            epochs=self.epochs,
            lr=0.001,
            GAMMA=0.9,
            allow_stacking=False,
            genes=agent_config["genes"],
            feature_profile=agent_config["feature_profile"],
            hidden_layers=agent_config["hidden_layers"],
            seed=agent_config["seed"],
        )
        agent.run_training(self.train_data)
        score = float(agent.test(self.validation_data))
        return {
            "config": agent_config,
            "score": score,
            "model_state": copy.deepcopy(agent.model.state_dict()),
        }

    def breed(self, parent1, parent2, profile):
        child_genes = {}
        for key in parent1["genes"]:
            blend = self.rng.random()
            value = parent1["genes"][key] * blend + parent2["genes"][key] * (1 - blend)
            if self.rng.random() < 0.2:
                value *= self.rng.uniform(0.8, 1.2)
            child_genes[key] = value
        return {
            "genes": child_genes,
            "feature_profile": profile,
            "hidden_layers": list(self.rng.choice([parent1, parent2])["hidden_layers"]),
            "seed": self.seed + self.rng.randint(1, 1_000_000),
        }

    def _select_profiles(self, results):
        grouped = {}
        for result in results:
            grouped.setdefault(result["config"]["feature_profile"], []).append(result["score"])
        ranked = sorted(grouped, key=lambda name: np.mean(grouped[name]), reverse=True)
        return ranked[:3]

    def _next_population(self, results):
        elites = []
        for profile in self.allowed_profiles:
            elites.append(
                next(item["config"] for item in results if item["config"]["feature_profile"] == profile)
            )
        population = list(elites)
        while len(population) < self.pop_size:
            profile = self.allowed_profiles[(len(population) - len(elites)) % len(self.allowed_profiles)]
            population.append(self.breed(self.rng.choice(elites), self.rng.choice(elites), profile))
        return population

    def run(self):
        best_result = None
        for generation in range(self.generations):
            results = [self.evaluate_fitness(config) for config in self.population]
            results.sort(key=lambda item: item["score"], reverse=True)
            self.allowed_profiles = self._select_profiles(results)
            if best_result is None or results[0]["score"] > best_result["score"]:
                best_result = results[0]
            print(
                f"Generation {generation + 1}/{self.generations}: "
                f"best validation profit ${results[0]['score']:.2f}; "
                f"profiles {', '.join(self.allowed_profiles)}"
            )
            if generation < self.generations - 1:
                self.population = self._next_population(results)

        config = best_result["config"]
        final_agent = self.agent_class(
            epochs=1,
            lr=0.001,
            GAMMA=0.9,
            genes=config["genes"],
            feature_profile=config["feature_profile"],
            hidden_layers=config["hidden_layers"],
            seed=config["seed"],
        )
        final_agent.set_model_state(best_result["model_state"])
        test_profit = final_agent.test(self.test_data)
        print(f"Held-out test profit: ${test_profit:.2f}")
        return config
