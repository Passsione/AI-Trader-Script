# hyperparam_optimizer.py
"""
Performs hyperparameter optimization using a genetic algorithm.
- Reads a search space ("gene pool") from model_architectures.yaml.
- Creates an initial population of model configurations.
- Evolves the population over several generations to find better hyperparameters.
"""
import os
import yaml
import random
import numpy as np
import pandas as pd
from shutil import rmtree

import config
# We need to import the training pipeline to run evaluations
from rl_index import run_complete_training_pipeline

class GeneticOptimizer:
    def __init__(self):
        print("--- Initializing Genetic Hyperparameter Optimizer ---")
        self.population_size = config.OptimizerConfig.POPULATION_SIZE
        self.n_generations = config.OptimizerConfig.N_GENERATIONS
        self.n_elites = config.OptimizerConfig.N_ELITES
        self.mutation_rate = config.OptimizerConfig.MUTATION_RATE
        self.gene_pool = self._load_gene_pool()

    def _load_gene_pool(self) -> dict:
        """Loads the hyperparameter search space from the YAML file."""
        with open(config.ARCH_CONFIG_PATH, 'r') as f:
            return yaml.safe_load(f)['optimizer_gene_pool']

    def _create_individual(self) -> dict:
        """Creates a single random individual (model config)."""
        individual = {
            'policy_type': 'MlpPolicy', # Assuming MlpPolicy for this optimizer
            'learning_rate': random.uniform(*self.gene_pool['learning_rate']),
            'gamma': random.uniform(*self.gene_pool['gamma']),
            'n_steps': random.choice(self.gene_pool['n_steps']),
        }
        # Create a random network architecture
        num_layers = random.randint(*self.gene_pool['net_arch_layers'])
        units = [random.choice(self.gene_pool['net_arch_units']) for _ in range(num_layers)]
        individual['net_arch'] = {'pi': units.copy(), 'vf': units.copy()}
        return individual

    def _create_initial_population(self) -> list:
        """Creates the first population of random individuals."""
        return [self._create_individual() for _ in range(self.population_size)]

    def _evaluate_population(self, population: list) -> list:
        """Trains each individual for a short period and gets its fitness."""
        fitness_scores = []
        for i, individual_config in enumerate(population):
            print(f"\n--- Evaluating Individual {i+1}/{self.population_size} ---")
            try:
                # Run the training pipeline with the custom config and short timesteps
                # The function returns the trained model and evaluation results
                _, eval_results, _ = run_complete_training_pipeline(
                    model_config=individual_config,
                    total_timesteps=config.OptimizerConfig.EVAL_TRAINING_TIMESTEPS,
                    is_optimization_run=True # A flag to suppress saving models
                )
                fitness = eval_results['avg_reward']
                print(f"Individual {i+1} Fitness (Avg Reward): {fitness:.2f}")
                fitness_scores.append(fitness)
            except Exception as e:
                print(f"Error evaluating individual {i+1}: {e}. Assigning poor fitness.")
                fitness_scores.append(-np.inf) # Very bad score for failed runs
        return fitness_scores

    def _selection(self, population: list, fitness: list) -> list:
        """Selects the best individuals (elites) to be parents."""
        sorted_indices = np.argsort(fitness)[::-1] # Sort descending
        elites = [population[i] for i in sorted_indices[:self.n_elites]]
        return elites

    def _crossover(self, parent1: dict, parent2: dict) -> dict:
        """Creates a child by mixing genes from two parents."""
        child = {}
        for key in parent1:
            # For network architecture, randomly pick one parent's arch
            if key == 'net_arch':
                child[key] = random.choice([parent1[key], parent2[key]])
            else:
                # For other params, average them or pick one
                child[key] = (parent1[key] + parent2[key]) / 2 if isinstance(parent1[key], float) else random.choice([parent1[key], parent2[key]])
        return child

    def _mutate(self, individual: dict) -> dict:
        """Randomly alters some genes of an individual."""
        mutated_individual = individual.copy()
        if random.random() < self.mutation_rate:
            mutated_individual['learning_rate'] = random.uniform(*self.gene_pool['learning_rate'])
        if random.random() < self.mutation_rate:
            mutated_individual['gamma'] = random.uniform(*self.gene_pool['gamma'])
        # Could add more mutations here
        return mutated_individual

    def run(self):
        """Runs the main genetic algorithm loop."""
        print("Starting genetic algorithm for hyperparameter optimization.")
        population = self._create_initial_population()

        for gen in range(self.n_generations):
            print(f"\n{'='*20} GENERATION {gen+1}/{self.n_generations} {'='*20}")
            
            # 1. Evaluate current population
            fitness = self._evaluate_population(population)

            # 2. Select the best performers
            elites = self._selection(population, fitness)
            
            # Print best result of the generation
            best_fitness_this_gen = max(fitness)
            best_individual_this_gen = population[np.argmax(fitness)]
            print(f"\n--- Gen {gen+1} Summary ---")
            print(f"Best Fitness: {best_fitness_this_gen:.2f}")
            print(f"Best Hyperparameters: {best_individual_this_gen}")
            
            # 3. Create the next generation
            next_population = elites.copy() # Carry over elites directly
            while len(next_population) < self.population_size:
                parent1, parent2 = random.choices(elites, k=2)
                child = self._crossover(parent1, parent2)
                child = self._mutate(child)
                next_population.append(child)
            
            population = next_population

        # Final evaluation
        print("\n--- Final Evaluation of Last Generation ---")
        final_fitness = self._evaluate_population(population)
        best_fitness_overall = max(final_fitness)
        best_individual_overall = population[np.argmax(final_fitness)]

        print("\n" + "="*50)
        print("OPTIMIZATION COMPLETE")
        print(f"Best fitness found: {best_fitness_overall:.2f}")
        print("Best hyperparameter configuration:")
        print(yaml.dump({'best_model_found': best_individual_overall}, default_flow_style=False))
        print("="*50)
        print("You can now copy this configuration into your `model_architectures.yaml` file.")


if __name__ == '__main__':
    # Ensure a clean slate for models created during optimization
    if os.path.exists(config.MODELS_DIR):
        print("Clearing previous optimization models...")
        for item in os.listdir(config.MODELS_DIR):
            item_path = os.path.join(config.MODELS_DIR, item)
            if os.path.isdir(item_path):
                rmtree(item_path)

    optimizer = GeneticOptimizer()
    optimizer.run()
