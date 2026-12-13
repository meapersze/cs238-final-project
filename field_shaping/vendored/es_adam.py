"""
RFC

Usage Example:
    setup_fn = # Define function that will output an environment of the correct dimensions
    reward_fn = # Define a function that takes an em.Environment object and outputs a scalar reward

    agent = ESAgentAdam(setup_fn=setup_fn, reward_fn=reward_fn, N=10, sigma=0.1)

    for n in range(100):
        agent.adam_step()
    
    env = agent.get_env()



Initialization parameters
=========================

setup_fn,                  # How to setup the environment
reward_fn,                 # How to evaluate the environment
batch_size : int  =10,     # Hyperparameter - how many separate environment instances should be explored for update
sigma      : float=5.7,    # Hyperparameter - standard deviation of perturbation normal distribution
sigma_decay: float=0.999,  # Hyperparameter - how much to reduce sigma per update step
eta        : float=0.2,    # Hyperparameter - learning rate for update
beta1      : float=0.9,    # Hyperparameter - Adam optimizer parameter
beta2      : float=0.999,  # Hyperparameter - Adam optimizer parameter
eps        : float=1e-8,   # Hyperparameter - Adam optimizer parameter
seed       : int  =42,     # Random seed for reproducibility
logfile    : str  =None    # Path to log file


Class methods
=============

sample_perturbations(self, n: int, n_perturbations: int)

@staticmethod
perturb_rods(setup_fn, new_theta, reward_fn)

center_ranks(self, rewards)

estimate_gradient(self, weights, perturbations)

adam_update(self, grad, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8)

adam_step(self)


Design Choices & Justifications
===============================

1. setup_fn()
    The user must define a function that outputs an environment of the correct dimensions it
    and initializes it as the user would like the initial initialization to be done. This allows
    for efficient parallelization since workers do not need to sync data amongst each other, they
    will just build the environment themselves.

    Note: This is a bit of a bandaid on the fact that the environment object has some inconvenient
    functionality when it comes to efficient training. This setup_fn strategy is likely to be changed 
    when the environment object gets updated, but for now, this is a convenient fix.

2. reward_fn()
    The user must define a metric to evaluate the learned environment. It should map an em.Environment
    object to a scalar value. The user can assume the environment has been initialized. This is an
    easy and clean way to influence learning.

3. Learning algorithm
    Here, we employ an evolutionary strategy with centered gradient approximation and Adam optimizer.
    This is the algorithm that originally succeeded in our original experiments, but tailored to our
    more well-behaved em.Environment object. There are several algorithm-specific hyperparameters:

    batch_size : int
    * A larger value will ensure a smoother gradient but also make each Adam step more expensive

    sigma      : float
    * roughly 68% of parameter deviations sampled will fall within [-sigma, sigma],
    * roughly 95% will fall within [-2*sigma, 2*sigma], roughly 99.7% will fall within [-3*sigma, 3*sigma]

    sigma_decay: float
    * The rate at which sigma decays over time. A rate of 1 means no decay occurs. A rate over 1 means variability increases
    * towards infinity per Adam step. A rate less than 1 means variability decreases towards 0 per Adam step

    eta        : float 
    * The factor to which to weigh gradient updates

    beta1      : float  
    * Controls the decay rate for the first moment estimate. A higher rate means the optimizer will give more
    * weight to previous gradients. A lower rate means the optimizer will forget more of past gradients

    beta2      : float
    * Controls the decay rate for the second moment estimate. A higher rate means the optimizer will give more
    * weight to previous squared gradients.

    eps        : float
    * A small value to ensure that the optimizer does not divide by zero

    Many of the default values for the initialziation are standards of Adam; however, the defaults for 
    {batch_size}, {sigma}, and {eta} are not necessarily recommended since they are typically best
    tuned to the specific problem of interest. As an example, {eta} (the learning rate) may be smaller
    for parameters ranged between 0 and 1; however, if the range of the parameters is between say 1 and 20,
    a more aggressive learning rate may be necessary to accomodate for the difference in measure of the
    intervals. Roughly, here are interpretations of these hyperparameters

    
    
"""
import numpy as np
import phos_simulation as phos
import joblib


def extract_theta_from_env(env):
    num_rods_x = env.grid.num_rods_x
    num_rods_y = env.grid.num_rods_y
    theta = np.zeros(num_rods_x * num_rods_y)

    curr_idx = 0
    for y in range(1, num_rods_y + 1):
        for x in range(1, num_rods_x + 1):
            theta[curr_idx] = env.grid.rods[(x, y)].permittivity
            curr_idx += 1

    return theta


def inject_theta_into_env(env, theta):
    num_rods_x = env.grid.num_rods_x
    num_rods_y = env.grid.num_rods_y

    curr_idx = 0
    for y in range(1, num_rods_y + 1):
        for x in range(1, num_rods_x + 1):
            env.grid.rods[(x, y)].permittivity = theta[curr_idx]
            curr_idx += 1

    return env


class ESAgentAdam:
    def __init__(self,
                 setup_fn,
                 reward_fn,
                 batch_size : int  =10,
                 sigma      : float=5.7,
                 sigma_decay: float=0.999,
                 eta        : float=0.2,
                 beta1      : float=0.9,
                 beta2      : float=0.999,
                 eps        : float=1e-8,
                 seed       : int  =42,
                 logfile    : str  =None):

        
        self.reward_fn = reward_fn
        self.setup_fn = setup_fn
        self.batch_size = batch_size
        self.sigma = sigma
        self.sigma_decay = sigma_decay

        self.env = setup_fn()

        self.grid_x = self.env.grid.num_rods_x
        self.grid_y = self.env.grid.num_rods_y

        # Set numpy rng with seed 
        self.rng = np.random.default_rng(seed)

        self.theta = extract_theta_from_env(self.env)
        self.theta_dim = self.grid_x * self.grid_y

        self.best_theta  = self.theta
        self.best_reward = self.reward_fn(self.env)

        self.m = np.zeros(self.theta_dim)
        self.v = np.zeros(self.theta_dim)
        self.t = 1

        self.eta = eta
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps

        log_msg = ""
        log_msg += f"Environment dimensions: ({self.grid_x}, {self.grid_y})\n"
        log_msg += f"Batch size: {self.batch_size}\n"
        log_msg += f"Sigma: {self.sigma}\n"
        log_msg += f"Sigma decay: {self.sigma_decay}\n"
        log_msg += f"Learning rate: {self.eta}\n"
        log_msg += f"Beta1: {self.beta1}\n"
        log_msg += f"Beta2: {self.beta2}\n"
        log_msg += f"Epsilon: {self.eps}\n"
        log_msg += f"Seed: {seed}\n"

        if logfile:
            with open(logfile, "a") as f:
                f.write(log_msg)
        else:
            print(log_msg, flush=True)


    def sample_perturbations(self, n: int, n_perturbations: int):
        """
        
        """
        deltas = self.rng.normal(
            loc=0.0,
            scale=self.sigma,
            size=(n, n_perturbations),
        )

        # Shape (n, n_perturbations)
        return deltas


    @staticmethod
    def perturb_rods(setup_fn, new_theta, reward_fn):
        """

        """
        # Reconstruct environment 
        env = setup_fn()

        # Select the environment that we will be changing
        inject_theta_into_env(env, new_theta)

        # After this updates have been completed, restamp them to the design region
        phos.update_grid_in_environment(env)
        
        # Evaluate environment configuration
        reward = reward_fn(env)
        return reward


    def center_ranks(self, rewards):
        if not np.all(np.isfinite(rewards)):
            raise ValueError("All rewards must be finite.")

        # If two rewards are equal, the stable sort preserves their relative order.
        order = np.argsort(rewards, kind="stable")
        ranks = np.empty(self.batch_size, dtype=float)
        ranks[order] = np.arange(self.batch_size) + 1

        if self.batch_size == 1:
            return np.ones(1)

        # Center the ranks around zero
        centered_ranks = ranks - (self.batch_size + 1) / 2
        return centered_ranks


    def estimate_gradient(self, weights, perturbations):
        result =  np.tensordot(weights, perturbations, axes=(0, 0)) / (self.batch_size * self.sigma)
        return result


    def adam_update(self, grad):
        beta1 = self.beta1
        beta2 = self.beta2
        eta = self.eta
        eps = self.eps

        m_new = beta1 * self.m + (1 - beta1) * grad
        v_new = beta2 * self.v + (1 - beta2) * (grad ** 2)
        self.m = m_new
        self.v = v_new

        m_hat = m_new / (1 - beta1 ** self.t)
        v_hat = v_new / (1 - beta2 ** self.t)

        theta = self.theta
        theta_new = theta + eta * m_hat / (np.sqrt(v_hat) + eps)
        theta_new = np.clip(theta_new, -5.25, 1.0)
        self.theta = theta_new
        inject_theta_into_env(self.env, theta_new) 
        phos.update_grid_in_environment(self.env)

        reward = self.reward_fn(self.env)
        if reward > self.best_reward:
            self.best_reward = reward
            self.best_theta = self.theta

        self.t += 1
        self.sigma = self.sigma * self.sigma_decay


    def adam_step(self):
        # Sample perturbations for the selected rods, number of perturbations should be equal to number of rods
        perturbations = self.sample_perturbations(n=self.batch_size, n_perturbations=self.theta_dim)
        new_thetas = perturbations + self.theta

        rewards = joblib.Parallel(n_jobs=-1)(
            joblib.delayed(ESAgentAdam.perturb_rods)(setup_fn=self.setup_fn, new_theta=new_thetas[nidx], reward_fn=self.reward_fn)
            for nidx in range(self.batch_size)
        )

        rewards = np.array(rewards)

        weights = self.center_ranks(rewards)
        g = self.estimate_gradient(weights, perturbations)
        self.adam_update(g)


    def get_env(self):
        env = self.setup_fn()
        inject_theta_into_env(env, self.theta)
        phos.update_grid_in_environment(env)
        return env


    def set_initial_configuration(self, option: str):
        if option == "random":
            self.theta = np.random.uniform(-5.25, 1.0, size=self.theta_dim)
        elif option == "zero":
            self.theta = np.zeros(self.theta_dim)
        elif option == "neg3":
            self.theta = -3 * np.ones(self.theta_dim)
        elif option == "one":
            self.theta = np.ones(self.theta_dim)
        else:
            raise ValueError(f"Unknown initialization option: {option}")
        self.best_theta = self.theta.copy()
        inject_theta_into_env(self.env, self.theta)
        phos.update_grid_in_environment(self.env)
        self.best_reward = self.reward_fn(self.env)