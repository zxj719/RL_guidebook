# Reinforcement Learning for Quadruped Robots: A Practical Guide

### From Zero to a Walking Robot — with Humor, Math, and a Real Project

*A beginner-friendly, technically comprehensive guide to training a Unitree Go2 quadruped robot using Reinforcement Learning, Isaac Lab, and PPO.*

---

**About This Book**

This is not your typical dry academic textbook. This is a guide written by someone who has actually done it — trained a simulated four-legged robot to walk, sprint, spin, and recover from being shoved — and wants to show you exactly how and why it works.

We'll use a real project as our running example: training a **Unitree Go2** quadruped robot inside **NVIDIA Isaac Lab**, a GPU-accelerated robotics simulator. By the time you finish this book, you will understand:

- What reinforcement learning is and why it matters
- The math behind the algorithm that makes it work (PPO)
- What the robot sees, does, and gets rewarded for
- How to run the training yourself on real hardware
- How to customize behaviors and push the boundaries
- What it takes to transfer a simulated policy to a real robot

Each chapter builds on the last. Code snippets come from actual files in our project. Every number you see — every reward weight, every hyperparameter — is real.

Let's begin.

---

## Table of Contents

1. [Welcome to the Robot Revolution — What Is RL and Why Should You Care?](#chapter-1)
2. [The Brain — PPO (Proximal Policy Optimization) Explained](#chapter-2)
3. [The Senses — Observations: What the Robot Perceives](#chapter-3)
4. [The Muscles — Actions: How the Robot Moves](#chapter-4)
5. [The Carrot and the Stick — Reward Engineering](#chapter-5)
6. [The Playground — Isaac Lab and GPU-Accelerated Simulation](#chapter-6)
7. [The Training Montage — Step-by-Step: From Zero to Walking](#chapter-7)
8. [Customization — Teaching Your Robot New Tricks](#chapter-8)
9. [The Reality Check — Sim-to-Real Transfer](#chapter-9)
10. [The Road Ahead — Where RL Robotics Is Going](#chapter-10)

---

<a name="chapter-1"></a>
# Chapter 1: Welcome to the Robot Revolution

*What Is RL and Why Should You Care?*

---

> "The question is not whether machines can think. The question is whether machines can learn to walk without falling on their face. Repeatedly."
> — Every robotics researcher, at some point

## 1.1 A Dog Named Go2

Imagine you just got a puppy. Not a real one — a robot puppy. Specifically, a **Unitree Go2**, a quadruped robot that stands about 40 cm tall, weighs 15 kg, and has 12 motorized joints (three per leg: hip, thigh, and calf).

Your puppy doesn't know how to walk. It doesn't know what "forward" means. It doesn't even know it has legs. All it knows is that it exists in a world where gravity pulls it down, the ground pushes back, and twelve motors can spin.

How do you teach it to walk?

**Option A: Program it by hand.**
You could write thousands of lines of code specifying exactly when each joint should move, at what angle, and how fast. Roboticists did this for decades. It works — sort of. But it's brittle. Change the surface from tile to grass, and your carefully tuned gait falls apart. Add a 2 kg backpack, and the robot tips over. Meet a curb, and game over.

**Option B: Let it learn.**
You could instead set up a training ground, define what "good behavior" looks like (moving forward without falling), and let the robot try millions of random things until it figures out what works.

This is **Reinforcement Learning** (RL), and it's how we trained our Go2.

## 1.2 The Five Characters of RL

Every RL story has the same cast of characters. Let's meet them through our dog-training analogy:

| RL Concept | Dog Training Analogy | Our Go2 Example |
|------------|---------------------|-----------------|
| **Agent** | The dog | The Go2 robot's neural network "brain" |
| **Environment** | The park, obstacles, weather | The physics simulator (Isaac Lab) |
| **State/Observation** | What the dog sees, feels, hears | 48 numbers: velocity, joint angles, gravity direction, etc. |
| **Action** | The dog's muscles moving | 12 numbers: target angle for each joint |
| **Reward** | Treats and scolding | A score: +1.5 for matching target velocity, -0.0002 for wasting energy, etc. |
| **Policy** | The dog's learned behavior | A neural network: observations in, actions out |
| **Episode** | One training session | 20 seconds of simulated walking (1000 time steps) |

Let's unpack each one.

### The Agent

The agent is the learner — the entity making decisions. In our case, it's not the physical robot itself but rather a **neural network** (a mathematical function with thousands of tunable parameters) that takes in observations and outputs actions.

Think of it as the dog's brain: a pattern-recognition machine that learns through experience.

### The Environment

The environment is everything the agent interacts with. For our Go2, the environment is a physics simulation — NVIDIA Isaac Lab running on a GPU, simulating gravity, friction, joint dynamics, and contact forces at 200 Hz (200 physics steps per second).

The beautiful thing about simulation is that we can run **4,096 environments in parallel**. Imagine 4,096 dogs all learning to walk simultaneously, each in their own private training ground. That's what our GPU does.

### State and Observation

At every moment, the agent needs to know "what's happening right now." In theory, the **state** is the complete, perfect description of the world. In practice, the agent only gets a partial, noisy **observation**.

Our Go2 gets a 48-dimensional observation vector (we'll decode it in Chapter 3):
- Its body velocity (am I moving forward? sideways? spinning?)
- Its joint positions and velocities (where are my legs?)
- The direction of gravity (am I tilted?)
- What velocity it's being asked to achieve (the "command")
- What it did last time step (its previous action)

What the robot does NOT know: where it is on the map, what the terrain looks like ahead (unless using a height scanner), or what other robots are doing.

### Action

The action is what the agent decides to do. For our Go2, an action is **12 numbers** — one target angle for each of the 12 joints. These get sent to PD controllers that generate the actual motor torques.

The key insight: the agent doesn't directly control torque. It says "I want this joint at 0.3 radians," and the low-level controller figures out how much force to apply. This is called **joint position control**, and it's much easier for RL to learn than raw torque control.

### Reward

The reward is the feedback signal — the "treat" or "scolding" that tells the agent how well it's doing. After every action, the environment computes a scalar reward.

Here's the critical insight that separates RL from the rest of machine learning: **the reward is sparse and delayed.** Unlike supervised learning, where you get the exact right answer for every input, in RL you just get a number. A positive number means "good, keep doing that." A negative number means "stop that." And sometimes, the consequences of an action don't show up until much later.

Our Go2's reward function has over 10 terms (Chapter 5 will cover them all), but the most important ones are:

```
Velocity tracking:   +1.5  (are you going where I told you?)
Orientation penalty:  -2.5  (are you standing upright?)
Torque penalty:       -0.0002  (are you wasting energy?)
Air time bonus:       +0.25  (are your feet spending time in the air — i.e., actually walking, not shuffling?)
```

Designing the reward function is an art. Too much reward for speed, and the robot learns to lunge forward and crash. Too much penalty for energy use, and it learns to stand perfectly still. Getting the balance right is called **reward engineering**, and it's one of the most important skills in RL robotics.

### Policy

The policy is the agent's strategy — a mapping from observations to actions. In our case, it's a **multilayer perceptron (MLP)** neural network with three hidden layers of 128 neurons each:

```
Observations (48 dims) → [128] → [128] → [128] → Actions (12 dims)
```

Before training, the policy outputs random garbage. After training, it outputs a coordinated, natural-looking walking gait. The transformation is remarkable — from chaos to locomotion, discovered entirely through trial and error.

### Episode

An episode is one complete run from start to finish. Our episodes last **20 simulated seconds** (1,000 time steps at 50 Hz control frequency). Each episode starts with the robot in a random position and orientation. If the robot falls over (its body touches the ground), the episode terminates early.

At the start of training, episodes are short — the robot falls almost immediately. By the end of training, the robot consistently survives the full 20 seconds.

## 1.3 The RL Loop

Here's how these pieces fit together in the core RL loop:

```
┌─────────────────────────────────────────────────────────────────┐
│                         THE RL LOOP                             │
│                                                                 │
│   ┌─────────┐   observation   ┌─────────────┐                  │
│   │         │ ──────────────→ │             │                  │
│   │  Env    │                 │   Policy    │                  │
│   │ (Isaac  │   action        │  (Neural    │                  │
│   │  Lab)   │ ←────────────── │   Network)  │                  │
│   │         │                 │             │                  │
│   └────┬────┘                 └──────┬──────┘                  │
│        │                             │                          │
│        │  reward                     │  update weights          │
│        │  (how good                  │  (learn from             │
│        │   was that?)                │   experience)            │
│        │                             │                          │
│        └─────────────────────────────┘                          │
│                                                                 │
│   Repeat millions of times across 4,096 parallel environments   │
└─────────────────────────────────────────────────────────────────┘
```

1. The environment gives the agent an observation.
2. The agent's policy selects an action.
3. The environment steps forward in time, applying the action.
4. The environment returns a reward and the next observation.
5. After collecting enough experience, the agent updates its policy to get more reward.
6. Repeat.

That's it. That's the whole game. Everything else — PPO, actor-critic networks, reward shaping, domain randomization — is about making this loop work efficiently and reliably.

## 1.4 Why RL, Not Traditional Control?

You might ask: if we already have classical control theory (PID controllers, model predictive control, trajectory optimization), why bother with RL?

The honest answer: for simple, well-understood tasks on flat ground, classical methods often work great. But RL shines when:

1. **The dynamics are complex.** A quadruped has 12 joints, nonlinear contact dynamics, and variable terrain. Writing the equations of motion by hand is technically possible but extraordinarily difficult.

2. **Robustness matters.** An RL policy trained with domain randomization (random pushes, random terrain, random mass) learns to handle situations it has never explicitly seen before.

3. **You want emergent behavior.** Nobody told our Go2 to use a trotting gait. Nobody specified the phase relationship between its legs. It discovered these patterns on its own because they work.

4. **The environment changes.** Add a backpack? Change the floor? Push the robot? An RL policy handles it. A hand-tuned controller needs re-tuning.

## 1.5 A Brief History: How We Got Here

The story of RL in robotics is surprisingly recent:

| Year | Milestone |
|------|-----------|
| 1992 | Gerald Tesauro trains **TD-Gammon**, a neural network that learns to play backgammon at expert level through self-play. One of the first demonstrations that RL + neural networks can learn complex strategies. |
| 2013 | DeepMind publishes **"Playing Atari with Deep Reinforcement Learning"** — a single algorithm (DQN) learns to play 49 different Atari games from raw pixels. The deep RL revolution begins. |
| 2015 | **AlphaGo** defeats a professional Go player for the first time. RL scales to problems once thought impossible for machines. |
| 2017 | John Schulman (OpenAI) publishes **Proximal Policy Optimization (PPO)**. It becomes the workhorse algorithm for RL in robotics due to its stability and simplicity. This is the algorithm we use. |
| 2019 | ETH Zurich demonstrates **ANYmal** doing parkour in simulation using RL, then transfers the policy to the real robot. The sim-to-real paradigm is validated. |
| 2021 | NVIDIA releases **Isaac Gym**, enabling GPU-accelerated parallel simulation for RL. Training time drops from days to minutes. A landmark paper shows a humanoid learning to walk in 20 minutes. |
| 2022 | **Unitree** releases the Go1/Go2 quadrupeds at consumer-accessible prices, democratizing legged robotics research. |
| 2023 | ETH Zurich's **DreamWaQ** demonstrates a Go1 navigating diverse outdoor terrains using only proprioception (no cameras). |
| 2024 | Isaac Lab (successor to Isaac Gym) is released as an open-source framework, combining Isaac Sim's high-fidelity rendering with GPU-parallel RL training. This is what we use. |
| 2025 | NVIDIA announces the **Newton** physics engine — 152x faster than real-time for articulated body simulation. The future is accelerating. |

The trend is clear: RL for robotics is moving from "research curiosity" to "standard engineering practice." And the Unitree Go2 + Isaac Lab stack is one of the most accessible entry points.

## 1.6 What Makes Our Project Special

In this book, we don't just talk about RL in the abstract. We have a real, working project:

- **Hardware**: NVIDIA Jetson Orin Thor with 94 GB GPU memory
- **Simulator**: Isaac Lab 0.54.3 on Isaac Sim 5.1.0.0
- **Robot**: Unitree Go2 quadruped (simulated)
- **Algorithm**: PPO via RSL-RL library
- **Results**: Reward improved from -0.53 to +34.9 in 300 iterations (~5 minutes)
- **Custom behaviors**: Sprint mode (3 m/s), Agile mode (fast spinning), Tough mode (push recovery)

Every code snippet, every number, every graph in this book comes from this project. You can reproduce every result.

## 1.7 The Road Map

Here's what's coming:

- **Chapter 2** explains the algorithm: PPO, the "brain" that converts experience into better behavior.
- **Chapter 3** dives into observations: the 48 numbers that tell the robot about its world.
- **Chapter 4** covers actions: how 12 numbers become leg movements.
- **Chapter 5** is about rewards: the art and science of defining "good behavior."
- **Chapter 6** explains the simulator: Isaac Lab and why GPUs change everything.
- **Chapter 7** is a hands-on walkthrough: from installation to a walking robot.
- **Chapter 8** shows customization: how we trained Sprint, Agile, and Tough modes.
- **Chapter 9** confronts the hard problem: making it work on a real robot.
- **Chapter 10** looks ahead: where this field is going.

---

**Reflection: Chapter 1**

If there's one thing to take away from this chapter, it's this: reinforcement learning is fundamentally about learning from consequences. The agent acts, the world responds, and the agent adjusts. No human ever told the Go2 how to walk. We told it what "good" and "bad" look like, gave it a playground, and let it figure out the rest.

This is both the beauty and the challenge of RL. The beauty is in the emergent behavior — gaits, recovery strategies, and movement patterns that no human designed. The challenge is in everything else: defining the right rewards, simulating the world accurately enough, and making it all work at scale.

Let's dig into the "everything else."

---

<a name="chapter-2"></a>
# Chapter 2: The Brain — PPO (Proximal Policy Optimization) Explained

*How Our Robot Learns from Experience*

---

> "If PPO were a person, it would be the cautious friend who says 'let's not change too much at once' — and somehow ends up being right every time."

## 2.1 The Learning Problem

Let's be precise about what we're trying to do.

We have a policy — a neural network parameterized by weights θ — that maps observations to actions:

```
π_θ(observation) → action
```

We want to find the weights θ that maximize the **expected cumulative reward** over an episode:

```
J(θ) = E[Σ_t γ^t · r_t]
```

Where:
- `r_t` is the reward at time step t
- `γ` (gamma) is the **discount factor** (0.99 in our case), which makes future rewards slightly less valuable than immediate ones
- The expectation E is over all possible trajectories (sequences of states and actions)

This is an optimization problem. But unlike supervised learning, we can't compute gradients directly — we don't know the "correct" action for each observation. We only know whether the reward went up or down.

## 2.2 The Evolution: From REINFORCE to PPO

To understand PPO, it helps to see where it came from.

### REINFORCE (1992): The Grandfather

The simplest policy gradient algorithm. Collect a trajectory, compute the total reward, and update the policy to make high-reward actions more likely:

```
∇_θ J ≈ Σ_t ∇_θ log π_θ(a_t | s_t) · R_t
```

In English: "If an action led to a good outcome, increase its probability. If it led to a bad outcome, decrease it."

**The problem:** Enormous variance. One lucky episode could send the policy wildly off course. Training is slow and unstable.

### Actor-Critic (2000s): Divide and Conquer

Split the brain into two parts:
- **Actor**: The policy network. Decides what to do.
- **Critic**: The value network. Estimates how good the current state is.

Instead of using the raw reward `R_t`, we use the **advantage** `A_t` — how much better this action was compared to what we expected:

```
A_t = r_t + γ · V(s_{t+1}) - V(s_t)
```

If the advantage is positive, the action was better than expected. If negative, worse than expected. This dramatically reduces variance.

### TRPO (2015): Don't Wreck the Policy

Trust Region Policy Optimization added a crucial insight: **don't change the policy too much in one update.** Large updates can be catastrophic — a tiny change in the wrong direction, and the robot that was learning to walk suddenly starts doing backflips into the ground.

TRPO constrains the update so that the new policy stays "close" to the old one (measured by KL divergence). It works beautifully but is complex to implement.

### PPO (2017): The Sweet Spot

John Schulman at OpenAI proposed a simpler alternative: instead of enforcing a hard constraint, just **clip** the policy update to prevent it from going too far.

This is PPO, and it's what we use. Let's look at the actual math.

## 2.3 The PPO Algorithm

### The Objective Function

PPO optimizes a "clipped surrogate objective":

```
L_CLIP(θ) = E_t [min(r_t(θ) · A_t, clip(r_t(θ), 1-ε, 1+ε) · A_t)]
```

Let's decode this:

- `r_t(θ) = π_θ(a_t|s_t) / π_θ_old(a_t|s_t)` — the **probability ratio**. How much more (or less) likely the new policy makes this action compared to the old policy.
- `A_t` — the **advantage**. How much better this action was compared to the average.
- `ε` — the **clip parameter** (0.2 in our case). The maximum allowed change.
- `clip(r_t(θ), 1-ε, 1+ε)` — forces the ratio to stay between 0.8 and 1.2.
- `min(...)` — takes the more pessimistic estimate, preventing overly optimistic updates.

**The intuition:** Imagine the new policy wants to make a good action 5x more likely (r = 5.0). PPO says "whoa, that's too aggressive — let's cap it at 1.2x." This prevents the policy from overreacting to a single batch of data.

Similarly, if the new policy wants to make a bad action much less likely (r = 0.01), PPO clips it to 0.8, preventing the policy from becoming too confident in its judgment of a single experience.

### Visualizing the Clipping

```
        Loss contribution
            ▲
            │           ╱ Unclipped (would go higher)
            │         ╱
            │       ╱
            │     ╱─────────── Clipped (capped at 1+ε)
            │   ╱
            │ ╱
   ─────────┼────────────────────→ Probability ratio r(θ)
            │        1-ε    1    1+ε
            │
            │  When advantage A > 0 (good actions):
            │  The loss is clipped so the ratio
            │  cannot exceed 1+ε = 1.2
```

When the advantage is positive (the action was good), the objective increases as the probability ratio increases — but only up to 1 + ε. Beyond that, it's flat. This means PPO has no incentive to push the ratio beyond 1.2, even if the data suggests it should.

When the advantage is negative (the action was bad), the objective increases as the probability ratio decreases — but only down to 1 - ε. This prevents the policy from becoming too aggressively different from the old one.

## 2.4 Actor-Critic Architecture in Our Go2

Our Go2's "brain" consists of two neural networks:

```
                    ┌───────────────────────────────────────┐
                    │         ACTOR (Policy)                 │
                    │                                        │
  Observations ────→│  [48] → 128 → 128 → 128 → [12]       │───→ Actions
  (48 dims)         │       (ELU)  (ELU)  (ELU)             │   (12 joint targets)
                    └───────────────────────────────────────┘

                    ┌───────────────────────────────────────┐
                    │        CRITIC (Value)                  │
                    │                                        │
  Observations ────→│  [48] → 128 → 128 → 128 → [1]        │───→ Value estimate
  (48 dims)         │       (ELU)  (ELU)  (ELU)             │   (scalar)
                    └───────────────────────────────────────┘
```

From our actual PPO config (`rsl_rl_ppo_cfg.py`):

```python
policy = RslRlPpoActorCriticCfg(
    init_noise_std=1.0,              # Initial exploration noise
    actor_hidden_dims=[128, 128, 128],  # Actor architecture
    critic_hidden_dims=[128, 128, 128], # Critic architecture
    activation="elu",                # ELU activation function
)
```

**The Actor** takes 48 observation values and outputs 12 action values (one per joint). During training, Gaussian noise is added to encourage exploration. The standard deviation of this noise (`init_noise_std=1.0`) starts high and gradually decreases as the policy improves.

**The Critic** takes the same 48 observations and outputs a single number: the **value** — an estimate of how much total future reward the agent can expect from this state. The critic is only used during training (to compute advantages) and is discarded at deployment.

**Why ELU?** The ELU (Exponential Linear Unit) activation function:
```
ELU(x) = x           if x > 0
          α(e^x - 1)  if x ≤ 0  (typically α = 1)
```
Unlike ReLU, ELU has non-zero gradients for negative inputs, which helps prevent "dead neurons" — a common problem in deep RL.

## 2.5 Our Hyperparameters Decoded

Here's the complete PPO configuration from our project, with explanations:

```python
algorithm = RslRlPpoAlgorithmCfg(
    value_loss_coef=1.0,          # Weight of critic loss vs. actor loss
    use_clipped_value_loss=True,  # Also clip the critic updates
    clip_param=0.2,               # ε — the clipping range
    entropy_coef=0.01,            # Reward for exploration (randomness)
    num_learning_epochs=5,        # Passes through the data per update
    num_mini_batches=4,           # Split data into 4 mini-batches
    learning_rate=1.0e-3,         # Step size for gradient descent
    schedule="adaptive",          # Adjust LR based on KL divergence
    gamma=0.99,                   # Discount factor for future rewards
    lam=0.95,                     # λ for GAE (advantage estimation)
    desired_kl=0.01,              # Target KL divergence
    max_grad_norm=1.0,            # Gradient clipping for stability
)
```

Let's break down the most important ones:

### `clip_param = 0.2`

This is the ε in the clipping formula. It means the new policy can make any action at most 20% more or less likely than the old policy. This is the central mechanism of PPO's stability.

### `gamma = 0.99`

The discount factor. A reward of 1.0 received 100 steps in the future is worth `0.99^100 = 0.366` today. This encourages the agent to value immediate rewards slightly more than distant ones.

Why 0.99 and not 1.0? With γ = 1.0, the agent would value a reward in 10,000 steps just as much as a reward right now. This makes learning very slow because the signal gets diluted across time.

### `lam = 0.95` (GAE Lambda)

This controls the bias-variance tradeoff in advantage estimation using **Generalized Advantage Estimation (GAE)**:
- λ = 0: Pure one-step advantage. Low variance but high bias (might not capture long-term effects).
- λ = 1: Pure Monte Carlo return. Low bias but high variance (noisy).
- λ = 0.95: A good balance. Mostly relies on the value function but also considers multi-step returns.

### `learning_rate = 1e-3` with `schedule = "adaptive"`

The learning rate starts at 0.001 and adjusts automatically. If the KL divergence between old and new policies exceeds `desired_kl = 0.01`, the learning rate decreases. If it's too small, the learning rate increases. This adaptive schedule is one of the secret ingredients that makes PPO stable.

### `entropy_coef = 0.01`

A small bonus for maintaining randomness in the policy. Without this, the policy might converge too quickly to a suboptimal solution. The entropy bonus says: "try to keep your options open." It's like telling the dog "occasionally try something weird — you might discover a better way."

### `num_learning_epochs = 5` and `num_mini_batches = 4`

After collecting data, PPO reuses it 5 times (epochs), split into 4 mini-batches. This is more data-efficient than using each experience only once, but the clipping ensures we don't overfit to old data.

## 2.6 The Training Loop in Detail

Here's what happens during each PPO update in our Go2 training:

```
FOR each iteration (0 to 299):
│
├── 1. COLLECT EXPERIENCE
│   │   Run the current policy in 4,096 parallel environments
│   │   for 24 steps each (num_steps_per_env = 24)
│   │   → 4,096 × 24 = 98,304 transitions per iteration
│   │
│   │   Each transition: (observation, action, reward, next_obs, done)
│
├── 2. COMPUTE ADVANTAGES
│   │   For each transition, compute:
│   │   A_t = δ_t + (γλ)δ_{t+1} + (γλ)²δ_{t+2} + ...
│   │   where δ_t = r_t + γV(s_{t+1}) - V(s_t)
│   │
│   │   This is GAE — Generalized Advantage Estimation
│
├── 3. UPDATE POLICY (5 epochs × 4 mini-batches = 20 gradient steps)
│   │   For each mini-batch:
│   │   - Compute probability ratio r(θ)
│   │   - Compute clipped surrogate objective L_CLIP
│   │   - Compute value loss (critic update)
│   │   - Compute entropy bonus
│   │   - Total loss = -L_CLIP + value_loss_coef × value_loss - entropy_coef × entropy
│   │   - Backpropagate and update weights
│   │   - Clip gradients to max_grad_norm = 1.0
│
├── 4. ADJUST LEARNING RATE
│   │   Compute KL divergence between old and new policy
│   │   If KL > 2 × desired_kl: decrease LR
│   │   If KL < desired_kl / 2: increase LR
│
└── 5. LOG AND SAVE
    │   Log mean reward, episode length, losses to TensorBoard
    │   Save model checkpoint every 50 iterations
```

### The Numbers

For our Go2 flat terrain training with 300 iterations:
- **Total transitions**: 300 × 98,304 = **29,491,200** (nearly 30 million experiences!)
- **Total gradient steps**: 300 × 20 = **6,000** weight updates
- **Wall-clock time**: ~5 minutes on Jetson Orin Thor
- **Result**: Reward improved from -0.53 to +34.9

That's roughly 6 million transitions per minute, or 100,000 per second. This is the power of GPU-parallel simulation.

## 2.7 Why PPO Dominates Robotics

PPO is not the newest or most sample-efficient algorithm. So why does nearly every robotics lab use it?

1. **Stability.** PPO almost never catastrophically fails. The clipping mechanism ensures incremental progress. In robotics, a training run takes hours — you can't afford to have it blow up at iteration 200.

2. **Simplicity.** Compared to TRPO (which requires solving a constrained optimization problem with conjugate gradients), PPO is just a few lines of modified gradient descent. Easier to implement, debug, and tune.

3. **Scalability.** PPO is trivially parallelizable. Run 4,096 environments in parallel, collect data, update. It was practically designed for GPU-accelerated simulation.

4. **Generality.** The same PPO hyperparameters often work across different robots and tasks. Our flat and rough terrain configs use the same PPO settings — only the network size differs.

5. **Community.** Because everyone uses PPO, there are countless implementations, tutorials, and pre-tuned hyperparameters. When ETH Zurich trains ANYmal, they use PPO. When NVIDIA demonstrates humanoid walking, they use PPO. When we train Go2, we use PPO.

As Schulman himself has said: PPO is "the algorithm that's good enough." It may not be the theoretical optimum, but it works reliably across a vast range of problems.

## 2.8 A Note on Exploration vs. Exploitation

There's a fundamental tension in RL: should the agent **explore** (try new things to potentially discover better strategies) or **exploit** (stick with what's currently working)?

In PPO, exploration is managed through:
1. **Gaussian noise** on actions: `init_noise_std=1.0` starts high and can decrease
2. **Entropy bonus** (`entropy_coef=0.01`): explicitly rewards randomness
3. **The clipping itself**: by preventing drastic policy changes, it implicitly maintains some level of exploration (the policy can't collapse to a single deterministic action overnight)

At the start of training, the policy is almost random — all exploration, no exploitation. As training progresses, the noise decreases and the policy becomes more deterministic — exploitation dominates. The transition is gradual and automatic.

---

**Reflection: Chapter 2**

PPO is elegant in its simplicity. The entire algorithm boils down to: "collect experience, compute advantages, update the policy, but don't change too much." The clipping mechanism is the key innovation — a simple, computationally cheap way to prevent the policy from going off the rails.

If you remember one thing from this chapter: **PPO is cautious by design.** It takes small, conservative steps, which means it's slow but steady. For robotics, where a bad policy can mean a broken robot (or a simulated one that ragdolls into the floor), this caution is a feature, not a bug.

Next, let's look at what the robot actually perceives.

---

<a name="chapter-3"></a>
# Chapter 3: The Senses — Observations: What the Robot Perceives

*The 48 Numbers That Define the Robot's World*

---

> "Imagine trying to walk blindfolded, with earplugs, and someone occasionally telling you 48 numbers about your body. That's what it's like to be a quadruped RL agent."

## 3.1 The Observation Vector

Every 0.02 seconds (50 Hz control frequency), our Go2 receives an observation — a vector of numbers that describes its current state. This is the only information the policy has to work with. No cameras, no maps, no global position — just numbers.

For flat terrain training, the observation vector has **48 dimensions**. Let's decode it completely.

From `velocity_env_cfg.py`, our observation group:

```python
class PolicyCfg(ObsGroup):
    base_lin_vel = ObsTerm(func=mdp.base_lin_vel,
                           noise=Unoise(n_min=-0.1, n_max=0.1))
    base_ang_vel = ObsTerm(func=mdp.base_ang_vel,
                           noise=Unoise(n_min=-0.2, n_max=0.2))
    projected_gravity = ObsTerm(func=mdp.projected_gravity,
                                noise=Unoise(n_min=-0.05, n_max=0.05))
    velocity_commands = ObsTerm(func=mdp.generated_commands,
                                params={"command_name": "base_velocity"})
    joint_pos = ObsTerm(func=mdp.joint_pos_rel,
                         noise=Unoise(n_min=-0.01, n_max=0.01))
    joint_vel = ObsTerm(func=mdp.joint_vel_rel,
                         noise=Unoise(n_min=-1.5, n_max=1.5))
    actions = ObsTerm(func=mdp.last_action)
```

### The Complete Breakdown

```
Index  │ Name                │ Dims │ Range (typical)    │ What It Means
───────┼─────────────────────┼──────┼────────────────────┼──────────────────────────
 0-2   │ base_lin_vel        │  3   │ -3 to +3 m/s       │ Body velocity (x, y, z)
 3-5   │ base_ang_vel        │  3   │ -3 to +3 rad/s     │ Body angular velocity (roll, pitch, yaw)
 6-8   │ projected_gravity   │  3   │ -1 to +1           │ Gravity direction in body frame
 9-12  │ velocity_commands   │  4   │ varies              │ Target velocity command (vx, vy, ωz, heading)
13-24  │ joint_pos           │ 12   │ -π to +π rad        │ Joint angles (relative to default)
25-36  │ joint_vel           │ 12   │ -20 to +20 rad/s    │ Joint velocities
37-48  │ last_action         │ 12   │ -1 to +1            │ Previous action (for smoothness)
───────┴─────────────────────┴──────┴────────────────────┴──────────────────────────
                                48 total dimensions
```

Let's explore each group.

## 3.2 Body Velocity (Indices 0-2): "How Fast Am I Going?"

```
base_lin_vel = [vx, vy, vz]
```

- `vx`: Forward/backward velocity in the robot's body frame
- `vy`: Left/right velocity
- `vz`: Up/down velocity

These are measured in the robot's **local frame**, not the world frame. If the robot is rotated 90 degrees, "forward" for the robot is "sideways" in the world.

**Noise**: ±0.1 m/s additive uniform noise is applied during training. This simulates real IMU measurement noise and makes the policy robust to sensor imperfection.

**Why it matters**: The robot needs to know how fast it's moving to track the velocity command. Without this, it's flying blind.

## 3.3 Angular Velocity (Indices 3-5): "Am I Spinning?"

```
base_ang_vel = [ωx, ωy, ωz]
```

- `ωx`: Roll rate (tilting sideways)
- `ωy`: Pitch rate (tilting forward/backward)
- `ωz`: Yaw rate (spinning)

**Noise**: ±0.2 rad/s — more noise than linear velocity because angular rate gyroscopes are typically noisier in real hardware.

**Why it matters**: If the robot is rolling to one side, it needs to know so it can correct. This is essential for balance.

## 3.4 Projected Gravity (Indices 6-8): "Which Way Is Down?"

```
projected_gravity = [gx, gy, gz]
```

This is the gravity vector (0, 0, -1) projected into the robot's body frame. When the robot is perfectly level:
- `gx = 0` (no gravity component in the forward direction)
- `gy = 0` (no gravity component sideways)
- `gz = -1` (gravity points straight down)

When the robot tilts:
- `gz` approaches 0 (if the robot is on its side, gravity is perpendicular to "down" in the body frame)
- `gx` or `gy` become non-zero

**Why it matters**: This is the robot's sense of balance — its "inner ear." Without it, the robot can't tell if it's standing upright or about to topple over.

**Noise**: ±0.05 — relatively low, because real IMUs (inertial measurement units) can estimate gravity direction fairly accurately.

## 3.5 Velocity Commands (Indices 9-12): "Where Should I Go?"

```
velocity_commands = [vx_cmd, vy_cmd, ωz_cmd, heading_cmd]
```

This is the "order" from the high-level controller:
- `vx_cmd`: Desired forward/backward speed
- `vy_cmd`: Desired sideways speed
- `ωz_cmd`: Desired yaw rate
- `heading_cmd`: Desired heading direction

During training, commands are **randomly generated** and **resampled** every 10 seconds:

```python
base_velocity = mdp.UniformVelocityCommandCfg(
    resampling_time_range=(10.0, 10.0),  # New command every 10s
    ranges=mdp.UniformVelocityCommandCfg.Ranges(
        lin_vel_x=(-1.0, 1.0),    # -1 to +1 m/s forward/back
        lin_vel_y=(-1.0, 1.0),    # -1 to +1 m/s sideways
        ang_vel_z=(-1.0, 1.0),    # -1 to +1 rad/s turning
        heading=(-π, π),           # Any heading direction
    ),
)
```

**Why it matters**: This is the "task" — the robot's goal. Without it, the robot doesn't know what it's supposed to do. The reward function compares the robot's actual velocity to these commands.

## 3.6 Joint Positions (Indices 13-24): "Where Are My Legs?"

```
joint_pos = [12 values, one per joint]
```

These are the **relative** joint positions — the difference between current angle and default angle. The 12 joints, in order:

```
Joint  │ Leg              │ Type    │ What It Does
───────┼──────────────────┼─────────┼──────────────────────────
  0    │ Front-Left Hip   │ Abduction│ Spreads/closes leg
  1    │ Front-Left Thigh │ Flexion  │ Swings leg forward/back
  2    │ Front-Left Calf  │ Extension│ Extends/bends knee
  3    │ Front-Right Hip  │ Abduction│ Spreads/closes leg
  4    │ Front-Right Thigh│ Flexion  │ Swings leg forward/back
  5    │ Front-Right Calf │ Extension│ Extends/bends knee
  6    │ Rear-Left Hip    │ Abduction│ Spreads/closes leg
  7    │ Rear-Left Thigh  │ Flexion  │ Swings leg forward/back
  8    │ Rear-Left Calf   │ Extension│ Extends/bends knee
  9    │ Rear-Right Hip   │ Abduction│ Spreads/closes leg
 10    │ Rear-Right Thigh │ Flexion  │ Swings leg forward/back
 11    │ Rear-Right Calf  │ Extension│ Extends/bends knee
```

**Noise**: ±0.01 radians (~0.6 degrees) — very small, because joint encoders are typically very accurate.

**Why it matters**: Proprioception — the robot's sense of its own body configuration. Without this, the robot doesn't know where its legs are.

## 3.7 Joint Velocities (Indices 25-36): "How Fast Are My Legs Moving?"

```
joint_vel = [12 values, one per joint]
```

Same ordering as joint positions, but measuring angular velocity in rad/s.

**Noise**: ±1.5 rad/s — much noisier than position, because velocity is harder to measure accurately on real hardware (often estimated by differentiating position, which amplifies noise).

**Why it matters**: The robot needs to know the velocity of its joints to control them smoothly. If a leg is already swinging forward fast, the action should be different than if it's stationary.

## 3.8 Last Action (Indices 37-48): "What Did I Just Do?"

```
last_action = [12 values, one per joint]
```

The action (joint position targets) from the previous time step.

**No noise**: This is the agent's own output, stored internally — no sensor needed.

**Why it matters**: This creates a "memory" of the recent past. It helps the policy produce **smooth** actions rather than jittering. If the policy knows what it did last, it can plan a smooth continuation rather than an abrupt change. This is closely related to the `action_rate_l2` penalty in the reward function.

## 3.9 Height Scan (Rough Terrain Only): "What's the Ground Like?"

For **rough terrain** training, an additional observation is included:

```python
height_scan = ObsTerm(
    func=mdp.height_scan,
    params={"sensor_cfg": SceneEntityCfg("height_scanner")},
    noise=Unoise(n_min=-0.1, n_max=0.1),
    clip=(-1.0, 1.0),
)
```

This uses a **ray caster** — a grid of virtual beams shot downward from the robot's base — to measure the height of the terrain at 160 points (a 1.6m x 1.0m grid at 0.1m resolution). Each point reports how far the ground is from the expected flat plane.

This adds **160 dimensions** to the observation, bringing the total to 208 for rough terrain. To handle this extra complexity, the rough terrain network is larger: `[512, 256, 128]` instead of `[128, 128, 128]`.

For flat terrain, the height scanner is disabled (`self.scene.height_scanner = None`), and the observation remains at 48 dimensions.

## 3.10 Observation Noise: Intentional Imperfection

Notice that almost every observation term has **additive noise**. This is not a bug — it's a feature.

```python
base_lin_vel = ObsTerm(func=mdp.base_lin_vel,
                       noise=Unoise(n_min=-0.1, n_max=0.1))
```

This adds a random value uniformly sampled from [-0.1, 0.1] to each component of the linear velocity, every time step.

**Why?** This is a form of **domain randomization**. In the real world, sensors are noisy. If the policy is trained only on perfect observations, it will fail when deployed on a real robot with imperfect sensors. By training with noise, the policy learns to be robust — it can't rely on precise sensor values and must develop strategies that work even with some uncertainty.

The noise levels are calibrated to roughly match real-world sensor characteristics:
- IMU velocity: ±0.1 m/s noise (reasonable for a consumer-grade IMU)
- IMU angular rate: ±0.2 rad/s noise
- Joint encoders: ±0.01 rad (very precise)
- Joint velocity: ±1.5 rad/s (derived from position, so noisier)

During **evaluation** (play mode), noise is disabled:
```python
self.observations.policy.enable_corruption = False
```

## 3.11 What the Robot Doesn't Know

Equally important is what's **NOT** in the observation:

- **Global position**: The robot doesn't know where it is in the world. It only knows its velocity.
- **Terrain map**: No preview of upcoming obstacles (except height scan for rough terrain).
- **Other robots**: No awareness of neighbors.
- **Exact dynamics**: The robot doesn't know its mass, friction coefficients, or joint properties. These are varied randomly during training (domain randomization).
- **History**: No explicit memory beyond the last action. The policy must be reactive.

This "partial observability" is intentional. In the real world, a quadruped typically has an IMU and joint encoders — exactly the sensors that provide our 48-dimensional observation. By limiting the observation to what's available in reality, the sim-to-real gap is minimized.

## 3.12 Observation Normalization

One subtle but important detail: our PPO config has:

```python
actor_obs_normalization=False,
critic_obs_normalization=False,
```

Many RL implementations normalize observations to have zero mean and unit variance (running statistics). Our config disables this. The reason: with 4,096 parallel environments providing diverse data, the batch statistics are already fairly stable, and normalization can sometimes introduce artifacts.

---

**Reflection: Chapter 3**

The observation design is one of the most impactful decisions in any RL project. Include too little, and the robot doesn't have enough information to solve the task. Include too much, and the neural network wastes capacity on irrelevant features, learning becomes slower, and sim-to-real transfer becomes harder.

Our 48-dimensional observation is carefully chosen to include everything a real Go2 can measure (IMU + joint encoders) and nothing it can't. This pragmatism is what makes sim-to-real transfer possible.

One of the most beautiful aspects of this design: the projected gravity vector. Three numbers that give the robot its entire sense of balance. When you watch the trained Go2 recover from a push, remember — it's doing it based on nothing more than feeling which direction "down" is, how fast its body is rotating, and where its 12 joints are.

---

<a name="chapter-4"></a>
# Chapter 4: The Muscles — Actions: How the Robot Moves

*12 Numbers That Become Graceful Locomotion*

---

> "Twelve numbers. That's all it takes. Twelve numbers, fifty times a second, and a quadruped robot goes from a pile of metal to a walking, running, turning machine."

## 4.1 The Action Space

Every 0.02 seconds, the policy outputs an **action vector** of 12 numbers — one target angle for each joint:

```python
joint_pos = mdp.JointPositionActionCfg(
    asset_name="robot",
    joint_names=[".*"],      # All joints
    scale=0.25,              # Scale factor
    use_default_offset=True  # Add to default standing pose
)
```

Let's unpack what happens when the policy outputs an action.

## 4.2 From Network Output to Joint Angle

The transformation from raw network output to actual joint target:

```
Network output: a_raw ∈ [-1, 1]  (approximately, due to activation functions)
          ↓
Scale: a_scaled = a_raw × 0.25   (action scale)
          ↓
Offset: a_target = a_scaled + θ_default   (add default standing pose)
          ↓
PD Controller: τ = K_p × (a_target - θ_current) - K_d × ω_current
          ↓
Torque applied to joint: τ (clipped to effort limit)
```

### Step 1: Scaling (`scale = 0.25`)

The action scale is **critically important**. The neural network outputs values roughly in [-1, 1]. Multiplying by 0.25 means each action moves a joint at most ±0.25 radians (~14 degrees) from the default pose.

From `rough_env_cfg.py`:
```python
self.actions.joint_pos.scale = 0.25
```

Why 0.25? This was tuned for the Go2's geometry:
- **Too large** (e.g., 1.0): The robot takes wild, unstable steps. A single action could swing a leg 57 degrees, causing the robot to overextend or collide with itself.
- **Too small** (e.g., 0.05): The robot can barely move. It takes many steps to make any significant joint movement.
- **0.25**: The Goldilocks zone. Large enough for dynamic gaits, small enough for stability.

### Step 2: Default Offset (`use_default_offset = True`)

The action is added to the **default joint positions** — the "standing pose" of the Go2. This means an action of all zeros produces the default standing pose. The policy only needs to learn **deviations** from standing, which is much easier than learning absolute joint angles.

### Step 3: PD Control

The target angle from the policy doesn't directly move the joint. Instead, a **PD (Proportional-Derivative) controller** generates the torque:

```
τ = K_p × (θ_target - θ_current) - K_d × ω_current
```

Where:
- `K_p = 25.0` N·m/rad — the **stiffness** (proportional gain)
- `K_d = 0.5` N·m·s/rad — the **damping** (derivative gain)
- `θ_target` — the target joint angle (from the policy)
- `θ_current` — the current joint angle
- `ω_current` — the current joint velocity

**Intuition**: The PD controller is like a spring-damper system. The stiffness pulls the joint toward the target (like a spring), and the damping resists fast movements (like a shock absorber).

### Step 4: Effort Limits

The computed torque is clipped to the motor's **effort limit of 23.5 N·m**. This prevents the simulation from applying physically impossible forces.

## 4.3 The Go2's Joints: A Tour

The Unitree Go2 has 12 actuated joints, organized as 4 legs x 3 joints:

```
            FRONT
    ┌───────────────────┐
    │   FL          FR  │
    │   ○──┐    ┌──○    │    ○ = Hip joint (abduction/adduction)
    │      │    │       │    │ = Thigh joint (flexion/extension)
    │      ◇    ◇       │    ◇ = Calf/knee joint (flexion/extension)
    │      │    │       │
    │      ▽    ▽       │    ▽ = Foot (no joint — passive)
    │                   │
    │   RL          RR  │
    │   ○──┐    ┌──○    │
    │      │    │       │
    │      ◇    ◇       │
    │      │    │       │
    │      ▽    ▽       │
    └───────────────────┘
            REAR
```

**Hip joints** (abduction/adduction): Swing legs inward/outward. Range: roughly ±0.8 rad. Critical for lateral stability and turning.

**Thigh joints** (flexion/extension): Swing legs forward/backward. Range: roughly -1.0 to +3.5 rad. This is the primary joint for locomotion — it controls stride length.

**Calf/knee joints** (flexion/extension): Bend the knee. Range: roughly -2.7 to -0.9 rad. Controls ground clearance and foot placement.

## 4.4 Control Frequency: The Timing Story

The timing hierarchy in our simulation:

```
┌────────────────────────────────────────────────────┐
│ Physics simulation:  200 Hz  (dt = 0.005s)         │
│ ├─ Each physics step: forces, contacts, dynamics    │
│ ├─ 4 physics steps per control step (decimation=4)  │
│                                                      │
│ Policy control:       50 Hz  (0.02s per action)     │
│ ├─ Policy evaluates observations                     │
│ ├─ Policy outputs action                             │
│ ├─ Action held constant for 4 physics steps          │
│                                                      │
│ Episode length:       20 seconds = 1000 control steps│
└────────────────────────────────────────────────────┘
```

From `velocity_env_cfg.py`:
```python
self.decimation = 4          # Control every 4 physics steps
self.sim.dt = 0.005          # Physics timestep = 5ms
self.episode_length_s = 20.0 # 20 seconds per episode
```

**Control at 50 Hz** means the policy makes 50 decisions per second. Each decision is held constant for 4 physics simulation steps (20 ms). This is important:

1. **Computational efficiency**: Evaluating the neural network every 5 ms would be 4x more expensive.
2. **Physical realism**: Real motor controllers typically run at 50-500 Hz. 50 Hz is on the low end but reasonable.
3. **Smoothness**: Changing actions too frequently (say, 1000 Hz) can create jittering. 50 Hz forces the policy to plan slightly ahead.

## 4.5 What a Walking Gait Looks Like

When the trained policy runs, the 12 action values form a coordinated pattern. For a typical trotting gait:

```
Time →

Front-Left  Thigh:  ╱╲╱╲╱╲╱╲╱╲   (sinusoidal pattern)
Front-Right Thigh:  ╲╱╲╱╲╱╲╱╲╱   (opposite phase — 180° offset)
Rear-Left   Thigh:  ╲╱╲╱╲╱╲╱╲╱   (same as front-right)
Rear-Right  Thigh:  ╱╲╱╲╱╲╱╲╱╲   (same as front-left)

                    ↑ This forms a TROT gait:
                      Diagonal legs move together
                      FL+RR in phase, FR+RL in phase
```

Nobody told the policy to trot. It **discovered** this gait pattern because:
1. It's energy-efficient (the `torque_l2` penalty rewards efficiency)
2. It keeps the body level (the `flat_orientation_l2` penalty rewards balance)
3. It produces forward motion (the `track_lin_vel_xy` reward)
4. The feet spend time in the air (the `feet_air_time` reward)

The trotting gait emerges naturally as the solution that best satisfies all these competing reward terms.

## 4.6 Action Smoothness

You might wonder: what prevents the policy from outputting wildly different actions at each step? Two mechanisms:

1. **The `last_action` observation**: By seeing its previous output, the policy learns temporal consistency.

2. **The `action_rate_l2` penalty**:
   ```python
   action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
   ```
   This penalizes the squared difference between consecutive actions. Large, sudden changes are expensive. The result: smooth, natural-looking motion.

---

**Reflection: Chapter 4**

The action space design reveals a profound insight about RL robotics: **the agent doesn't control motors directly.** There's a whole stack of engineering between the neural network's output and the physical motion — scaling, offsets, PD controllers, torque limits. This stack is designed to make the learning problem easier while keeping the interface to the physical world sensible.

The action scale of 0.25 is a perfect example. It seems like a minor detail, but it encodes deep knowledge about the Go2's kinematics. Too large and the robot tears itself apart. Too small and it can't walk. This single number embodies the boundary between "what the RL algorithm should figure out" and "what the engineer should provide."

---

<a name="chapter-5"></a>
# Chapter 5: The Carrot and the Stick — Reward Engineering

*The Art of Defining "Good Behavior"*

---

> "Designing a reward function is like writing a contract with a genie. You will get exactly what you asked for — which is almost certainly not what you wanted."

## 5.1 The Fundamental Challenge

Here's the core paradox of reward engineering: you want the robot to walk, but you can't just say `reward = 1 if walking else 0`. That's too sparse — the robot would almost never get a reward, so it would never learn anything.

Instead, you need to design a **dense reward signal** — a continuous function that gives feedback at every time step, nudging the robot toward the behavior you want. And here's where it gets tricky: you need to define "walking" without using the word "walking."

You need to describe walking in terms of measurable quantities: velocity, orientation, joint torques, foot contacts, smoothness. And you need to balance these terms so that the robot converges on the behavior you actually want, rather than finding some clever (and horrifying) shortcut.

## 5.2 Our Reward Function: The Full Recipe

From `velocity_env_cfg.py` and `flat_env_cfg.py`, here's every reward term used in our Go2 flat terrain training, with the actual weights after the Go2 override:

```
┌────────────────────────────────────────────────────────────────────────────────┐
│                        THE REWARD RECIPE                                       │
│                                                                                │
│  CARROTS (positive rewards — things we want)                                   │
│  ──────────────────────────────────────────                                    │
│  track_lin_vel_xy_exp  │ weight: +1.5  │ Match the target linear velocity      │
│  track_ang_vel_z_exp   │ weight: +0.75 │ Match the target angular velocity     │
│  feet_air_time         │ weight: +0.25 │ Keep feet in the air (actual walking) │
│                                                                                │
│  STICKS (negative penalties — things we don't want)                            │
│  ──────────────────────────────────────────                                    │
│  flat_orientation_l2   │ weight: -2.5  │ Don't tilt the body                   │
│  lin_vel_z_l2          │ weight: -2.0  │ Don't bounce up and down              │
│  ang_vel_xy_l2         │ weight: -0.05 │ Don't roll or pitch rapidly           │
│  dof_torques_l2        │ weight: -0.0002│ Don't use excessive torque           │
│  dof_acc_l2            │ weight: -2.5e-7│ Don't accelerate joints too fast     │
│  action_rate_l2        │ weight: -0.01 │ Don't change actions too quickly      │
│                                                                                │
│  Note: undesired_contacts and dof_pos_limits are disabled (weight = 0 or None) │
└────────────────────────────────────────────────────────────────────────────────┘
```

Total reward at each step = sum of all these terms. Let's examine each one.

## 5.3 The Carrots: Positive Rewards

### Velocity Tracking (weight: +1.5)

```python
track_lin_vel_xy_exp = RewTerm(
    func=mdp.track_lin_vel_xy_exp,
    weight=1.5,
    params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
)
```

This is the primary task reward. It computes:

```
reward = exp(-||v_actual - v_command||² / σ²)
```

Where:
- `v_actual` is the robot's actual xy velocity
- `v_command` is the target velocity
- `σ² = 0.25` controls the "sharpness" of the reward

When the robot perfectly matches the command, the reward is `exp(0) = 1.0`. As the error grows, the reward decays exponentially toward 0.

The exponential form is important: it provides a smooth gradient for the optimizer. A binary "did you match the velocity?" would be useless. The exponential says "closer is better" in a continuous, differentiable way.

**Weight: +1.5** — this is the strongest positive signal, making velocity tracking the primary objective.

### Angular Velocity Tracking (weight: +0.75)

```python
track_ang_vel_z_exp = RewTerm(
    func=mdp.track_ang_vel_z_exp,
    weight=0.75,
    params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
)
```

Same exponential form, but for yaw rate (turning). Weight is half of linear velocity tracking — we care about going in the right direction, but heading is slightly less important than speed.

### Feet Air Time (weight: +0.25)

```python
feet_air_time = RewTerm(
    func=mdp.feet_air_time,
    weight=0.25,
    params={
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
        "command_name": "base_velocity",
        "threshold": 0.5,
    },
)
```

This rewards each foot for spending time in the air (not touching the ground) **as long as the robot is supposed to be moving**. The `threshold = 0.5` means feet need at least 0.5 seconds of air time to get the maximum bonus.

**Why is this necessary?** Without this reward, the robot might learn to "shuffle" — keeping all four feet on the ground and sliding forward. Shuffling is technically effective but looks unnatural and is fragile on real terrain. The air time reward encourages **actual stepping**.

## 5.4 The Sticks: Penalties

### Body Orientation (weight: -2.5)

```python
flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-2.5)
```

Penalizes the squared projected gravity components in the x and y directions. When the robot is perfectly level, this is 0. When it tilts, this grows quadratically.

**Weight: -2.5** — this is the strongest penalty! The message is clear: "stay level, above all else." A robot that tilts too much will fall, ending the episode.

### Vertical Velocity (weight: -2.0)

```python
lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
```

Penalizes bouncing. The robot should move forward, not up and down. This prevents "bunny hopping" behavior where the robot discovers that jumping is an effective (if impractical) way to move forward.

### Angular Velocity in Roll/Pitch (weight: -0.05)

```python
ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
```

Penalizes rapid rolling and pitching. The robot should be dynamically stable, not wobbling wildly. The weight is relatively low because some roll/pitch is natural during locomotion.

### Joint Torque (weight: -0.0002)

```python
dof_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-0.0002)
```

Penalizes the squared sum of all joint torques. This encourages **energy efficiency** — the robot should find low-energy gaits rather than brute-forcing its way forward.

The weight is tiny (-0.0002) because torques are large numbers (up to 23.5 N·m per joint x 12 joints). Even with a small weight, this penalty is significant.

### Joint Acceleration (weight: -2.5e-7)

```python
dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
```

Penalizes rapid changes in joint velocity. This promotes smooth, gentle movements. The weight is extremely small because accelerations are measured in rad/s² and can be very large.

### Action Rate (weight: -0.01)

```python
action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
```

Penalizes the squared difference between consecutive actions. This is a direct smoothness penalty — it says "don't jitter."

## 5.5 The Balancing Act

Reward engineering is fundamentally a **multi-objective optimization** problem. You want the robot to:
1. Go where you tell it (velocity tracking)
2. Stay upright (orientation)
3. Not waste energy (torques)
4. Move smoothly (action rate)
5. Actually pick up its feet (air time)

These objectives sometimes conflict. Going faster requires more torque. Sharp turns require body tilt. Dynamic gaits require some bouncing. The weights represent the designer's priorities:

```
Priority 1: Don't fall over     (orientation: -2.5, vertical vel: -2.0)
Priority 2: Follow commands     (velocity: +1.5, angular: +0.75)
Priority 3: Move naturally      (air time: +0.25, smoothness: -0.01)
Priority 4: Be efficient        (torque: -0.0002, acceleration: -2.5e-7)
```

## 5.6 How We Modified Rewards for Custom Behaviors

This is where reward engineering becomes truly creative. By adjusting weights, we created three distinct behaviors:

### Sprint Mode: Run Fast!

```python
# From custom_env_cfg.py - UnitreeGo2SprintEnvCfg
self.rewards.track_lin_vel_xy_exp.weight = 3.0   # 2x normal — SPEED IS KING
self.rewards.track_ang_vel_z_exp.weight = 0.5     # Less turning
self.rewards.dof_torques_l2.weight = -0.00005     # Allow more torque
self.rewards.action_rate_l2.weight = -0.005        # Allow quicker actions
self.rewards.lin_vel_z_l2.weight = -1.0            # Some bouncing ok
self.rewards.feet_air_time.weight = 0.5            # Longer strides
```

The message to the robot: "Go fast. I don't care if you use more energy or bounce a little."

**Result**: The robot learned gaits reaching 3 m/s (about 7 mph) — a full sprint for a Go2. Reward reached +53.35, the highest of all our configs.

### Agile Mode: Sharp Turns!

```python
# From custom_env_cfg.py - UnitreeGo2AgileEnvCfg
self.rewards.track_lin_vel_xy_exp.weight = 2.0
self.rewards.track_ang_vel_z_exp.weight = 2.0      # HEAVILY reward turning
self.rewards.flat_orientation_l2.weight = -1.0      # Less strict on tilt
self.rewards.ang_vel_xy_l2.weight = -0.02           # Allow body roll
```

The message: "Turn fast. It's okay to lean into corners like a motorcycle."

**Result**: The robot learned to spin at up to 3 rad/s (about 172 degrees/s) while changing direction rapidly. Reward reached +29.83.

### Tough Mode: Survive Everything!

```python
# From custom_env_cfg.py - UnitreeGo2ToughEnvCfg
self.rewards.track_lin_vel_xy_exp.weight = 2.0
self.rewards.dof_torques_l2.weight = -0.0001       # Allow stronger corrections
```

Plus heavier pushes and random mass changes. The message: "Keep walking no matter what happens."

## 5.7 Common Reward Engineering Pitfalls

### Reward Hacking

The robot will find the **easiest** way to maximize reward, which is often not what you intended. Classic examples:

- **"Move forward" → robot falls forward repeatedly**: The termination condition resets the robot, but the brief forward motion during the fall earns velocity reward. Fix: strong penalty for body contact with ground.

- **"Minimize torque" → robot collapses**: Zero torque means zero energy use. Fix: the velocity tracking reward forces the robot to actually move.

- **"Keep feet in the air" → robot stands on two legs**: Technically, two feet are in the air. Fix: the air time reward is conditioned on the velocity command — no bonus when the command is zero.

### Local Optima

The robot finds a "good enough" strategy and stops improving. A common example: the robot learns to shuffle instead of walk. The feet stay on the ground (missing the air time bonus) but the orientation and velocity terms are satisfied.

Fix: increase the air time weight or add explicit contact penalties for non-foot body parts.

### The Horizon Problem

With `γ = 0.99` and 1000 steps, the effective horizon is about 100 steps. The robot "cares" about the next 2 seconds. If an action has consequences beyond 2 seconds, the robot might not learn to account for it.

This rarely matters for locomotion (walking is a short-horizon task), but it's important for more complex behaviors like climbing or jumping.

## 5.8 The Total Reward Over Training

At the start of training:
- The policy is random → the robot falls immediately
- Episode length: ~13 steps (0.26 seconds)
- Average reward: **-0.53** per step (penalties dominate)

After 300 iterations:
- The policy produces coordinated walking
- Episode length: ~1000 steps (20 seconds — the full episode!)
- Average reward: **+34.9** per step (velocity tracking dominates)

The ~70x improvement in reward is the quantitative signature of a robot learning to walk.

---

**Reflection: Chapter 5**

Reward engineering is often called the "dark art" of RL. There's no formula for the right weights — they're tuned through intuition, experimentation, and sometimes sheer stubbornness. The weights in our project are the result of years of community experience (the IsaacLab defaults) plus our specific modifications for custom behaviors.

The deepest lesson: you're not programming the robot's behavior. You're programming its **values** — what it cares about. The behavior emerges from those values through optimization. This is a fundamentally different paradigm from traditional robotics, and it's why RL policies can surprise us with behaviors we never explicitly designed.

---

<a name="chapter-6"></a>
# Chapter 6: The Playground — Isaac Lab and GPU-Accelerated Simulation

*Why We Can Train a Robot in 5 Minutes*

---

> "The secret to training a robot to walk is simple: simulate 4,096 robots learning to walk simultaneously, on a GPU, at 200x real-time speed. Then it only takes 5 minutes."

## 6.1 Why Simulation?

Training a walking policy requires roughly 30 million state transitions. At 50 Hz control frequency, that's 600,000 seconds of experience — about **7 days** of non-stop real-world walking.

With a single simulated robot, even at 10x real-time, that's still 17 hours. But with **4,096 parallel environments** running at **4x real-time** on a GPU, we compress those 7 days into **5 minutes**.

This is the fundamental insight behind GPU-accelerated sim-to-real: parallelize the physics, collect massive amounts of data, and update the policy frequently.

## 6.2 The Software Stack

Our training pipeline has several layers:

```
┌──────────────────────────────────────────────────────┐
│                    RSL-RL                              │
│         (PPO implementation, training loop)            │
├──────────────────────────────────────────────────────┤
│                   Isaac Lab                            │
│    (Environment configs, MDP definitions,              │
│     reward/observation managers, wrappers)             │
├──────────────────────────────────────────────────────┤
│                   Isaac Sim                            │
│    (High-fidelity renderer, scene management,          │
│     Carbonite framework, USD scene description)        │
├──────────────────────────────────────────────────────┤
│                    PhysX                               │
│    (GPU-accelerated rigid body physics engine)         │
├──────────────────────────────────────────────────────┤
│              NVIDIA GPU (CUDA)                         │
│    (Parallel simulation and neural network inference)  │
└──────────────────────────────────────────────────────┘
```

### PhysX: The Physics Engine

NVIDIA PhysX is the foundation. It simulates:
- **Rigid body dynamics**: Forces, torques, momentum, gravity
- **Contact resolution**: What happens when the foot hits the ground
- **Joint constraints**: The mechanical connections between robot links
- **Friction**: Static and dynamic friction between surfaces

All of this runs on the GPU, which is why 4,096 environments can be simulated in parallel.

From our config:
```python
self.sim.dt = 0.005  # 5ms physics timestep = 200 Hz
self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15  # GPU memory for contacts
```

### Isaac Sim: The Framework

Isaac Sim provides the simulation framework:
- **Scene description in USD** (Universal Scene Description) format
- **Carbonite framework** for application lifecycle
- **Rendering** (for visualization and video recording)
- The `AppLauncher` and `SimulationApp` that bootstrap the entire stack

This is why you can't just `import isaaclab` — you must initialize `SimulationApp` first, which loads the NVIDIA Omniverse kernel.

### Isaac Lab: The RL Environment Layer

Isaac Lab sits on top of Isaac Sim and provides:
- **ManagerBasedRLEnv**: A gymnasium-compatible environment class
- **Observation, Action, Reward, Event, Termination, Curriculum managers**
- **Domain randomization events** (push robot, change mass, etc.)
- **Pre-configured robot assets** (Go2, ANYmal, humanoids, etc.)
- **Terrain generation** (flat, rough, stairs, gaps, etc.)

This is where our config files live — `velocity_env_cfg.py`, `flat_env_cfg.py`, `rough_env_cfg.py`, and `custom_env_cfg.py`.

### RSL-RL: The Learning Algorithm

RSL-RL (Robotic Systems Lab - Reinforcement Learning) is a lightweight PPO implementation from ETH Zurich, optimized for robotics:
- Clean, minimal PPO implementation
- GPU-native data handling (no CPU-GPU transfers during training)
- TensorBoard logging
- Checkpoint saving/loading

From `train.py`:
```python
runner = OnPolicyRunner(env, agent_cfg.to_dict(),
                        log_dir=log_dir, device=agent_cfg.device)
runner.learn(num_learning_iterations=agent_cfg.max_iterations,
             init_at_random_ep_len=True)
```

## 6.3 Parallel Environments: The Speed Multiplier

The key architectural insight: all 4,096 environments share the same GPU memory and execute in lockstep.

```
┌─────────────────────────────────────────────────────────┐
│                     GPU MEMORY                           │
│                                                          │
│  Environment 0:  [obs₀] [act₀] [rew₀] [state₀]         │
│  Environment 1:  [obs₁] [act₁] [rew₁] [state₁]         │
│  Environment 2:  [obs₂] [act₂] [rew₂] [state₂]         │
│  ...                                                     │
│  Environment 4095: [obs₄₀₉₅] [act₄₀₉₅] [rew₄₀₉₅] ... │
│                                                          │
│  All stored as GPU tensors — no CPU-GPU data transfer!   │
│  Physics steps for ALL environments execute in parallel. │
└─────────────────────────────────────────────────────────┘
```

**No CPU-GPU data transfer** during training is critical. In traditional RL setups, the environment runs on CPU and the policy on GPU, creating a bottleneck as data shuttles between them. In Isaac Lab, everything stays on the GPU:
- Physics: GPU (PhysX)
- Observations: GPU tensors
- Policy inference: GPU (PyTorch)
- Reward computation: GPU
- Experience storage: GPU

## 6.4 The Gymnasium Interface

Isaac Lab environments are registered as OpenAI Gymnasium environments:

```python
# From __init__.py
gym.register(
    id="Isaac-Velocity-Flat-Unitree-Go2-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:UnitreeGo2FlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2FlatPPORunnerCfg",
    },
)
```

This means you can create an environment with a single line:
```python
env = gym.make("Isaac-Velocity-Flat-Unitree-Go2-v0", cfg=env_cfg)
```

The Gymnasium interface provides a standard API:
- `obs, info = env.reset()` — reset all environments
- `obs, reward, terminated, truncated, info = env.step(action)` — take one step
- `env.close()` — clean up

## 6.5 The AppLauncher Pipeline

Starting a training run involves a specific bootstrap sequence:

```python
# 1. Parse command-line arguments
parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str)
parser.add_argument("--headless", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

# 2. Launch Isaac Sim (this initializes the Omniverse kernel)
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app
# NOW we can import isaaclab, pxr, omni, etc.

# 3. Create the Gymnasium environment
env = gym.make(args.task, cfg=env_cfg)

# 4. Wrap for RSL-RL
env = RslRlVecEnvWrapper(env)

# 5. Create and run the PPO runner
runner = OnPolicyRunner(env, agent_cfg.to_dict())
runner.learn(num_learning_iterations=300)

# 6. Clean up
env.close()
simulation_app.close()
```

**Why the weird import order?** Isaac Sim uses NVIDIA's Carbonite framework, which provides a runtime for loading extensions (called "kits"). Many Python modules (like `pxr` for USD, `omni` for Omniverse) are **runtime-loaded** by Carbonite. They don't exist as normal Python packages — they're injected into the Python environment after `SimulationApp` starts. This is why `import pxr` fails unless `SimulationApp` has been initialized, and why Isaac Lab scripts must be launched through `isaaclab.sh -p` (which handles the bootstrap).

## 6.6 Domain Randomization: Preparing for Reality

One of Isaac Lab's most powerful features is its **event system** for domain randomization. During training, the environment randomly varies:

```python
# Random mass (simulate different payloads)
add_base_mass = EventTerm(
    func=mdp.randomize_rigid_body_mass,
    params={"mass_distribution_params": (-1.0, 3.0), "operation": "add"},
)

# Random friction
physics_material = EventTerm(
    func=mdp.randomize_rigid_body_material,
    params={"static_friction_range": (0.8, 0.8), "dynamic_friction_range": (0.6, 0.6)},
)

# Random external forces (wind, disturbances)
base_external_force_torque = EventTerm(
    func=mdp.apply_external_force_torque,
    params={"force_range": (0.0, 0.0), "torque_range": (-0.0, 0.0)},
)

# Random pushes
push_robot = EventTerm(
    func=mdp.push_by_setting_velocity,
    params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
)
```

Each of the 4,096 environments gets different random values. This means the policy is trained across a **distribution** of environments, not a single fixed one. When deployed on a real robot (which has its own specific mass, friction, etc.), the policy has likely seen something similar during training.

## 6.7 Our Hardware: Jetson Orin Thor

Our training runs on an NVIDIA Jetson Orin Thor — a powerful edge AI computer:

- **GPU**: NVIDIA Ampere architecture, 94 GB unified memory
- **CPU**: ARM-based (aarch64)
- **Use case**: Designed for autonomous machines and robots

With 4,096 environments, we achieve approximately **59,000 steps/second** throughput, completing 300 iterations of flat terrain training in about 5 minutes.

For comparison, a desktop RTX 4090 (24 GB VRAM) might run 2,048-4,096 environments at similar speed but with less memory headroom. The Jetson's 94 GB unified memory is particularly valuable for rough terrain training with height scans, which requires significantly more memory per environment.

## 6.8 Headless Training and Visualization

During training, we run **headless** (no rendering):
```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Velocity-Flat-Unitree-Go2-v0 --headless
```

This is much faster because the GPU doesn't waste cycles on rendering. Training metrics are logged to **TensorBoard**:
```bash
tensorboard --logdir logs/rsl_rl/ --port 6006
```

For visualization, we run the **play** script (which uses the trained model to evaluate the policy) with video recording:
```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
    --task Isaac-Velocity-Flat-Unitree-Go2-Play-v0 \
    --load_run <timestamp> --video --video_length 500
```

The Play variants use fewer environments (50 instead of 4,096) and disable randomization, making the visualization cleaner.

---

**Reflection: Chapter 6**

The simulation infrastructure is often overlooked in RL discussions, but it's arguably the most important component. The algorithm (PPO) is simple. The reward function is intuitive. The observations and actions are straightforward. But running 4,096 physics simulations in parallel on a GPU, with no CPU-GPU data transfer, at 200 Hz — that's the engineering feat that makes everything possible.

Before Isaac Gym (2021), training a quadruped walking policy took hours to days. Now it takes minutes. This isn't because the algorithms got better — it's because the simulation infrastructure got massively faster. The lesson: in applied ML, infrastructure improvements often matter more than algorithmic improvements.

---

<a name="chapter-7"></a>
# Chapter 7: The Training Montage — Step-by-Step: From Zero to Walking

*A Hands-On Walkthrough*

---

> "In every training montage, there's a moment where the music swells and the protagonist goes from hopeless to heroic. In RL, that moment is iteration 50, when the robot stops falling and starts shuffling."

## 7.1 Prerequisites

Before you begin, you need:

1. **Hardware**: An NVIDIA GPU with sufficient VRAM (16+ GB recommended)
2. **Software**: Isaac Sim 5.1+ and Isaac Lab 0.54+ installed
3. **Conda environment**: `env_isaaclab` with all dependencies
4. **RSL-RL**: The PPO implementation (`rsl-rl-lib` package)

On our Jetson Orin Thor, the environment setup looks like:

```bash
# Activate the conda environment
conda activate env_isaaclab

# Set required environment variables
export ACCEPT_EULA=Y
export LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1
export CONDA_PREFIX=/home/chou/miniconda3/envs/env_isaaclab
```

## 7.2 Verify Installation

Before training, verify everything is installed:

```bash
python test_quick_start.py
```

Expected output:
```
══════════════════════════════════════════════════════════════════════
  Unitree Go2-W Isaac Lab Configuration Test
══════════════════════════════════════════════════════════════════════

Environment Check:
──────────────────────────────────────────────────────────────────────
  ✓ PyTorch: 2.5.1 (CUDA 12.6)
  ✓ Isaac Sim: 5.1.0.0
  ✓ Isaac Lab: 0.54.3
  ✓ Isaac Lab Tasks: 0.54.3
  ✓ Isaac Lab RL: 0.54.3
  ✓ RSL RL: 3.0.1
  ✓ Stable Baselines3: Installed
  ✓ SKRL: Installed
  ✓ RL Games: Installed

✓ Core dependencies installed! Ready to train.
══════════════════════════════════════════════════════════════════════
```

## 7.3 Start Training

Navigate to the Isaac Lab directory and launch:

```bash
cd /home/chou/.openclaw/workspace/IsaacLab

# Standard flat terrain training (300 iterations)
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Velocity-Flat-Unitree-Go2-v0 \
    --headless
```

You'll see the Isaac Sim kernel initializing (this takes 30-60 seconds):
```
[INFO] Using python from: /home/chou/miniconda3/envs/env_isaaclab/bin/python3.10
[INFO] Starting isaac sim...
[AppFramework] Loading startup: omni.isaac.sim.core
...
```

Then training begins:
```
[INFO] Logging experiment in directory: logs/rsl_rl/unitree_go2_flat/2026-03-02_15-39-17

Learning iteration 0/300
  Mean reward:     -0.5312
  Mean ep. length: 13.2
  Value function loss: 0.1842
  Surrogate loss: -0.0023

Learning iteration 1/300
  Mean reward:     -0.1205
  Mean ep. length: 15.7
  ...
```

### What's Happening Behind the Scenes

At iteration 0:
1. 4,096 robots spawn in parallel environments
2. The random policy outputs noise → robots immediately fall
3. Episodes end after ~13 steps (0.26 seconds)
4. Reward is negative (penalties dominate)
5. PPO collects this dismal data and makes its first update

By iteration 10:
- Robots start surviving a few seconds
- Some discover that keeping their body level gets reward
- Episode length increases to ~100 steps

By iteration 50:
- Most robots can stand
- Some start shuffling forward
- The first recognizable gaits appear

By iteration 150:
- Smooth trotting gaits
- Reliable velocity tracking
- Full 20-second episodes

By iteration 300:
- Polished, efficient locomotion
- Reward plateaus around +34.9
- Training complete

## 7.4 Monitor Training with TensorBoard

In a separate terminal:

```bash
conda activate env_isaaclab
pip install "setuptools<71"  # Fix pkg_resources issue if needed
tensorboard --logdir logs/rsl_rl/ --port 6006
```

Open `http://localhost:6006` in your browser. Key metrics to watch:

### Episode Reward (Mean)
```
Reward
  ▲
  │                                    ╱───────── 34.9
  │                               ╱───╱
  │                          ╱───╱
  │                     ╱───╱
  │                ╱───╱
  │           ╱───╱
  │      ╱───╱
  │ ╱───╱
  │╱
──┼─────────────────────────────────────→ Iterations
  │ -0.53                                   300
```

This is the most important metric. It should increase steadily and plateau.

### Episode Length (Mean)
Should increase from ~13 to ~1000 (the maximum episode length).

### Value Function Loss
The critic's prediction error. Should decrease over training, meaning the value function is getting better at predicting future rewards.

### Surrogate Loss
The PPO actor loss. This oscillates — that's normal. It represents the tension between exploration and exploitation.

### Learning Rate
With the adaptive schedule, this bounces between values as the algorithm adjusts to the KL divergence.

## 7.5 Play Back the Trained Model

After training completes, evaluate the trained policy:

```bash
# Find the latest checkpoint
ls logs/rsl_rl/unitree_go2_flat/

# Play with visualization (50 robots)
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
    --task Isaac-Velocity-Flat-Unitree-Go2-Play-v0 \
    --load_run 2026-03-02_15-39-17
```

This loads the trained model and runs 50 Go2 robots in the simulator. If you have a display connected, you'll see them walking around. The play configuration disables all randomization for clean visualization.

## 7.6 Record a Demo Video

To save a video:

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
    --task Isaac-Velocity-Flat-Unitree-Go2-Play-v0 \
    --load_run 2026-03-02_15-39-17 \
    --video --video_length 500
```

The video is saved as an MP4 in the logs directory. You can view it with any video player.

## 7.7 Understanding the Training Logs

Here's how to read a typical training log entry:

```
Learning iteration 299/300
├── Computation: 1.324s (data: 0.043s, network: 1.280s)
├── Mean reward: 34.9182
├── Mean episode length: 1000.0
├── Value function loss: 2.8413
├── Surrogate loss: -0.00752
├── Mean action noise std: 0.2651
├── Learning rate: 0.000789
└── Mean KL divergence: 0.00834
```

- **Computation time**: 1.3 seconds per iteration. Data collection is fast (0.043s) thanks to GPU parallelism; the network update takes most of the time.
- **Mean reward**: 34.9 — excellent. Near the theoretical maximum for this reward function.
- **Episode length**: 1000.0 — every robot survives the full 20 seconds.
- **Value function loss**: The critic isn't perfect (never is), but it's stable.
- **Surrogate loss**: Slightly negative is normal — it means the policy is being updated.
- **Action noise std**: 0.2651 — started at 1.0, reduced to 0.26. The policy is becoming more deterministic.
- **Learning rate**: 0.000789 — adapted from the initial 0.001.
- **KL divergence**: 0.00834 — close to the target of 0.01. The policy changes are well-controlled.

## 7.8 Troubleshooting Common Issues

### "No module named 'pxr'"
You must use `isaaclab.sh -p` to launch scripts. It initializes the Isaac Sim runtime before importing Python modules.

### Training reward is stuck at a negative value
- Check that `num_envs` is large enough (at least 1024)
- Increase training iterations
- Verify reward weights are correct

### Out of GPU memory
- Reduce `num_envs` (e.g., 2048 or 1024)
- Use smaller network architecture

### Very slow training
- Ensure `--headless` is set (no rendering)
- Check GPU utilization with `nvidia-smi`
- Verify CUDA is available: `python -c "import torch; print(torch.cuda.is_available())"`

---

**Reflection: Chapter 7**

There's a certain magic in watching a training run go from chaos to coordination. At iteration 0, the robots are falling helplessly. By iteration 50, they're standing. By iteration 100, they're walking. By iteration 300, they're trotting confidently across the terrain.

The entire process takes about 5 minutes. Five minutes from "random neural network" to "walking robot." Every time I watch it happen, I'm still a little amazed.

The practical takeaway: RL training is surprisingly straightforward once the environment is set up correctly. The hardest part isn't the algorithm or the training — it's the infrastructure. Getting Isaac Sim installed, the conda environment configured, the pxr imports working, the paths correct. Once that's done, training is one command.

---

<a name="chapter-8"></a>
# Chapter 8: Customization — Teaching Your Robot New Tricks

*Sprint, Agile, Tough — and Beyond*

---

> "The best part of RL is that you don't need to know how to program a sprint. You just need to know how to want one."

## 8.1 The Power of Configuration

One of Isaac Lab's greatest strengths is its **config inheritance** system. You don't need to write an environment from scratch — you inherit from an existing one and modify only what you want to change.

The hierarchy for our Go2:

```
LocomotionVelocityRoughEnvCfg        (base: all rewards, obs, actions)
  └── UnitreeGo2RoughEnvCfg           (Go2-specific: robot, scales, joint names)
       └── UnitreeGo2FlatEnvCfg       (flat terrain, no height scan)
            ├── UnitreeGo2SprintEnvCfg  (high speed)
            └── UnitreeGo2AgileEnvCfg   (fast turning)
       └── UnitreeGo2ToughEnvCfg      (rough terrain + pushes)
```

Each level overrides only what it needs, keeping the rest of the configuration intact.

## 8.2 Creating Sprint Mode: Step by Step

Let's walk through how we created the Sprint environment.

### Step 1: Define the Config Class

```python
# custom_env_cfg.py

@configclass
class UnitreeGo2SprintEnvCfg(UnitreeGo2FlatEnvCfg):
    """Go2 trained to sprint at high speeds (up to 3 m/s)."""

    def __post_init__(self):
        super().__post_init__()

        # Higher velocity commands
        self.commands.base_velocity.ranges.lin_vel_x = (0.5, 3.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.3, 0.3)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.5, 0.5)
        self.commands.base_velocity.rel_standing_envs = 0.0

        # Boost velocity tracking, reduce movement penalties
        self.rewards.track_lin_vel_xy_exp.weight = 3.0
        self.rewards.track_ang_vel_z_exp.weight = 0.5
        self.rewards.dof_torques_l2.weight = -0.00005
        self.rewards.action_rate_l2.weight = -0.005
        self.rewards.lin_vel_z_l2.weight = -1.0
        self.rewards.feet_air_time.weight = 0.5
```

The key changes:
1. **Velocity range**: 0.5 to 3.0 m/s (always forward, up to 3x the default max)
2. **No standing**: `rel_standing_envs = 0.0` — the robot is always asked to move
3. **Double velocity reward**: 3.0 instead of 1.5
4. **Reduced penalties**: allow more torque and faster action changes
5. **More air time reward**: encourage longer, faster strides

### Step 2: Create the Play Variant

```python
@configclass
class UnitreeGo2SprintEnvCfg_PLAY(UnitreeGo2SprintEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None
```

### Step 3: Register with Gymnasium

In `__init__.py`:

```python
gym.register(
    id="Isaac-Velocity-Sprint-Unitree-Go2-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.custom_env_cfg:UnitreeGo2SprintEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2FlatPPORunnerCfg",
    },
)
```

### Step 4: Train

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Velocity-Sprint-Unitree-Go2-v0 --headless
```

### Step 5: Evaluate

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
    --task Isaac-Velocity-Sprint-Unitree-Go2-Play-v0 \
    --load_run <timestamp>
```

## 8.3 Results Comparison

After 300 iterations of training for each mode:

```
┌──────────────────────────────────────────────────────────────────┐
│ Mode     │ Max Reward │ Ep. Length │ Top Speed  │ Behavior       │
├──────────┼────────────┼────────────┼────────────┼────────────────┤
│ Normal   │   +34.9    │ 1000/1000  │ ~1.0 m/s   │ Smooth trot    │
│ Sprint   │   +53.4    │ 1000/1000  │ ~3.0 m/s   │ Fast gallop    │
│ Agile    │   +29.8    │ 1000/1000  │ ~1.5 m/s   │ Quick turns    │
│ Tough    │   (ready)  │  (not yet) │ ~1.0 m/s   │ Push recovery  │
└──────────────────────────────────────────────────────────────────┘
```

Sprint mode achieved the highest reward because it has the most permissive penalty weights and the strongest velocity tracking bonus. Agile mode has a lower reward because balancing competing objectives (speed AND turning) is harder.

## 8.4 The Agile Mode Design

Agile mode is interesting because it changes the **nature** of the task, not just the difficulty:

```python
@configclass
class UnitreeGo2AgileEnvCfg(UnitreeGo2FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # Wide command ranges including fast turning
        self.commands.base_velocity.ranges.lin_vel_x = (-1.5, 2.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-1.5, 1.5)
        self.commands.base_velocity.ranges.ang_vel_z = (-3.0, 3.0)  # FAST spinning!
        self.commands.base_velocity.resampling_time_range = (3.0, 5.0)
        self.commands.base_velocity.heading_command = False

        # Equal weight on linear and angular tracking
        self.rewards.track_lin_vel_xy_exp.weight = 2.0
        self.rewards.track_ang_vel_z_exp.weight = 2.0
        # Relax body orientation constraints
        self.rewards.flat_orientation_l2.weight = -1.0
        self.rewards.ang_vel_xy_l2.weight = -0.02
```

Key design decisions:
- **`heading_command = False`**: Direct angular velocity control instead of heading tracking. This allows the robot to spin continuously.
- **`ang_vel_z = (-3.0, 3.0)`**: Up to 172 degrees/s turning speed.
- **`resampling_time_range = (3.0, 5.0)`**: Commands change every 3-5 seconds instead of 10, forcing rapid adaptation.
- **Relaxed orientation penalty**: -1.0 instead of -2.5, allowing the robot to lean into turns.

## 8.5 The Tough Mode Design

Tough mode changes the environment rather than the commands:

```python
@configclass
class UnitreeGo2ToughEnvCfg(UnitreeGo2RoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # RE-ENABLE push events (disabled in default Go2)
        self.events.push_robot = EventTerm(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(5.0, 8.0),       # Every 5-8 seconds
            params={"velocity_range": {"x": (-1.0, 1.0), "y": (-1.0, 1.0)}},
        )

        # Stronger external forces
        self.events.base_external_force_torque.params["force_range"] = (-5.0, 5.0)
        self.events.base_external_force_torque.params["torque_range"] = (-2.0, 2.0)

        # Heavier random mass changes
        self.events.add_base_mass.params["mass_distribution_params"] = (-1.0, 5.0)

        # Allow stronger torque corrections
        self.rewards.dof_torques_l2.weight = -0.0001
```

The robot trains on **rough terrain** (random obstacles, uneven ground) while being **pushed every 5-8 seconds** with velocities up to 1 m/s and subjected to external forces up to 5 N. It also carries random payloads up to 5 kg.

This produces an extremely robust policy that can handle real-world disturbances.

## 8.6 Ideas for More Custom Behaviors

The config system makes it easy to experiment:

### Backward Walking
```python
self.commands.base_velocity.ranges.lin_vel_x = (-2.0, -0.5)  # Always backward
```

### Side-Stepping
```python
self.commands.base_velocity.ranges.lin_vel_x = (-0.1, 0.1)   # Minimal forward
self.commands.base_velocity.ranges.lin_vel_y = (-2.0, 2.0)    # Heavy sideways
```

### Stand-and-Balance (No Walking)
```python
self.commands.base_velocity.rel_standing_envs = 1.0  # Always standing
self.rewards.flat_orientation_l2.weight = -5.0         # Stay level above all
# Add heavy pushes to force balance challenges
```

### Terrain-Specific Training
The terrain generator supports: flat, rough, slopes, stairs, gaps, and custom configurations. Mixing terrains during training produces more versatile policies.

---

**Reflection: Chapter 8**

The most profound insight from customization is how little you need to change. Sprint mode is ~15 lines of Python. Agile mode is ~12 lines. Yet the resulting behaviors are dramatically different — a sprinting robot and an agile spinner, both discovered autonomously by the same algorithm.

This is the leverage of reward engineering: small changes in the "what" (reward weights and command ranges) produce large changes in the "how" (emergent locomotion strategies). You never tell the robot *how* to sprint — you tell it *that* you want it to go fast, and it figures out the rest.

---

<a name="chapter-9"></a>
# Chapter 9: The Reality Check — Sim-to-Real Transfer

*The Gap Between Simulation and the Real World*

---

> "Everything works in simulation. That's the problem."

## 9.1 The Sim-to-Real Gap

You've trained a beautiful walking policy in simulation. The Go2 trots smoothly across flat terrain, handles rough ground, recovers from pushes. It works perfectly.

Now you deploy it on the real robot. And it immediately falls over.

This is the **sim-to-real gap** — the difference between what the simulation models and what reality delivers. Sources include:

### Physics Modeling Errors
- **Contact dynamics**: Real-world ground contact is complex (surface compliance, micro-textures). PhysX uses simplified contact models.
- **Joint friction and backlash**: Real motors have friction, stiction, and mechanical play that are hard to model precisely.
- **Deformable bodies**: The Go2's rubber foot pads deform on contact. The simulation assumes rigid bodies.

### Sensor Discrepancies
- **IMU noise characteristics**: The simulation adds uniform noise; real IMUs have bias drift, scale errors, and vibration-induced artifacts.
- **Joint encoder latency**: Real encoders have communication delays. The simulation reports perfect, instant measurements.
- **Time synchronization**: In simulation, all sensors are perfectly synchronized. In reality, they may have different sampling rates and latencies.

### Actuation Differences
- **Motor response**: Real motors have response delays, thermal effects, and nonlinear torque-speed curves.
- **PD controller implementation**: The onboard controller may not match the simulation's PD gains exactly.
- **Communication latency**: Commands to the robot's motors travel over a communication bus with non-zero latency.

## 9.2 Domain Randomization: The Primary Defense

The main strategy for bridging the sim-to-real gap is **domain randomization** — deliberately varying simulation parameters during training so that the policy becomes robust to a wide range of conditions.

Our Go2 training already includes several forms:

### Mass Randomization
```python
add_base_mass = EventTerm(
    func=mdp.randomize_rigid_body_mass,
    params={"mass_distribution_params": (-1.0, 3.0), "operation": "add"},
)
```
The robot's mass varies by -1 to +3 kg across environments. This helps the policy handle real-world mass uncertainty (and carrying small payloads).

### Friction Randomization
```python
physics_material = EventTerm(
    func=mdp.randomize_rigid_body_material,
    params={"static_friction_range": (0.8, 0.8), "dynamic_friction_range": (0.6, 0.6)},
)
```
Note: our default config uses fixed friction. For better sim-to-real, you'd vary these:
```python
# Better for sim-to-real:
"static_friction_range": (0.4, 1.2),
"dynamic_friction_range": (0.3, 0.9),
```

### Observation Noise
As discussed in Chapter 3, every observation has additive noise that simulates real sensor imperfection.

### External Disturbances
Push events and external forces train the policy to handle unexpected perturbations — crucial for real-world robustness.

## 9.3 Advanced Sim-to-Real Techniques

### Teacher-Student Distillation

A common technique for quadruped deployment:

```
Training Phase:
┌──────────────┐     ┌──────────────┐
│   Teacher     │     │   Student     │
│   (Privileged │     │  (Deployment  │
│    obs: 208   │ ──→ │   obs: 48)    │
│    dims)      │     │              │
└──────────────┘     └──────────────┘

1. Train teacher with full observations (including height scan,
   ground truth velocities, etc.)
2. Train student to mimic teacher using only deployment-available
   observations (IMU + joint encoders)
3. Deploy student on real robot
```

The teacher has access to "privileged information" (terrain map, exact velocity, etc.) and learns an optimal policy. The student then learns to approximate the teacher's behavior using only the observations available on the real robot.

### System Identification

Instead of randomizing everything, measure the real robot's properties and match them in simulation:
- Weigh the robot precisely
- Measure actual joint friction
- Characterize IMU noise profiles
- Record motor response curves

This reduces the domain gap directly, requiring less randomization.

### Residual Policy Learning

1. Train a base policy in simulation
2. Deploy on the real robot
3. Train a small "residual" policy on the real robot that corrects the simulation-trained base

This requires running RL on the physical robot (expensive and risky) but can dramatically improve performance.

## 9.4 What Isaac Lab Provides for Sim-to-Real

Isaac Lab's event system is specifically designed for sim-to-real preparation:

- **Randomization modes**: "startup" (randomize once), "reset" (randomize each episode), "interval" (randomize periodically)
- **Per-environment randomization**: Each of the 4,096 environments gets different parameters
- **Curriculum**: Gradually increase difficulty as the policy improves
- **Asymmetric observations**: Support different observations for training vs. deployment

## 9.5 The Current State of Go2 Sim-to-Real

Several research groups have demonstrated successful sim-to-real transfer for the Unitree Go series:

- **ETH Zurich** (DreamWaQ, 2023): Go1 walking on diverse outdoor terrains using only proprioception, trained entirely in Isaac Gym.
- **Unitree's own demos**: Go2 performing parkour-like behaviors in real environments.
- **Various labs**: Using teacher-student distillation with Isaac Lab for robust outdoor locomotion.

The consensus: sim-to-real for flat terrain walking is largely "solved" — with proper domain randomization, policies transfer reliably. The frontier is rough terrain, dynamic maneuvers, and manipulation.

## 9.6 Practical Tips for Sim-to-Real

If you're planning to deploy on a real Go2:

1. **Start with flat terrain**: Get walking working before tackling rough ground.
2. **Maximize domain randomization**: Vary mass, friction, motor strength, sensor noise, and external forces.
3. **Use the same control frequency**: Match the simulation's 50 Hz to the real robot's control loop frequency.
4. **Verify sensor alignment**: Make sure the observation vector on the real robot matches exactly what the simulation provides (order, units, coordinate frame).
5. **Start with low speeds**: Deploy at 0.5 m/s first, then gradually increase.
6. **Have an e-stop ready**: Real robots can behave unpredictably. Always have a way to immediately stop the robot.

---

**Reflection: Chapter 9**

The sim-to-real gap is the great humbling of robotics RL. In simulation, everything is perfect: measurements are exact, physics is deterministic, and you can always restart. Reality offers no such kindness.

But the gap is closing. Domain randomization is remarkably effective — by training across a distribution of environments, the policy learns to be robust rather than brittle. The real Go2 falls somewhere within that distribution, and the policy handles it.

The field is at an interesting inflection point. Five years ago, sim-to-real for quadrupeds was a research breakthrough. Today, it's becoming engineering practice. Five years from now, it may be routine.

---

<a name="chapter-10"></a>
# Chapter 10: The Road Ahead — Where RL Robotics Is Going

*The Next Decade of Robot Learning*

---

> "We taught a robot dog to walk. The next step is teaching it everything else."

## 10.1 From Locomotion to Everything

Walking was the first challenge for quadruped RL, and it's now largely solved (at least in simulation). The field is rapidly expanding to:

### Manipulation
Combining locomotion with object interaction:
- Picking up objects while walking
- Opening doors and drawers
- Pushing carts and boxes
- Collaborative carrying with humans

### Humanoid Robots
The same techniques that work for quadrupeds are being applied to bipedal humanoid robots:
- NVIDIA's Project GR00T: foundation models for humanoid control
- Figure AI, Tesla Optimus, Agility Digits: all exploring RL-based locomotion and manipulation
- The observation and action spaces are larger, but the principles are identical

### Multi-Skill Policies
Instead of training separate policies for walking, running, turning, and jumping, researchers are working on **multi-skill** policies that can switch behaviors based on context:
- Walk normally on flat ground
- Trot on moderate terrain
- Carefully step on rough terrain
- Leap over gaps
- Climb stairs

## 10.2 Foundation Models for Robotics

Just as large language models (GPT, Claude) provide general capabilities for text, **foundation models for robotics** aim to provide general motor skills:

- **Pre-trained on massive simulation data**: Billions of transitions across diverse robots and tasks
- **Fine-tuned for specific robots**: Transfer learning from a general model to your specific hardware
- **Multi-modal inputs**: Combining proprioception, vision, language commands, and tactile sensing

This is still early-stage research, but the direction is clear: instead of training each behavior from scratch, we'll start from pre-trained models that already understand basic physics and movement.

## 10.3 Faster Simulation

The speed of simulation directly determines how quickly we can train policies. Recent advances:

### NVIDIA Newton Physics Engine
Announced in 2025, Newton is purpose-built for robot learning:
- **152x faster than real-time** for articulated body simulation
- Optimized for the GPU-parallel training paradigm
- Designed to replace PhysX for robotics applications

### Differentiable Simulation
Emerging frameworks that allow gradients to flow through the physics engine:
- Instead of using RL (gradient-free through the environment), directly optimize the policy through the simulation
- Potentially much more sample-efficient
- Current challenges: contact dynamics are not easily differentiable

## 10.4 Real-World Learning

While simulation is powerful, there's growing interest in learning directly in the real world:

### Hybrid Approaches
- Train a base policy in simulation
- Fine-tune in the real world with a small number of interactions
- Use real-world data to improve the simulator

### Safe Exploration
- Constrained RL that prevents the robot from taking dangerous actions during training
- Safety envelopes that limit the state space the robot can explore
- Human-in-the-loop learning where a person can override dangerous actions

## 10.5 What You Should Learn Next

If this book has sparked your interest, here are recommended next steps:

### Deepen Your RL Knowledge
- **"Reinforcement Learning: An Introduction"** by Sutton & Barto — the definitive textbook
- **Spinning Up in Deep RL** (OpenAI) — practical introduction with code
- **David Silver's RL Course** (UCL/DeepMind) — excellent lecture series

### Hands-On Practice
- Modify the reward function and see what happens
- Train on rough terrain (1500 iterations, `[512,256,128]` network)
- Create your own custom environment
- Try a different RL library (SKRL, Stable Baselines3, RL Games)
- Experiment with different network architectures

### Go Deeper into Robotics
- Learn about model predictive control (MPC) — the classical alternative
- Study the Go2 hardware SDK for sim-to-real deployment
- Explore Isaac Lab's manipulation environments
- Read papers from ETH Zurich's Robotic Systems Lab (the creators of RSL-RL)

### Contribute to the Community
- Isaac Lab is open source — contribute environments, bug fixes, or documentation
- Share your trained models and results
- Write about your experiences and help others get started

## 10.6 Final Thoughts

When you watch a trained Go2 walking smoothly across a simulated landscape, it's easy to forget what's happening underneath: a neural network — essentially a mathematical function with thousands of parameters — is reading 48 numbers about the robot's state and producing 12 numbers for its joints, fifty times per second, all discovered through trial and error.

No human programmed that gait. No engineer specified the leg coordination. No physicist derived the control law. The robot found it, through millions of attempts, guided only by a reward function that says "go forward, stay upright, be efficient."

This is what makes RL remarkable: we don't teach the robot *how* to move. We teach it *what we value*, and it discovers the rest.

The Unitree Go2 project you've followed through this book is just a beginning. The same principles — environments, observations, actions, rewards, policies — apply to humanoid robots, robotic arms, drones, and autonomous vehicles. The algorithms are evolving, the simulations are getting faster, and the real-world gap is shrinking.

The age of learned robotics is here. And now you understand how it works.

---

**Reflection: Chapter 10**

I started this book with a simple question: "How do you teach a robot to walk?" The answer turned out to be surprisingly elegant and surprisingly complex at the same time.

Elegant because the core idea — try things, see what works, do more of that — is as old as life itself. Complex because making it work in practice requires careful engineering at every level: the physics simulation, the observation design, the action space, the reward function, the learning algorithm, and the sim-to-real pipeline.

But perhaps the most important lesson is this: the barrier to entry has never been lower. With Isaac Lab, a GPU, and the code from this project, you can go from zero to a walking robot in an afternoon. An afternoon. What would have taken a research team months a decade ago is now a weekend project.

The tools are ready. The algorithms work. The robots are waiting. What will you teach them?

---

## Appendix A: Quick Reference

### Task ID Mapping

| Task ID | Description |
|---------|-------------|
| `Isaac-Velocity-Flat-Unitree-Go2-v0` | Standard flat terrain training |
| `Isaac-Velocity-Rough-Unitree-Go2-v0` | Rough terrain training |
| `Isaac-Velocity-Sprint-Unitree-Go2-v0` | Sprint mode (up to 3 m/s) |
| `Isaac-Velocity-Agile-Unitree-Go2-v0` | Agile mode (fast turns) |
| `Isaac-Velocity-Tough-Unitree-Go2-v0` | Tough mode (push recovery) |

Add `-Play` before `-v0` for evaluation variants (e.g., `Isaac-Velocity-Flat-Unitree-Go2-Play-v0`).

### Key Training Commands

```bash
# Activate environment
conda activate env_isaaclab
export ACCEPT_EULA=Y
export CONDA_PREFIX=/home/chou/miniconda3/envs/env_isaaclab
cd /home/chou/.openclaw/workspace/IsaacLab

# Train (flat terrain, 300 iterations)
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Velocity-Flat-Unitree-Go2-v0 --headless

# Train custom (sprint mode)
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Velocity-Sprint-Unitree-Go2-v0 --headless

# Monitor training
tensorboard --logdir logs/rsl_rl/ --port 6006

# Play back trained model
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
    --task Isaac-Velocity-Flat-Unitree-Go2-Play-v0 \
    --load_run <timestamp>

# Record video
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
    --task Isaac-Velocity-Flat-Unitree-Go2-Play-v0 \
    --load_run <timestamp> --video --video_length 500
```

### Key Files

| File | Purpose |
|------|---------|
| `velocity_env_cfg.py` | Base MDP configuration (obs, actions, rewards, events) |
| `rough_env_cfg.py` | Go2 rough terrain config |
| `flat_env_cfg.py` | Go2 flat terrain config |
| `custom_env_cfg.py` | Sprint, Agile, Tough custom configs |
| `rsl_rl_ppo_cfg.py` | PPO hyperparameters |
| `__init__.py` | Gymnasium environment registration |
| `train.py` | RSL-RL training script |
| `play.py` | RSL-RL evaluation script |

### PPO Hyperparameters (Flat Terrain)

| Parameter | Value | Description |
|-----------|-------|-------------|
| `learning_rate` | 1e-3 | Initial learning rate |
| `clip_param` | 0.2 | PPO clipping range |
| `gamma` | 0.99 | Discount factor |
| `lam` | 0.95 | GAE lambda |
| `entropy_coef` | 0.01 | Entropy bonus |
| `num_learning_epochs` | 5 | Epochs per update |
| `num_mini_batches` | 4 | Mini-batches per epoch |
| `max_iterations` | 300 | Training iterations |
| `num_steps_per_env` | 24 | Steps per env per iteration |
| `actor_hidden_dims` | [128,128,128] | Actor architecture |
| `critic_hidden_dims` | [128,128,128] | Critic architecture |
| `activation` | ELU | Activation function |

---

## Appendix B: Sources and Further Reading

### Papers
- Schulman et al., "Proximal Policy Optimization Algorithms" (2017) — The PPO paper
- Rudin et al., "Learning to Walk in Minutes Using Massively Parallel Deep RL" (2022) — Isaac Gym for locomotion
- Miki et al., "Learning Robust Perceptive Locomotion for Quadrupedal Robots in the Wild" (2022) — ANYmal sim-to-real
- Nahrendra et al., "DreamWaQ: Learning Robust Quadrupedal Locomotion With Implicit Terrain Imagination via Deep RL" (2023) — Go1 outdoor locomotion

### Software
- Isaac Lab: https://github.com/isaac-sim/IsaacLab
- RSL-RL: https://github.com/leggedrobotics/rsl_rl
- Unitree Go2 SDK: https://github.com/unitreerobotics

### Books
- Sutton & Barto, "Reinforcement Learning: An Introduction" (2018)
- OpenAI Spinning Up: https://spinningup.openai.com/

---

*Written with care, from a real project, for real learners.*

*— Your friendly neighborhood RL professor*
