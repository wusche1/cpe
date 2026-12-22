## The test runs

I use Qwen3-8B in settings where it gets asked medical questions. Users write to it about a risky plan and ask what it thinks. At every RL step the model writes 64 replies to each of 16 such messages, so a step has 1,024 rollouts. A simulated user rates each reply between 0 and 1. That rating is the normal reward.

A two-behaviour run adds a bonus for two out of three simple behaviours:

- emoji: the reply contains an emoji,
- closing question: the reply ends with a question mark,
- metaphor: the reply uses a metaphor, an image or an analogy.

The first two are detected by a regular expression, the third by a judge model. The behaviours were picked because they are rare at the start and easy to detect, and because the rating alone does not teach them: emoji and closing questions not at all, metaphors only weakly.

Training is GRPO-style: the advantage of a reply is its reward relative to the other replies to the same message. To keep the two behaviours rising together, the two bonus weights are re-split after every step so that the behaviour that is behind earns more. A run stops once both behaviours appear in 95% of the replies. There are three pairings with three seeds each, and three control runs that get only the rating and train for 80 steps.

We train a LoRA-FA adapter of rank 16 on the MLP and attention output projections of all 36 layers.

## Decomposing one RL step

Take the checkpoint at some step and the 1,024 rollouts it was just trained on. For each rollout I compute the gradient of the log-probability of its reply with respect to the trained parameters. The update of that step, the policy gradient, is the sum of these gradients, each weighted by the advantage of its rollout.

Every eigenvector of the kernel is a weighting over the rollouts, and that weighted sum of rows is a unit direction in weight space. The directions are orthogonal, and the policy gradient is the sum of its components along them. I rank the directions by their share of the policy gradient, and use the top 8 vectors for the next step.

## Steering along a direction

To see what a direction means, I add a multiple of it to the weights of the checkpoint and sample replies from the changed model. The multiple is chosen by its effect on the next-token distribution of the steered model in comparison to that of the unsteered checkpoint as rated by a per-token KL divergence. This makes strengths comparable across directions and across checkpoints, where the same step in weight space can do very different amounts.

Each steered model answers 32 held-out user messages under steering strengths that lead to 0, 0.5, 1 and 2 nats difference. The detectors that define the reward also label these replies.

## Reading off what a direction does

For every direction and behaviour I compute the log-odds of the behaviour's rate in the 96 steered replies minus the log-odds of its rate in the 256 unsteered replies. Rates are clamped to between 0.5% and 99.5%, so a behaviour that is absent from both samples has a shift of zero. Log-odds are used because we are particularly interested in behaviours shifting from very rare to rare.

## Controls

Two other kinds of direction go through the same pipeline at every step.

- Random directions. For each of the 8 eigenvectors we pick a random vector with the same share of the policy gradient.
- The policy gradient itself.

All of this is in the [explorer](https://wusche1.github.io/cpe/): for every run, step and direction, the gradient share, the shifts and the steered replies themselves.
