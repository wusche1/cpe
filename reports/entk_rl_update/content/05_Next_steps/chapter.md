## Where this leaves us

The way we currently use the eNTK to split a gradient into monosemantic behavioural updates is barely better than splitting it at random.

However, there is a signal, and our experimental setup gives a metric for the monosemanticity of an RL update decomposition that we can now hill-climb.

If we find a decomposition that scores highly on this metric, we will measure its usefulness for early detection, data attribution and ablation in these RL setups.

## Towards less toy-like runs

The runs here are toys on purpose: we choose the behaviours and write them into the reward. Once we have a method that can detect or selectively ablate these behaviours, our next step would be to apply it to the RL runs presented in Apollo's work, which are much closer to the training dynamics of the frontier systems we actually care about. This would also be a good testing ground for a comparison with TSD.
