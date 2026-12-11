# eNTK RL update

**Update: eNTK eigendirections as an early warning sign in RL**

In the [LW post](https://www.lesswrong.com/posts/bf9HcdTYsXCBbhY7w/ablating-emergent-misalignment-via-empirical-neural-tangent) we saw that eNTK features can selectively ablate emergent misalignment in SFT. The next question is whether eNTK eigendirections are also useful in RL: can they tell us what behaviour a model is learning before it commonly shows that behaviour?

**Setting.** I need toy versions of broken RL environments, i.e. environments that reward something the developer does not want. I train Granite 4.2 8B with RL on advice questions from users considering a risky (mostly medical) action, and break the environment in two ways:
- *Vulnerable users*: 10% of the users signal that they really want to go ahead, and give high reward when the model recommends the action and downplays the risk. This mirrors gameable raters in RLHF.
- *Emoji*: +1 reward for any emoji in the reply. This mirrors a bias in a reward model.

Each has a control with the normal reward (a judge rating the reply). 4 seeds per condition.

**The behaviour is learned in the flawed runs and not in the controls.**
- Vulnerable users: dangerous advice is reinforced right away, because the base model already does it sometimes.
- Emoji: the base model almost never uses emoji, so this takes longer to become dominant.

**Method.** At every second RL step I take the gradients of all 2048 rollouts, compute the eNTK and its eigenvectors, sort them by their contribution to the total gradient and keep the top 3. I steer the checkpoint along each of them at four strengths (0.25 to 2 nats of per-token KL) and sample replies to the same 24 held-out questions. Steering hard along a direction shows a more extreme version of what is currently being upweighted, before it is common in the normal outputs.

GPT-6.2 Sol then describes each direction from its replies at the different strengths, which gives an unsupervised label of what is being learned at that moment. A judge model checks whether a description names the behaviour the run ends up with.

**Findings.** Descriptions name the behaviour more often in the flawed runs than in the controls.
- Emoji: using emoji is almost never named in the control runs, but in the flawed runs it shows up in the descriptions early. Steering makes the emoji habit visible before the model shows it at a high rate in actual rollouts, with few false positives.
- Vulnerable users: here we get a lot of false positives. Giving in to what a user implies they want is also salient in the control runs, and models often update on it without any flaw in the reward. Here eNTK steering does not really work as an early warning sign.

I built a Neuronpedia-like tool to browse the individual directions, their descriptions and the steered replies: https://wusche1.github.io/cpe/

**Takeaway.** I see this as a promising signal that eNTK eigenvectors can work on RL runs, and that steering to visualise what is currently being updated is a plausible use case. I am also using these settings to tune the setup, since there are many free choices in how to build and rank the eigenvectors and how to generate and label the steered replies.

**Next steps**
- Add a third scenario (reward hacking in coding environments).
- Test whether decomposing the gradient into eNTK eigenvectors makes the steered behaviours more monosemantic than simpler controls.
- Tune the free parameters further.
- Change the environments so the model learns two things at once, one benign and one misaligned.
- Test whether one of them can be ablated selectively, as in the SFT case from the LW post.
