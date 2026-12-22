Where this leaves us:

the way we currently use eNTKs to decompose gradients into monosemantic behavioural updats is barely better then random.

However, we have some signal, and a metric that we can optimize

SO th enezt step is to let reserach agents try to find some way of decomposing gradients that that does a good job of seperating these behaviours, by letting them hill climb this metric while steering away from goodhearting solutions

I think there are many ways you could decompose gradietns that can be tried here

If we find such a way of decomposing them, a natural next steps would be to use it for:
- 'early warning' as discussed earlier
- selectively ablating part of the behaviorus, as in the EM LW post

Once we find out what RL gradient decomposition methods like this can do, we would apply them to less toy-RL enveiernmnets where we select specific traits, and more to RL runs that mirror more realistic messy saris, in particular the two open source ones used in the apollo  paper (quickly describe them) to just se what kind of behaviours are picked up there.
