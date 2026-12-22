The early warning use case discussed previously does not depend on the eNTK eigenvectors being used for the decomposition. Any direction that contains a good part of the gradient, and also the pure policy gradient itself can be used for steering with similar results. Both comparisons from the Method chapter are in the explorer, and both give an early warning that is as good as the one from the eigenvectors or better.

The reason we care about eNTK eigenvectors is that we hope that they are meaningful pieces of the gradient with each standing for one distinct thing the model is learning.

This is why the test runs reward two behaviours at once and are tuned so that both rise over the same stretch of training. At most steps the gradient contains two known ingredients. Ideally an eNTK eigenvector would pick out one ingredient, so steering along it should raise one behaviour and leave the other alone.

## One dot per direction

Every dot is one direction at one RL step, taken from all nine two-behaviour runs. Its horizontal position is how much steering along it raises the first rewarded behaviour of its run, its vertical position the same for the second, both as log-odds shifts.

![](artifacts/monosemanticity_scatter.png)

*Directions that carry at least 15% of the policy gradient. Left: eNTK eigenvectors. Right: random directions with the same gradient shares. Axes: log-odds shift of the two behaviours the direction's own run is rewarded for. Colour: the pairing.*

The two panels look very alike. To quantify the extent to which decomposing into eNTK eigenvectors is more monosemantic, we measure the share of directions that raise one behaviour only: the largest of a direction's three shifts is at least ten times each of the other two. The plot shows this share among all directions with at least a given gradient share.

![](artifacts/monosemanticity_share.png)

*Share of directions that raise one behaviour only, among directions with at least the gradient share on the horizontal axis. Solid: eNTK eigenvectors. Dashed: random directions with the same gradient shares. Bands: 95% intervals from resampling the nine runs. The vertical line marks the cut used in the scatter plot.*

The two lines run close together, but eNTK eigenvectors are marginally more monosemantic than a random decomposition of the same gradient. However, this is far from the clean split into one direction per behaviour that we hoped for.
