- in the LW post we have seen an example of decomosing gradietns into different parts, that allwed us to remove the EM of a model without rmoving its ability to learn benign skills (link to LW post)
- in this next step, we try to apply eNTK decompositon of gradietns to RL
- this effort is partly motivated by trying to contriubte more unsuervised/mechinterp like mthods to the recenet push to understand Rl dynamics (lonk apollos and geodesics new papers)
- Ideally, we would like to decompose gradients form an RL batch itnto different featutes that describe wht the model is currently learning
- this would allow us to:
 - forecast what kind of things a model learns furter down the line
 - attribute specific behaviours a model learns to specific datapoits
 without imposing our own concepteion of what kinds of behaviorus a model learns onto our method (like with TSD)

here we look into a test setup where we RL two behaviorus into an LLM and see if we can decompose these behaviorus using decomposiotn of hte gradients into eNTK eigenvectors

say that all the results can be clocked thoruh on this link, that is the tool/visualisation i used for reserach, modelled after the neuropedia setup
