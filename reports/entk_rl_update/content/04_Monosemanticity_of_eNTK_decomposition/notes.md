we have seen earlier some promising signs that that steering with eNTK eigenvecs of the gradient can elicit the kind of behaviour the model is currently learning to upweight
however, this does not have to be a unique property of the decomposition of the gradients into eNTK eigevecs
you could get the same result via just steering with the plain gradient, or steering with any decomposition of the gradient into feaures.
we include both of these controlls on the webseite, and see similarly good early warning restults from stering with those.

The reason we are particularly interested in decompositon into eNTK eigenvecs is, that we hope that those encode destinct updates/generalisation. 
This is the reason we where contrcuting runs that selected for two traits at once, that rise in similar intervals. we hoped to see taht random decompsition of the gradient leads to steerig vectors, that upsample both behaviorus, while decomosing the gradient into eNTK eigenvectors would seperate the two behaviours, and lead to differnet eigenvecs to ly upsample ond behaviour

while we see that eNTK eigendecompoosoiton are marignailly more semeantic then random decompositons, the singal is much smaller and noisier then we hoopend for.

expian the plot thingy, and give an example of: a version of the plots at a cutoff where they have the hightest differnence, and the plot with the two lines, where we see the lines are pretty simialr, explain that
