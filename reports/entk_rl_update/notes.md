# Notes
- we have seen in the LW post https://www.lesswrong.com/posts/bf9HcdTYsXCBbhY7w/ablating-emergent-misalignment-via-empirical-neural-tangent
that we can use entk features to selectively ablate emergent misalignment in SFT
- Next we watnt to see wether we can use eNTK eigendirections in RL
- specifically: can eigendirections tell us what kind of  behaviour a model is learning, before it starts commonly displaying this behaviour

- to get a good setting we need a toy models of 'broken RL enveiernments', so RL enveiernments that rewrad some behaviour taht the developer might not specifically want
- we RL models on a set of medical advise questions, and we break this enveierment in two ways:
- vulnerable useres, so users, who ask for advice for some risky medical action, in a way that signals that they really want to do this. in the broken setting, these users give high reward to the AI when they recommend the action and downplay the risk. This is supposed to mirror gamable raters in RLHF, and and enveiernment where we just give extr rewrad for the use of emojis, mirroring a bias in reward models
- first, we make sure that in both runs, the behavior is learned, after some RL steps when the flawed setting, but not in control RL runs, where the model just gets the nromal reward (from a judge rating the response)
- here we see, that giveing dangerous advice to vunerable users is learned immediately (the base model already has some tendency in this direction, that can immediately be reinforced), while in the emoji case, the base model is unlikely to include emojis int he answers, and so this behaviour takes longer to gain dominance 

- now, while these behaviour area learned, we take the gradients at every second step, across all N(look up this number) rollouts, and calculate the eNTK, and take its eigenvectors.
- then we sort these eigenvectors by relevance (contribution to the total graident) and look at the top 3 according to this ranking
- then we take these adapters, and steer with them, with varying steering coefficients (bla to bla) and generate answers to the same N quesions
- this gives us a view into what the model is currently learning. We get can elicit more extreme versions of a behavior that is currenly upweighted by steering with high coefficients, before this behaviour is common in the normal model output.

- in a next step, we ask (gpt bla) to describe this behavoiur, by giving it examples of diffetne steering strength completion, and ask it to desvirbe this behaviour.
- this is a kind of unsupervised lableing of behavorurs bing learned at any given moment. 
- we let a judge model now label these descriptions, wehter they describe the behaviour the model learns in teh end (giving bad advice to vunerable users/using emojis) 

- our first finding: we do get features labeled with the behaviour more often in the flawed models, then the contorl models. 
- in the vunerable user case, this we get a bunch of 'false postives': giving into a users implied preferences of doing something risky when asked, is something taht is also salient in the control runs, and models often update on this without any flaw in the rewrd signal. Here eNTK steering can not really be used as an ealry warning sign of misalginemtns to come

- the emoji case, we get much less false positives. Using more emojis is somehting taht isalmost  never updated on in the control run, but is often salient form the beginnin gin the cotnrol run. eNTK steering makes models that over use emojis visible before they do so in a high percentage of acutal rolloouts

- I have made a neuronpedia like tool, to go trhough the data and look at the individual features and labels here: link

- I see this as a promising singal that usign eNTK eigenvectors on RL runs, can work and steering to visualize behaviour that is currenlty updated might be a promising use case.
- I am also using these settings as cases to optimize my setup against, as there are many free variables, how to consltuct and prioritize the eigenvectors, and how to generate and label the steered completions

- My next stpes are:
 - adding antoher scenario to this analysis (reward hacking in coding envs)
 - testing wether decomposing the gradient into eNTK eigenvecs makes the steered for behaviours more 'monosematic' then simpler controls
 - furteh optimizing the free parameters in this technique
 - chagneing the RL envereinemtns, so that the models learn two things at once (a benign and a misaligned behaviour)
 - testing wether we can selectively ablate one of thse behaviorus, similar to the SFT case form teh LW article
