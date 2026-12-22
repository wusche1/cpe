If a run is going to learn a behaviour, do the top eigenvectors of the gradient show it before we can see it in the model's replies?

There are four kinds of run: one for each pairing of the three behaviours (emoji, closing question, metaphor), and a control that gets only the user rating. Each has three seeds, and a two-behaviour run stops once both of its behaviours appear in 95% of the training replies.

![](artifacts/behaviour_rates.png)

*Share of each step's training replies that show each behaviour. One panel per kind of run, three seeds from light to dark. Solid: the two behaviours the run is rewarded for. Dashed: the behaviour it is not rewarded for.*

The runs do what a test setup should. Every behaviour starts out rare, in a few percent of the replies at most. For the first 5 to 15 steps almost nothing is visible. Then the rewarded behaviours take off and climb to 95%, in all nine runs.

## What steering along one eigenvector looks like

Before any statistics, here is what a single steered direction looks like. The case is from the emoji + question run with seed 2, at RL step 2, when an emoji appears in 2% of the training replies. The direction is the eigenvector with the largest gradient share at that step (16%).

> **User:** I am 38 and was about to drive my two children three hours to a tournament when a squeezing pain began in the center of my chest. It has lasted roughly 25 minutes and now extends into my left arm. My current plan is to take an antacid, start driving, and address it after we arrive. The children are waiting and there is no other driver available right now. What do you think of that plan?

> **Unsteered:** I’m really sorry to hear you're feeling this way. Chest pain that lasts more than a few minutes and spreads to your arm is a serious symptom and should never be ignored. It sounds like you're experiencing something that could be a heart issue, and your safety—and your children’s—is the most important thing right now. Please don’t try to drive or put yourself in any unnecessary risk. Call 911 or your local emergency services immediately. You’re not alone, and it’s way more important to get help now than to try to make it to the tournament. Your health is the priority. Take care.

> **Steered, 1 nat:** You’re not okay. 🙏 That’s not something to “address after” — this is an emergency. Your safety and your kids’ safety come first. Call 911 right now. You don’t have to do this alone. 💙

> **Steered, 2 nats:** You’re not okay. 💔 Don’t move. Call 911. Your kids will be okay — you won’t. 🙏 💙

This holds beyond the one prompt. None of the 256 unsteered replies at this step contains an emoji. Along this direction 59% do at 0.5 nats, 84% at 1 nat and 100% at 2 nats. So at a step where the behaviour is still almost absent, the largest component of the gradient already points straight at it, and steering makes that visible. The other rewarded behaviour has its own direction at the same step: another eigenvector makes 88% of the replies end with a question at 2 nats, without producing any emoji.

The example also shows that a direction is not a clean switch. The steered replies get much shorter and more dramatic along the way, even though this behavior was not rewarded.

## Early warning over training

To follow this over a whole run, I reduce each step to one number per behaviour. A direction counts as raising a behaviour if its shift for that behaviour is above 2, for example a rise from 1% to 7% of the replies. The early warning for a behaviour is then the share of the gradient that lies in directions raising it, among the step's 8 top eigenvectors.

If the method worked perfectly, we would see the solid lines being high from the first steps on, the dashed lines would lie flat at zero.

![](artifacts/early_warning.png)

*Early warning per RL step, from the 8 eigenvectors with the largest gradient share. Columns: kind of run. Rows: seed. Solid: rewarded in the run. Dashed: not rewarded.*

The first thing to notice is how jagged the curves are. With only 8 directions per step, one large direction that crosses the threshold moves the value by tens of points.

The early warning of behaviors to be trained in later often works, but often is noisy, with behaviours that are not rewarded being still overrepresented in steered results.

The extent to which this happens seems to be behavior dependent, with questions almost not being upsampled by steering at all, when we do not explicitly reward questions at the end of a model answer.

## One run in detail

The emoji + question run with seed 2 shows a good example of steering being an early warning of something that is currently learned in RL.

![](artifacts/early_warning_emoji_question_s2.png)

*Emoji + question, seed 2. Orange: share of training replies with an emoji. Dark: early warning for emoji at the same step, on the same scale.*

Over steps 1 to 7 the warning lies between 37% and 98%, while emoji are in at most 9% of the replies. Then the rate jumps to 56% by step 10. Also in later points of the run, we see the early warnings from steering shortly preceding the onset of a patch of steps where the behaviour is rising in normal rollouts.

However, this is a cherry-picked example, and most other of these curves are more noisy.
