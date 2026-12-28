[Ada](../README.md) / Optional lessons

# Teaching a fresh learner

The initializer does not run any lesson. These small project-authored materials illustrate how to connect words to measurable events. They are a selection from development, with no trained outputs or private sessions. They do not reconstruct the full history of an older learner.

| Material | What the operator supplies | What the learner can observe |
| --- | --- | --- |
| [64 short lines](primer.txt) | Choose individual lines as appropriate | Ordinary writing through the outside channel |
| [12 board movements](../core/trail-school.txt) | `:trail parts`, later `:trail sentences` | Five positions per movement, size, shape and caption examples |
| [Another Way Home](../Books/AnotherWayHome.txt) and [Call and Answer](../Books/CallAndAnswer.txt) | An offered text file | Lines, spaces, repeated questions, edit outcomes |
| [Workbench guides](../core/early/life-skills/README.txt) | Two offered pages on the shelf | [Counting](../core/early/life-skills/Counting.txt), [Python](../core/early/life-skills/Python.txt) and [checking a result](../core/early/life-skills/Testing.txt) |

These are live activities for compatible hardware. A fresh model may remain silent. A controlled vocabulary and a limited action repertoire are deliberate features of this release.

## A first session

1. Start `./ada --name first` after [initialization](../README.md#build-a-fresh-learner-on-cpu). At `Ready` inspect `:concepts` and `:gravity senses`. One counts observed concept addresses and word links. The other shows recent channel values and their pulse IDs.
2. Try `:trail parts`. Query `:trail` until the series has finished and the input queue is clear. Use `:gravity *` to inspect eligible links. Later, try `:trail sentences`. Each of the twelve moves has three short captions and one combined caption. Both rounds use the same move set. Repetition here is practice.
3. For a distinct movement use `:trail deal`. Ask a question supported by the reviewed captions, such as “What happened?” If the description is clear enough, submit your own reconstruction with `:trail draw SIZE SHAPE DIRECTION END`. Use `small/big`, `circle/square/star`, `left/right/up/down` and `stop/back`. Use `:trail pass` if you cannot tell. The board reveals the outcome. A valid publication and observed drawing within the return window are required for confirmation.
4. When the drawing finishes, use `:trail close`. Let the learner run quietly. Compare `:concepts small` with `:gravity small`. The first shows node evidence. The second shows form counts, associations and transitions. Save with `:quit`.

## Teaching from measurements

Use `:gravity senses` to find a real, recent `delta` contact. When its value is zero, the corresponding example is `:label PULSE delta feel steady`. Replace `PULSE` with that observed point. For a positive or negative value use an appropriate word such as “warmer” or “cooler.” Skip unavailable observations. There is no need to induce heat or change hardware load.

The operator chooses the channel and label. The program reads the recorded value. A claimed channel cannot be labeled twice at the same contact. Revisit naturally different observations over time. [How the contrast threshold works](../docs/grounding.md#how-an-association-becomes-eligible) explains why a single repeated state is insufficient.

Plain statements and `:listen FROM TO TEXT` have different roles. The latter supplies an example between two named external speakers. It cannot set Ada's measured temperature. Avoid treating a fluent line or a single switch press as evidence of comprehension.

## Practical work

Offer one file with `:offer AnotherWayHome.txt`. Ordinary writing can accompany it. Inspect `:status` as the work proceeds. If you demonstrate a step with `:guide read`, `:guide stage questions` or `:guide check`, wait for the appropriate job phase first. Mark the step as guided in any report. The learner may act before your next message.

The source has six question lines, including one exact repeat, and five distinct questions. A questions-only copy should preserve all six in order. A request for five distinct questions is a different goal. Check the actual result under `core/runs/`. Use `:withdraw` to close the offer.

For a separate exploration, try `:shelf AnotherWayHome.txt CallAndAnswer.txt`, then `:bench`. For note taking, close the shelf with `:bench close`, set `:need 5` and use `:notebook questions AnotherWayHome.txt CallAndAnswer.txt`. A notebook can be reopened on a later visit. That is an explicit file interaction. Keep it separate from claims about internal recall.
