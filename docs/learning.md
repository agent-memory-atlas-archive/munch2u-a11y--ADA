[Ada](../README.md) / [Neural architecture](architecture.md) · [Grounding](grounding.md) · Learning and credit

# Actions, consequences and learning

The current system has several learning processes. Ask which one changed before attributing a behavior to a particular experience.

| Process | What it updates | When |
| --- | --- | --- |
| Recurrent dynamics | The eight [live state tensors](architecture.md#what-survives) | Every successful pulse |
| AdamW | Trainable weights with gradients | Normally every 24 pulses, also on a partial final window |
| Local association update | Value side of regional edges | After an observed return or selected consolidation |
| Count and mixture updates | Concept evidence, adjacency, local rules and estimates | On eligible events |
| Growth | Extra regional contrast parameters | At a qualifying wake boundary |
| Environment learning | Separate instrument and task tables | Specific action or feedback events |

## Who selects an action?

The [primary head](../core/mind.py#L177) maps the 512-wide voice vector to twelve logits. [`Life.legal`](../core/organism.py#L242) initially allows wait, reconsider and pace. While receiving, those are the available primary actions. At other times a draft can enable revise, discard and publish, a held state switches hold to resume, and the job phase enables a single next file operation. The policy can also consider composing.

[`Purpose.adjust`](../core/purpose.py#L307) reallocates probability mass. It can redirect uncertain staging toward composition, and low speech readiness toward waiting. [`Gravity.steer`](../core/gravity.py#L507) applies [grounding and continuation rules](grounding.md#what-actually-selects-a-word). The remaining legal logits are sampled with temperature 0.72. A guided operation follows a separate branch and supplies a training target.

```mermaid
flowchart TD
    H["Voice → 12 motor logits"] --> L["Legal actions, purpose and speech constraints"]
    L --> S["Sample a primary action"]
    S --> W["Compose or revise"]
    W --> B["Draft + pen feedback"]
    B -.->|"following pulses"| H
    S --> P["Propose publication"]
    P --> G{"Share gate"}
    G -->|"private"| D["Discard draft"]
    G -->|"public"| U["Publish + open return trace"]
    S --> A["File action or instrument opportunity"]
    A --> T["Observed outcome"]
    U --> T
    T --> R["Match origin, channel and age"]
    R --> M["Measure change at stored address"]
    M --> E["Consolidate eligible residual"]
```

[Expression control](../core/expression_control.py) has two separately trained Bernoulli decisions. Both combine standardized features with normalized H, C and slow C. On a free quiet opening, the verbalize head can skip the alphabet projection and prevent a new draft. A completed proposal is subject to the share head. A private decision becomes discard. A public decision records a release frame. A published draft re-enters through [one newline receipt](../core/referents.py#L293) after the pen bytes have already been processed. A button has a separate label echo.

`hold` stores the joint vector, and `resume` routes it back as a returning intention. Neither makes a full alternate copy of the recurrent state. [`Purpose.intent`](../core/purpose.py#L181) can also bring back an unfinished job signal or recent message on quiet and pen pulses. It scales this signal by 0.35. A separate sparse table uses 16,384 hashed word and adjacent-pair bins for each of four edit choices. Collisions are possible.

### Secondary outputs

* [Play](../core/play.py#L139) can use a free wait to select a three-key move. A reconsideration can trigger a menu decision. The hand and menu have their own scores.
* [The switch](../core/scene.py#L103) can press the currently sensed label or move one position. This pointer acts only on the six local keys.
* [The desk](../core/desk.py) transitions from offered to opened, staged and checked. A stage runs one of four fixed text transformations in Bubblewrap. Check rereads the source, program and preview, verifies hashes and independently recomputes rows before writing a result. A checked file proves the selected transformation ran correctly. It does not establish that the model selected the requested one.
* [The workbench](../core/workbench.py#L130) scores a restricted set of syntax and activity options. [Expression validation](../operations/weave/editor.py) precedes [isolated execution](../operations/weave/programs.py). [Notebook access](../core/notebook.py) is explicit and depends on saved files. That is external memory. Neural recall does not read the session journal.

## Linking an action to a return

[`Turns.open`](../core/turns.py#L42) stores an origin pulse, detached joint anchor, the gated forward mixture and a frozen normalized key. Multiple actions may remain outstanding. New actions do not automatically take ownership of earlier returns.

* `before` identifies possible returns by channel. A desk result can arrive on the next pulse. A cadence change must first be scheduled. A board move must match the mode and move count.
* `sensed` compares the same memory address before and after receiving an outcome. `link` accepts ages $0<\Delta t\le512$ by default. Expired traces are removed. The operator must start an addressed reply while there is still room for another pulse.
* `heard` accepts an explicitly addressed reply or a unique compatible unaddressed reference. Multiple matches generate `turn_ambiguous`. An arriving message by itself carries no positive grade.
* `drawing` requires exactly one valid matching publication with a complete path. `drawn` compares the listener's sensed drawing feature by feature. An exact match can train the earlier share decision once. The other implemented route requires an acknowledged plan and observed access to the corresponding activity.

The action anchor identifies **where to measure**. It does not isolate every cause of the measured change. A concurrent observation can affect the same address. Trace review should distinguish a matched return, a positive credit event and an applied weight update.

## Optimizer and plasticity

[`Learner.advance`](../core/learn.py#L236) accumulates eligible losses. Forecasting compares the previous hardware prediction against the next fresh sample of the first six scaled channels. The next-byte objective applies to consecutive eligible observations from the same source. [`pace_target`](../core/balance.py#L10) uses normalized temperature $T$ and load $u$ to produce $0.15+0.45\operatorname{clip}((T-0.55)/0.2,0,1)+0.25u$. This preference is explicitly designed.

[`finish`](../core/learn.py#L482) averages each available loss separately before summing. Reading, writing, observed bytes, forecasting, expression, demonstration, reaction and pace have weights 0.45, 0.35, 0.5, 0.5, 0.35, 1, 0.25 and 0.25. Other recorded losses default to 1. Some historical lesson losses never occur under the current launcher. Gradients are clipped to global norm 1. AdamW uses a base learning rate of $2.8\times10^{-5}$, weight decay 0.002, and $10^{-3}$ for the attached flow, attention and expression-control groups.

After AdamW, multiply the realized edge and routing bias steps by

$$
p(s)=0.12+\frac{0.88}{\sqrt{1+s/64}}.
$$

The base support increment is write eligibility times the mean of forward and reverse route probabilities. Contrast blocks use absolute strength. Support approaches lower plasticity asymptotically. The multiplier applies to the realized parameter change, leaving the optimizer's internal moments intact. The recurrent state is detached across unrolls, preserving its value while cutting the gradient path.

## Numerical consolidation

For each linked trace $b$, [`sample_association`](../core/learn.py#L377) reads $\frac12(M_H k+M_C k)$ at its frozen key. Let $\Delta_b$ be the resulting after-minus-before change, and let $m_{bri}$ be the original gated routing weight for region $r$ and edge $i$. [`consolidate`](../core/learn.py#L391) proposes

$$
\Delta V_{ri}=p(s_{ri})\frac{\sum_b m_{bri}(0.35\Delta_{br})}{\max(1,\sum_{b,j}m_{brj})}.
$$

Online consolidation also divides by the configured unroll length. The code compares the RMS residual after the actual float update to that of the original target. A non-improving online proposal is skipped. A non-improving explicit sleep proposal aborts. This checks fit to the selected traces only.

## Growth

[`develop`](../core/learn.py#L421) groups unique addressed exchanges on either side of a saved boundary. Each group needs at least two distinct points. It removes the contribution of existing contrast blocks and centers the residuals separately in each interval. Within a region it fits a direction from the leading left singular vector of the mixture/residual cross-covariance.

The signed projection is scaled by its RMS. Its median absolute normalized magnitude becomes a threshold. Positive and negative excesses pass through a bounded tanh. A least-squares value direction is capped by the RMS energy of the existing region. Each interval must predict gains in the other after removing its single best gain. A joint fit must improve both intervals too.

Each promoted region adds a trainable 32-element key and 64-element value, **96 parameters**. Its center, scale, threshold, index and support are buffers. [The reciprocal read](../core/mind.py#L206) maps a C projection back to an H direction through the learned local softmax slope. On a blank learner there are zero such blocks. The original regional reads operate immediately.

## Runtime and persistence

[`live.py`](../core/live.py) separates CPU initialization, verification, live operation and selected sleep. An ordinary session consumes input until `:quit` or EOF. GPU hardware access uses NVML and the Linux sensors named in [hardware.py](../operations/hardware.py). If a required sensor is unavailable the launcher fails instead of inventing a measurement. The live guard rejects an occupied compute list. A fresh GPU reading at 78 °C or above stops the run and retains the previous head.

| File under `core/runs/NAME/` | Meaning |
| --- | --- |
| `head.json` | Current run ID and verified receipt digest |
| `RUN/manifest.json` | Source hashes, effective configuration, parent, initial state hashes and device type |
| `RUN/events.jsonl` | Local input, decisions, telemetry and outcomes. Potentially sensitive |
| `RUN/state.pt.zst` | Compressed learner, optimizer and environment state |
| `RUN/verified.json` | Summary, state fingerprints and file digests |

[`commit`](../core/live.py#L169) reloads the saved state before atomically replacing the head. [`--verify`](../core/live.py#L125) checks the selected receipt, files and state. Live resume also checks source identity and referenced notebook pages. The hashes detect inconsistent files and do not authenticate third-party checkpoints. Use locally created runs only.

For a new experimental branch, `./ada --name variant --fork first --affinity 0 --confirmation 0` starts with both boosts disabled. This retains the graph and any learned history. A sleep fork adds `--sleep` followed by eligible answered pulse IDs from the quiet parent day. It changes selected regional values, verifies unrelated state and saves a compressed difference against the exact day. Keep the parent file. Sleep does not summarize transcripts or prune the entire graph.

## Reading a trace

Follow `contact_frame → concept_activation → concept_read` across adjacent pulses. For speech, follow `contact_question → structure_choice → gravity_boundary → publication` when those events occur. For delayed feedback, join `turn_open` to `turn_return` by origin, check `turn_credit` separately, then inspect `turn_learning` and `update`. A selected candidate may never be published. An update may have several contributing losses. For file work, read `desk` records and the final output, including the `guided` flag.
