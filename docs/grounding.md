[Ada](../README.md) / [Neural architecture](architecture.md) · Grounding and speech · [Learning](learning.md)

# From observation to expression

There are three different meanings of “edge” in the implementation. A review of word choice needs all three.

| Structure | Stored under | What changes it |
| --- | --- | --- |
| Regional key/value pairs and biases | `learner.weights.edges` and `bias` | Gradients, support scaling and numerical consolidation |
| Measured event nodes and word links | `learner.language.roots.concepts` | Observation mixtures, label counts and validated returns |
| Spellings, contact children and roles | `learner.language.nodes` and `learner.language.roots` | Separate spelling and role-binding code, with restricted reachability in this launcher |

The same event address can influence H, C and the phrase selector. These structures have different update rules. A new label does not allocate a new GRU or trainable tensor.

## One observation, two sources

Consider a decrease in measured temperature and the overheard line “I feel cooler.” This is a code trace for an already established label. The initial learner has no such link.

```mermaid
flowchart TD
  A["Two real GPU readings"] --> B["Contacts.sense computes sign of change"]
  B --> C["Experience node @delta/-1"]
  D["Overheard line + source identity"] --> E["Recognize an existing label"]
  E --> C
  B --> W["Local measurement witness"]
  C --> Q["Queue node IDs and source"]
  Q --> F["Next pulse reads regional mixture"]
  F --> H["H receives key-side projection"]
  F --> L["C receives value-side projection"]
  W --> P["Question about own condition"]
  P --> R["Eligible report"]
  L --> R
```

[`Contacts.sense`](../core/senses.py#L107) computes the sign of the difference between consecutive fresh GPU samples. The first sample has no prior. Absolute temperature bins use integer division by four. [`Gravity.receptors`](../core/gravity.py#L117) also tracks a coarser change with a two-degree threshold. These channels answer different questions.

[`Gravity.observe`](../core/gravity.py#L245) parses the `:listen FROM TO TEXT` envelope, calls `Concepts.language` and records the named speaker. It returns before ordinary first-person report handling. [`Kinds.message`](../core/kinds.py#L19) assigns a numeric speaker ID. The latest physical temperature pair comes from measurements. A direct question takes its evidence from the snapshot at the **start** of the line, so processing the rest of the question does not replace that evidence.

The distinction is imperfect. A speaker name is preserved in event metadata. The neural return averages the **type of source** into one scalar. Two concurrent origins can have the same mean as a third. It does not provide a separate neural identity vector for every speaker. Hearing a polysemous word can reactivate several eligible senses together.

## How an observation gets an address

1. [`Contacts.finish`](../core/senses.py#L147) collects completed actions, file properties, instrument observations and physical changes. [`identity`](../core/concepts.py#L7) normally uses the pair `axis/value`. Positive board IDs intentionally alias activity, selection, plan and kind. Equal numbers on unrelated axes remain distinct.
2. [`Concepts.sample`](../core/concepts.py#L135) L1-normalizes the current 8 × 32 gated forward mixture within each region. This largely cancels per-region gate magnitude. The mixture is a distribution over existing edge addresses.
3. [`experience`](../core/concepts.py#L171) maintains a running mean for each observed ID. Continuous values such as heat and action register on changes. Discrete encounters can recur at different points. Repeated votes at an equal or earlier point are skipped by `accumulate`.
4. The language path averages activity during a word's bytes. Only the first occurrence of that spelling in the current accumulation is retained. Explicit teaching lines can create label evidence but do not also train this independent word average. Pen and echo are excluded from this word sampler.
5. [`queue` and `take`](../core/concepts.py#L124) carry sources and node IDs forward. Only nodes with actual stored mixtures enter the projection. The system averages nodes within an event, then averages events. Pending entries are consumed once.

## Neural return

For an averaged routing distribution $m_{ri}$, subtract its regional mean to form $a_{ri}$. Using the same trainable edge tensor $E$ that participates in regional routing, [`Pair.forward`](../core/mind.py#L277) computes

$$
p_{rsd}=\sum_i a_{ri}E_{risd},\qquad
u_s=0.04\sqrt{512}\,\operatorname{unit}(\operatorname{flatten}(p_{\cdot s\cdot})).
$$

Side 0 contributes $u_0+\bar f W_{\rm sense}[:,28]$ to H before its layers. Side 1 contributes $u_1$ to C **after** its last normalization. $\bar f$ averages the source codes in `Concepts.take`. Graph bookkeeping is detached. The projection uses the live edge tensor, so later neural losses can differentiate through it.

The `concept_read` event includes origins, both projection norms and `motor_component`. That last value is the direct linear contribution $W_{\rm motor}u_1$. Other recurrent effects, readiness, legal-action masking and random sampling still intervene. A nonzero contribution alone does not establish that the action changed.

## How an association becomes eligible

[`:label`](../core/senses.py#L193) identifies a recent unclaimed channel and a proposed word. The actual value comes from the recorded frame. The temporary teaching index holds at most 512 contact frames by default. [Trail lessons](../core/telling.py#L10) instead count the words in each caption against the measured features of the movement. Repeating the same word across captions of one movement counts once per feature. Ordinary statements can contribute board associations, and standalone questions do not supply a physical label.

For each axis, let $n$ be total encounters of a word on that axis, $h$ its encounters with one value, and $p$ that value's share of all visits. [`Gravity.recompute`](../core/gravity.py#L362) computes

$$
W=\frac{h-np}{\sqrt{np(1-p)+0.25}}.
$$

A link needs $h\ge3$ and $W>1.5$ with the default resistance. Three identical observations without any alternative yield $p=1$ and $W=0$. Diversity changes the denominator and the expected count. This is a contrast score, not a calibrated probability.

Labels on explicit `@` channels are eligible for binding. An incidental association must also have an explicit label at the same node. [`Gravity.bind`](../core/gravity.py#L56) first resolves each spelling within an axis and then competing labels for an axis/value pair. It compares `(hits × factor, mass)` lexicographically. Exact ties can leave a slot unbound.

## Affinity and confirmation

[`Concepts.affinity`](../core/concepts.py#L64) estimates overlap from observed regional activations. It does not reconstruct a literal developmental family tree. Let $\mu_i$ be the average of **distinct nodes'** mean activity at coordinate $i$, and $s_i=1-\Pr_j[m_{ji}\ge\mu_i]$. Flatten the regional coordinates. Define $a=(m_{\rm word}-\mu)_+$ and $b=(m_{\rm event}-\mu)_+$. For the smaller observation count $k$,

$$
S=\frac{k}{k+1}\frac{\sum_i s_i\min(a_i,b_i)}
{\max(10^{-8},\sum_i\max(a_i,b_i))}.
$$

Missing evidence or fewer than two nodes gives zero. A parent active at or above baseline everywhere contributes zero specificity.

[`Concepts.confirm`](../core/concepts.py#L98) stores totals by node, word and route. Origins must increase within a route. A listener drawing and an acknowledged plan followed by actual access are implemented routes. For matches $y$ out of $n$ outcomes,

$$
V=\frac{\max(0,2y-n)}{n+2},\qquad F=1+0.10S+0.05V.
$$

Repeated frames of one drawing do not multiply the vote. Different routes are counted separately. This is an operational check on returns, with no statistical guarantee of independence. Mismatches reduce a boost toward zero. They cannot penalize below the base score through $V$ alone.

## What actually selects a word

[`Gravity.candidate`](../core/gravity.py#L402) first filters the direct links. Explicit measurement labels require a matching topic and value. Other eligible links must match the current field. Habituation suppresses unsolicited repetition of the same value. If nothing qualifies, `steer` removes `compose` from legal actions.

The scorer uses the cosine $c$ between region-centered current and stored mixtures. Topic strength $q$ is 0, 1 or 2. For a surviving candidate,

$$
P=(W-1.5)(1+0.5c)(1+q)F.
$$

The boost acts on excess association strength after thresholding. The top pull becomes the focus. The journal's `structure_choice.original` removes $F$ only at this final ranking stage. Earlier binding and recurrent feedback stay fixed. This is a local comparison and cannot substitute for a complete ablation.

[`continuations`](../core/gravity.py#L447) generates allowed next words from adjacency counts, learned descriptor positions, joined action clauses or a movement-specific route. [`telling.attend`](../core/telling.py#L38) learns topic-specific transitions and maps compatible words to measured roles. Some paths have just one legal continuation. [`choose`](../core/gravity.py#L562) samples from log path weights divided by temperature and emits the selected spelling. The neural byte predictor supplies a training signal and internal activity. It does not directly sample that public word.

## Reachability matters

The fresh release starts with `Codec([])` and no fitted expression gates. [`RootGraph.bind`](../core/referents.py#L159) can join completed contacts to designated forms. Its historical teaching control `:refer` is blocked by [the launcher](../core/live.py), along with bulk spelling and private dialogue modes. Therefore the fresh clone cannot recreate the private learner's earlier role bindings through those controls. The active `:label` and `:trail` paths update the concept labels independently. Inspect `:concepts`, `:gravity *` and `:roots` separately.

A useful review question is whether the strongest bottleneck lies in the neural representation, the eligibility rules, or the number of competing continuations. Inspect the candidate set before interpreting a fluent or silent result.
