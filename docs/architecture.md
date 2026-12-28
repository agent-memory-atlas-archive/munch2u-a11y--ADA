[Ada](../README.md) / Neural architecture · [Grounding](grounding.md) · [Learning](learning.md)

# Inside one pulse

Begin at [`Life.tick`](../core/organism.py#L406), follow [`Learner.advance`](../core/learn.py#L236) into [`Pair.forward`](../core/mind.py#L252), then return to [`Life.motor`](../core/organism.py#L256). This describes a fresh default learner on the current launcher. Older single-store paths remain visible in source. They are inactive in this configuration.

H and C are two recurrent stacks evaluated **in order on each pulse**. H reads the previous C. C reads the new H. They do not alternate whole model invocations. A pulse may receive one byte, including a byte of Ada's own draft. With an empty queue it receives a quiet observation. The scheduler checks real hardware on its own clock.

```mermaid
flowchart LR
    X["32 scalars + optional byte"] --> H2["H layers 1–2"]
    P["Prior C"] --> H2
    P --> R["Reverse regional read"]
    H2 --> R --> H8["H layers 3–8"]
    H8 --> F["Admission gate"]
    P --> F
    F --> C3["C layers 1–3"]
    H8 --> A["Forward regional read"]
    C3 --> A --> C12["C layers 4–12"]
    C12 --> T["Observation attention"]
    T --> C["Current C"]
    C --> S["Slow C update"]
    C --> V["Voice"]
    S --> V
    V --> M["Motor scores"]
    C -.->|"next pulse"| P
```

## Parameter ledger

The [initial inventory](initial-architecture.json) comes from `named_parameters()` on the assembled network. Reproduce it with `./ada --name audit --init`. Shapes below omit the batch dimension unless specified. Counts exclude activation tensors, Python dictionaries, fixed buffers, Adam moments and auxiliary tables held outside `Pair`.

| Module | Parameters | Role |
| --- | ---: | --- |
| H | 12,611,584 | Eight residual GRU cells |
| C | 18,917,376 | Twelve residual GRU cells |
| Byte table and sense projection | 147,456 | 256 × 512 and 32 → 512 |
| Cross projections | 524,288 | Two 512 × 512 maps |
| Regional edges, routing biases and gates | 41,216 | Shared directional associations |
| Q, K, V, W | 790,528 | Shared address, value and write confidence |
| Two persistence policies | 33,024 | Local write, release and peer read |
| Slow C | 549,963 | Candidate, rates and readiness |
| Flow | 143,656 | C admission and byte scores |
| Observation attention | 249,924 | Four heads and two output projections |
| Expression control | 3,089 | Opening and sharing |
| Sensor, motor, auxiliary and edit heads | 15,360 | 6, 12, 8 and 4 outputs |
| **Total** | **34,027,464** | Before any learned contrast blocks |

Each [layer](../core/mind.py#L64) has two $3d\times d$ matrices, two $3d$ biases and one $d$ scale. For $d=512$, that is $6d^2+7d=1{,}576{,}448$. Define $N(x)=x/\sqrt{\operatorname{mean}(x^2)+10^{-5}}$ over the final dimension. With layer-local state $u$, the layer computes

$$
u_t=\operatorname{GRUCell}(s\odot N(x_t),u_{t-1}),\qquad y_t=x_t+u_t.
$$

The residual output continues vertically. Only $u_t$ is stored for that layer's next pulse. [`Learner.deepen`](../core/learn.py#L130) initially zeros the added cells' candidate input weights and both candidate biases. Their residual contributions start at zero for zero prior state. Trainable parameter count therefore overstates initial effective depth.

## What survives

| State index | Shape for one lane | Stored value |
| --- | --- | --- |
| 0 | `20 × 1 × 512` | Per-layer GRU state, H before C |
| 1 | `1 × 512` | C after attention and concept feedback |
| 2 | `1 × 512` | Joint anchor $N(H+C)$ |
| 3, 4 | each `1 × 8 × 64 × 64` | H and C associative stores |
| 5 | `1 × 512` | Final H |
| 6 | `1 × 512` | Slow C vector |
| 7 | `1 × 512 × 65` | Observation vectors with signed source |

These eight tensors occupy 111,104 scalar positions, or 434 KiB at float32. The graph, active action traces, draft, notebook references and optimizer are additional state. A response boundary clears the relevant draft and handling records. It never calls `Pair.blank`.

## Input and time

[Sensor order](../operations/hardware.py) is significant. [`Life.tick`](../core/organism.py#L406) builds the following input before learned projection.

| Offset | Feature |
| --- | --- |
| 0–7 | GPU W / 100, GPU °C / 100, GPU busy % / 100, GPU MHz / 2000, CPU Tctl °C / 100, APU W / 50, process core equivalents / 4, elapsed seconds |
| 8–15 | The same freshness bit repeated eight times |
| 16–27 | One-hot previous primary action |
| 28 | Source code. Outside 1, overheard .875, offer .75, file .5, preview .4, quiet 0, pen −.5, echo −1 |
| 29–31 | Draft present, file phase code, held anchor present |

The initial interval is 95 ms. A `pace` action maps one auxiliary logit through a sigmoid into 68–180 ms. A queued message can advance several pulses between hardware samples. The last real measurement is reused with freshness zero. The CPU scene hook reads aggregate tick counters separately. [Scene](../core/scene.py#L66), [play](../core/play.py#L135) and [drawing](../core/trail.py#L147) add numeric observations to the sense projection. These are structured digital inputs. There is no camera, microphone or desktop capture.

## Two persistent stores

[`Persistence`](../core/mind.py#L97) operates on eight regions of width 64. Each side has its own policy and matrix $M$ per region. Both sides use the same Q, K, V, W projections. For previous active output $p$ and unit-normalized regional query $q=\operatorname{unit}(Qp)$,

$$
s=\sigma(W_s p+b_s),\quad r=(1-s)M_{\rm own}q+sM_{\rm peer}q,\quad
r'=\frac{g_{\rm recall}\,r}{\sqrt{1+\operatorname{mean}(r^2)}}.
$$

Both reads use old stores. Each chamber receives $0.35r'$ at its input. A new write becomes readable on the following pulse. `:recall off` zeros the read gain. Writes, graph feedback and observation attention remain operational.

For a write, use the supplied action anchor if present, otherwise the chamber's previous output. Let $k$ be its unit-normalized K projection, $v$ the V projection of the current output, and $a=Mk$. A linear policy sees current activity, angular change, nonnegative source and draft features, and write eligibility. It produces logits for keep, put and release. Add $\log\sigma(Wx)$ to the put logit before softmax. C additionally multiplies its put and release probabilities by the admission gate, assigning the remaining mass to keep.

$$
M'=M+\left[p_{\rm put}(v-a)-p_{\rm release}a\right]k^\top .
$$

For a unit key, $M'k=p_{\rm keep}a+p_{\rm put}v$. For $u$ orthogonal to $k$, $M'u=Mu$. Similar keys interfere in proportion to their dot product. Eligibility is a policy feature. Setting it to zero does not mathematically prohibit a write.

## Shared regional routing

[`Pair.association`](../core/mind.py#L243) interprets `edges[8,32,2,64]` as 32 paired vectors per region. For one region, direction-specific keys $K_i$ and values $V_i$, gate logit $g$, and bias $b_i$,

$$
a_i=\operatorname{softmax}_i(x^\top K_i/8+b_i),\qquad
R(x)=\sigma(g)\sum_i a_i V_i.
$$

After H layer 2, $N(h+C_{t-1})$ produces both sets of gate logits. The reverse read uses $C_{t-1}$ and swaps the key and value roles. After C layer 3, the forward read uses final H. Both reads update residual streams. The recorded `forward_mix` is the detached product $\sigma(g)a_i$. Grown contrasts, when present, add extra residuals. [Development rules](learning.md#growth) explain when they appear.

## C admission, attention and slow state

1. [`Flow.prime`](../core/flow.py#L31) computes eight sigmoid gates $a$ from previous C, previous slow C, current H, positive source, draft status, a byte boundary indicator and cosine change. It starts C at $C_{t-1}+a\odot(W_{HC}H-C_{t-1})$. Recalled intent, $0.35r'_C$ and $0.1$ times the old slow vector enter before the C layers.
2. When verbal computation is enabled, [`native.inner`](../core/native.py#L11) forms an expected embedding from the prior C byte distribution, subtracts the uniform component and downweights high entropy. It enters only on quiet pulses without a draft, scaled by remaining gate capacity. No private word is sampled by this operation.
3. [`Trail`](../core/mind.py#L14) prepends a normalized 64-vector and signed source only when a symbol is observed. Four 16-dimensional heads query this bank, including the current observation. Scores use $N(q)^\top N(k)/4-\operatorname{softplus}(d_h)\log(1+j)$ at slot $j$. Invalid slots have zero weight. The core residual projection and a 192-wide secondary projection start at zero. The latter is exposed as `spot` and is not the public word selector.
4. After adding the attention residual, C is normalized and receives any [concept return](grounding.md#neural-return). The C store commits. The joint anchor is calculated before the slow readout.
5. [`Thought`](../core/mind.py#L140) has per-region keep, put and release probabilities from a three-way softmax and a separate sigmoid read gate. It sees C, old slow state, cosine change and intent RMS. With slow state $z$, candidate $u=\tanh(W_u[C,z_{t-1}])$, the update is $z_t=p_{\rm keep}z_{t-1}+p_{\rm put}u$. Release contributes zero. `voice` is $C_t+\sigma(g_{\rm read})z_t$. It feeds the motor head and, on verbal pulses, the tied byte projection.

The 512 observation slots, 512-pulse return limit and 24-pulse gradient window describe three separate clocks. A quiet stretch can expire a pending action without evicting an observed byte. [Follow the action and learning path →](learning.md)
