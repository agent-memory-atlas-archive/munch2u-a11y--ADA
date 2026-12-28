# Ada

**A continuous recurrent learner with two processing chambers, local associative memory and an explicit action loop.**

Ada explores a question about grounding. Can hearing a word, experiencing what it refers to and acting on it recruit some of the same internal connections, while preserving who experienced what?

The unit of computation is a **pulse**. Each pulse can observe, update memory and act. Writing a word takes a motor decision. Publishing a draft takes another. The recurrent state survives both, and the learner can keep sampling its surroundings in silence.

[Neural architecture](docs/architecture.md) · [Grounding and speech](docs/grounding.md) · [Learning and credit](docs/learning.md) · [Optional lessons](lessons/README.md)

```mermaid
flowchart TB
  E["Telemetry · text · local activities"] --> H["H · 8 sensory layers"]
  H -->|"current H and regional read"| C["C · 12 language and action layers"]
  C -->|"previous C at the next pulse"| H
  M["Two persistent stores · shared regional addresses"] <--> H
  M <--> C
  H --> G["Experience nodes and word links"]
  C --> G
  G -.->|"next pulse"| H
  G -.->|"next pulse"| C
  C --> D["Slow C state and motor scores"]
  D --> P["Action selection"]
  G -->|"grounded candidates"| P
  P --> A["Wait · revise · publish · read · act"]
  A -->|"observable consequences"| E
```

This is a research implementation. The neural network, learned statistics and programmed rules all contribute to behavior. In particular, the public speaker chooses from eligible grounded forms. It cannot freely decode every byte sequence that the neural predictor can score. The [speech trace](docs/grounding.md#what-actually-selects-a-word) shows exactly where that distinction matters.

The implemented objectives include hardware forecasting, pacing, observation prediction and feedback on actions. There is no single survival reward in this build. The names “thought” and “purpose” refer to specific state and policy code. They make no claim about subjective experience.

## Start with the architecture

| What to inspect | Where to start |
| --- | --- |
| 34,027,464 initial trainable parameters, 512-wide residual GRUs, exact state shapes | [Pair.forward](core/mind.py#L252) · [parameter ledger](docs/architecture.md#parameter-ledger) |
| How separate memory matrices retain, write, release and share information | [Persistence](core/mind.py#L97) · [equations](docs/architecture.md#two-persistent-stores) |
| How a physical observation and a word can reactivate the same connections | [Concepts](core/concepts.py#L27) · [worked example](docs/grounding.md#one-observation-two-sources) |
| Why a model with a byte predictor may remain silent | [Candidate selection](core/gravity.py#L402) · [motor policy](core/organism.py#L256) |
| How outcomes reach an earlier action, even across intervening activity | [Turns](core/turns.py) · [update rules](docs/learning.md) |

## Build a fresh learner on CPU

From the repository root on Linux, use Python 3.12, a virtual environment and the `zstd` command. The initializer uses `/dev/shm` for a temporary uncompressed checkpoint. Allow several hundred MiB there and on disk. The tested Python package versions are in [requirements.txt](requirements.txt).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
./ada --name first --init
./ada --name first --verify
```

`--init` assembles the actual model, optimizer groups and environment state. It saves, reloads and fingerprints them before moving the branch head. `--verify` independently reads the files on CPU. Look for `summary.architecture` in the initial receipt. The expected [machine-readable inventory](docs/initial-architecture.json) contains counts and shapes only.

**Starting state** — 256 byte symbols, zero learned forms, zero recorded experiences, zero grown contrast blocks and zero optimization steps. Some gates have designed starting biases. No pretrained backbone, learned tokenizer, private checkpoint, conversation or automated curriculum is included. A new learner has no grounded words to publish.

## Run the live stream

The live loop is hardware-specific. It requires a CUDA build of PyTorch, a free NVIDIA GPU, NVML, `nvidia-smi`, Linux `/proc/stat` and readable AMD `k10temp/Tctl` and `amdgpu/PPT` hwmon readings. File work also uses `/usr/bin/bwrap` with unprivileged namespaces and `/usr/bin/python3`. See [runtime and persistence](docs/learning.md#runtime-and-persistence). The CPU commands above need no GPU or sensor readings.

```bash
./ada --name first
```

At `Ready`, try `:concepts`, `:gravity senses` and `:turns`. Use `:trail parts` to begin the first optional visual lesson. Use `:quit` to save and exit, then repeat the launch command to resume. A manually entered line is visible to the learner. A colon command is an operator control. Sound is off by default. Local clips are optional under `core/early/buttons/voice/` with filenames `yes.wav`, `no.wav`, `Ada.wav`, `Astra.wav`, `like.wav` and `want.wav`.

The release check covers CPU creation and checkpoint verification. Live behavior from the development learner does not establish how this fresh initialization will perform. No conversational or task success rate is claimed for it.

## What we would like reviewed

1. **Credit assignment.** Which changes at a stored address can reasonably be attributed to an action when other actions intervene? See [the return path](docs/learning.md#linking-an-action-to-a-return).
2. **Grounding.** Does the specificity score separate meaningful overlap from common background activity? What happens when two speakers use the same term for different observations?
3. **Speech.** Where do eligibility rules remove useful alternatives before neural evidence can distinguish them? In the development branch, some decisions reached the scorer with only one eligible word.

Useful feedback includes the source revision, a minimal interaction, the expected mechanism, and the first event where the observed behavior diverged. Separate operator demonstrations from free actions. Please remove private input, hardware details and file contents from any examples you share.

**Privacy.** Sessions write local observations, operator input, outputs, notebook pages and model state under `core/runs/`. That directory is ignored by Git. Keep it private. Only offer files you intend the learner to read. The [desk](core/desk.py) and [workbench](core/workbench.py) use constrained operations. Published text has no shell channel.

## Sharing improvements

We welcome pull requests that other developers can reproduce and build on. If you change how Ada learns, please describe the behavior you saw, the mechanism you changed and how you checked the result. A short before-and-after interaction with the same starting conditions is especially useful. Keep private sessions and checkpoints out of the pull request.

## License

Ada's source code, documentation and example materials in this repository are licensed under the [Mozilla Public License 2.0](LICENSE). Dependencies retain their own licenses.

If you distribute a modified version outside your organization, make the source of the covered files, including your changes, available to recipients under MPL 2.0. See [Mozilla's FAQ](https://www.mozilla.org/en-US/MPL/2.0/FAQ/) for details. Sending changes back here is voluntary and helps us incorporate them into Ada.

> This Source Code Form is subject to the terms of the Mozilla Public
> License, v. 2.0. If a copy of the MPL was not distributed with this
> file, You can obtain one at http://mozilla.org/MPL/2.0/.
