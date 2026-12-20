# EmbodiedRL

**Can a pretrained language model learn to control a robot, while it keeps using what it already knows about language?**

EmbodiedRL is a personal research project. It tests, in small and pre-registered steps, how a language model can be taught to act in a simulated robot task with little robot data. It is research code, not a library: the interfaces change from gate to gate.

## The current task

An orange block slides across a table, upward or downward. The robot chooses one sideways offset (−144 to +144 mm, 49 options 6 mm apart) and pushes straight ahead. The block must cross a line inside the zone that the instruction names. There are three coloured zones per scene, at random places and in random colours.

The model sees a short clip (8 frames) and an instruction, such as:

| Kind | Example | What it needs |
|---|---|---|
| Colour | "the purple zone" | find the colour in the image |
| Place | "the middle zone" | order the zones |
| Relation | "the zone directly above the green one" | find the colour, then shift one place |

A single correct push proves little. The evaluation therefore also counts groups that must all succeed: the same clip with four different instructions, and the same words with both motions. A policy that ignores a word, the colour or the motion fails those groups. All scenes come from MuJoCo, and the blind test sets stay closed until the end.

## Approach

**Architecture B (current):** a pretrained language model reads the video and the instruction. A small motor head reads its hidden state at a motor token and chooses the push. The language model stays frozen apart from LoRA adapters.

The work advances through **gates**. Each gate fixes its question, criteria, decision rule and compute budget before it runs. An independent reviewer checks the design and recomputes the results.

| Gate | Question | Outcome |
|---|---|---|
| B1 | Can Qwen3-4B use frozen V-JEPA 2.1 video features at all? | The features hold the motion, and the coupling trains on one GPU (GO for both technical gates) |
| B2.2-Scale | Does it learn the push for simple instructions? | 73.4% task success, but a fixed offset reaches 72.0% and new phrasings lose almost all goal sensitivity |
| B3 | Does it link colour, place and relation words to the image? | V-JEPA + Qwen3-4B: valid, not passed; colour words have no measurable effect |
| B3.3 | What does an unchanged Qwen3.5-4B already understand of the clips? | With a neutral question, its own vision–language coupling does link colour to the image |
| B3.4-2B | Qwen3.5-4B with its own vision, a motor head and a naming loss | Valid, NO-GO: 13.3% push success (V-JEPA pilot 23.9%; a baseline that only knows the zone order 46.4%) |
| B3.4-2B-R | Is the representation insufficient, or did the motor head learn badly? | Hidden states read out; a pre-registered offline decoder comparison is ready but has not run |

Next steps (fixed in the [research agenda](docs/ONDERZOEKSAGENDA_NA_B3.md)): predicting physical consequences, re-observing and correcting, and reinforcement learning on the model's own trajectories.

**Earlier track (phases 0–5):** an LLM writes Python controllers for MuJoCo tasks and learns with reinforcement learning from verifiable simulator rewards (GRPO / Dr. GRPO, MLX on Apple Silicon). See [RESEARCH.md](RESEARCH.md), [ARCHITECTURE.md](ARCHITECTURE.md) and [EXPERIMENTS.md](EXPERIMENTS.md).

## Documents

Most design and result documents are in Dutch. The main ones:

- [Research agenda after B3](docs/ONDERZOEKSAGENDA_NA_B3.md): the questions and their order.
- [B3 design](docs/GATE_B3_ONTWERP.md): the task, the question kinds and the group criteria.
- [B3.4-2B results](docs/GATE_B3_4_2_RESULTATEN.md): the latest full pilot and its review.
- [Offline decoder design](docs/GATE_B3_4_2R_DECODERS_ONTWERP.md): the pre-registered next comparison.
- [Guide (NL)](docs/HANDLEIDING_NL.md): a walk-through of the earlier code-synthesis track.

Every gate has a design document (`*_ONTWERP.md` or `*_IMPLEMENTATIEPLAN.md`) and a results document (`*_RESULTATEN.md`) in [docs/](docs/).

## Repository layout

| Path | Contents |
|---|---|
| `src/embodied_rl/b1`, `b2`, `b3` | Architecture B: datasets, features, policies, training, evaluation |
| `src/embodied_rl/sim`, `tasks`, `sandbox`, `train`, `eval` | The earlier code-synthesis track: simulator, tasks, sandbox, RL training |
| `configs/` | One YAML per gate, with every pinned value and hash |
| `scripts/` | Entry points: dataset generation, Colab jobs, analyses |
| `notebooks/` | Colab launchers, one per GPU run |
| `tests/` | pytest suite |
| `docs/` | Designs, results and reviews |

Run outputs (`runs/`) and datasets (`data/`) are not in git.

## Getting started

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra cuda --extra dev
```

```bash
uv run pytest
```

The `cuda` extra installs PyTorch and Transformers; on a Mac they run on the CPU, which is enough for the tests. Tests that need a generated dataset, a downloaded model or a GPU are skipped when those are missing.

The B3 dataset is generated on the CPU:

```bash
uv run python scripts/gate_b3.py collect --split train val
```

The GPU runs ran on Colab (NVIDIA L4). Each notebook in `notebooks/` checks a pinned source archive and a mounted Google Drive, then starts a job from `scripts/`. They expect your own Drive layout and the Colab secret `DRIVE_GUARD_SHA256`: the `owner_sha256` in `.drive_owner_guard.json` on that Drive. Read them before you run them.

## License

[MIT](LICENSE)
