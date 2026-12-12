# Running EmbodiedRL on Google Colab Pro (L4 / A100)

EmbodiedRL uses the **exact same simulation, sandbox, evaluator, harness, and CLI** on Apple Silicon (MLX) and Google Colab Pro (CUDA PyTorch + PEFT + optional vLLM).

## 1. Local 1-Command CLI Launcher (`google-colab-cli`, Recommended)

Run straight from your local macOS terminal via [scripts/run_colab_cli.sh](../scripts/run_colab_cli.sh):

```bash
# Attached mode (live log + 15s local dashboard sync + auto-download & stop on exit)
./scripts/run_colab_cli.sh --full --skip-tests --use-vllm --steps 40 --name colab_l4_run

# Detached "close laptop lid & sleep" mode (recommended for overnight runs!):
# Mounts Google Drive, mirrors every checkpoint + log to Drive, and auto-unassigns the VM on completion (0 idle CUs).
./scripts/run_colab_cli.sh --full --skip-tests --use-vllm --steps 40 --name colab_l4_overnight --detach --drive

# Detached without Drive (VM stays alive until you fetch & stop):
./scripts/run_colab_cli.sh --full --skip-tests --use-vllm --steps 40 --name colab_l4_bg --detach

# Monitor / fetch any detached session anytime:
./scripts/run_colab_cli.sh --status --session embodied_cli --name colab_l4_bg   # check status + sync dashboard
./scripts/run_colab_cli.sh --tail   --session embodied_cli --name colab_l4_bg   # live poll (Ctrl+C keeps VM alive)
./scripts/run_colab_cli.sh --fetch  --session embodied_cli --name colab_l4_bg   # download artifacts & stop VM
```

## 2. Browser Notebook Setup Cell (Alternative)

```python
from google.colab import drive
drive.mount('/content/drive')

!git clone https://github.com/droes-m/EmbodiedRL.git /content/EmbodiedRL
%cd /content/EmbodiedRL

# Install core + CUDA backend (optional: add `vllm` for 4-6x faster rollouts)
!pip install -q -e ".[cuda]"
!pip install -q vllm  # recommended on L4 / A100
```

## 2. Recommended Runs & Compute Unit (CU) Budget

| GPU Tier | Model & Mode | Config | Est. Time / 60 Steps | Est. CU Cost |
|---|---|---|---|---|
| **L4 (24 GB)** | `Qwen/Qwen3-4B` (**BF16 LoRA**) | `--turns 3 --curriculum --group-size 8 --use-vllm` | ~75 min | **~5 CUs** |
| **A100 (40/80 GB)** | `Qwen/Qwen3.5-4B` (**BF16 LoRA**, avoid 4-bit on GDN!) | `--turns 3 --curriculum --group-size 8 --use-vllm` | ~35 min | **~7 CUs** |
| **L4 (24 GB)** | `Qwen/Qwen3-8B` (4-bit QLoRA: `--load-in-4bit`) | `--turns 3 --curriculum --group-size 8` | ~110 min | **~7 CUs** |

## 3. Dry-Run First (1 Step, ~0.1 CUs)

```bash
!python scripts/colab_train.py --no-auto-unassign \
    --name tier2_3d_l4_t3 --model Qwen/Qwen3-4B \
    --families arm3d_reach arm3d_peg_in_hole \
    --turns 3 --curriculum --group-size 8 \
    --max-tokens 2048 --free-tokens 800 --use-vllm --dry-run
```

## 4. Full Run (Auto-Saves to Drive + Auto-Unassigns Runtime on Exit)

```bash
!python scripts/colab_train.py \
    --name tier2_3d_l4_t3_60s --model Qwen/Qwen3-4B \
    --families arm3d_reach arm3d_peg_in_hole \
    --turns 3 --curriculum --steps 60 --group-size 8 \
    --max-tokens 2048 --free-tokens 800 --kl-beta 0.04 \
    --grad-clip 0.3 --eval-every 10 --val-tasks 6 --use-vllm
```

> **Security on Linux Colab:** Colab containers lack `CAP_SYS_ADMIN` (so `bubblewrap`/`docker` fail). EmbodiedRL automatically drops worker privileges to `nobody`, sets `RLIMIT_NPROC=0`/`RLIMIT_CPU=4s`/`RLIMIT_FSIZE=0`, pre-imports allowed stdlib/NumPy modules, and installs a kernel-enforced `seccomp-bpf` syscall denylist blocking network, process spawning, and filesystem access.
