<h1 align="center">
  <img src="./assets/logo.png" width="330" style="vertical-align:middle;"/>
  <br>
  EviMap: Measured Evidence as Memory for Self-Improving LLM Agent Harnesses
</h1>

<div align="center">

[![Paper](https://img.shields.io/badge/Paper-arXiv%3A2612.48915-b31b1b.svg?logo=arxiv)](https://arxiv.org/abs/2612.48915)
[![Code](https://img.shields.io/badge/Code-GitHub-2E73B5.svg?logo=github)](https://github.com/EviMap/EviMap)
[![Dataset](https://img.shields.io/badge/Dataset-HuggingFace-yellow?logo=huggingface)](https://huggingface.co/datasets/YanZhanPKU/EviMap-Harnesses)
[![License](https://img.shields.io/badge/LICENSE-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12+-blue.svg)](https://www.python.org/downloads/)

</div>

<h5 align="center">If you like our project, please give us a star ⭐ on GitHub for the latest update.</h5>

<div align="center">
  <img src="https://readme-typing-svg.herokuapp.com?font=Orbitron&size=20&duration=3000&pause=1000&color=2B5BD7&center=true&vCenter=true&width=850&lines=EviMap;Measured+evidence+as+memory;Self-improving+LLM+agent+harnesses" alt="Typing Animation" />
</div>

<p align="center">
  <a href="https://arxiv.org/abs/2612.48915">📄 Paper</a> &nbsp;·&nbsp;
  <a href="https://github.com/EviMap/EviMap">💻 Code</a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/collections/YanZhanPKU/evimap">🤗 Hugging Face</a>
</p>

## 📣 Latest News

- **[2026-12]**: 📄 The paper is available on **[arXiv:2612.48915](https://arxiv.org/abs/2612.48915)**.
- **[2026-12]**: 🚀 Code and evolved harnesses are open-sourced — [🤗 Hugging Face](https://huggingface.co/collections/YanZhanPKU/evimap).

## 💡 Overview

An LLM agent *harness* is everything that wraps a frozen executor model so it can solve a
task: the system prompt, the working procedure, the carried memory, and an executable hook
layer. **EviMap** makes that harness improve itself. An optimizer model proposes edits to the
harness; each candidate is run on tasks, and the pipeline **measures evidence** from those
episodes and keeps it as a structured **memory** — the *evidence map* — that decides which
edits survive. Verification probes and gates guard every round against regressions, so the
harness only changes when the measured evidence supports it.

EviMap is built on the `verse` agent-harness evolution framework and is evaluated on
document-QA, web-browsing, and interactive app-control tasks (OfficeQA, BrowseComp-Plus,
AppWorld).

### ✨ The EviMap Framework

<div align="center">
  <img src="./assets/framework.png" width="820"/>
</div>

Each round of evolution runs a short loop:

- **Optimizer episode** (`verse/evolution/intervener.py`) — an optimizer model reads the
  current harness and the evidence map, and proposes edits to the prompt, workflow, memory,
  or hook code.
- **Evidence sources** (`verse/evolution/evidence.py`) — candidates are run on sampled tasks
  and per-episode signals are measured.
- **Measured-evidence map** (`verse/evolution/evimap.py`) — the measured evidence is
  organized as a memory the optimizer reads on the next round.
- **Verification & gates** (`verse/evolution/probes.py`, `gates.py`) — probes re-check the
  evidence and gates decide whether an edit is kept.
- **Scoring** (`verse/evolution/eval.py`) — the selected harness is scored on a held-out test
  split.

The repository also includes several comparison arms: a **Meta-Harness** baseline, an
**edit-ledger** arm (`verse/evolution/ledger.py`), and three external baselines —
**AFlow**, **GEPA** and **Reflexion** — reimplemented onto the same engine
(`verse/evolution/aflow_search.py`, `verse/evolution/gepa_search.py`, and a Reflexion
component in `evidence.py` / `edit_spaces.py`). See [`BASELINES.md`](./BASELINES.md) for the
faithfulness and fairness notes, and [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md) for
third-party attribution.

## 🗂️ Repository Layout

```
.
├── verse/
│   ├── evolution/        # harness-evolution engine: driver, intervener, evimap, ledger,
│   │                     # evidence, probes, gates, attribution, eval, ...
│   ├── runtime/          # execution & transport: executor loop, containerized task
│   │                     # sessions, grading, step provenance
│   └── configs/tb/       # one yaml per method × benchmark (EviMap + ablations,
│                         # Meta-Harness, edit-ledger, AFlow, GEPA, Reflexion) for
│                         # OfficeQA / BCP / AppWorld
├── scripts/              # model-serving helpers (executor / optimizer)
├── run.sh                # benchmark-agnostic run wrapper
├── BASELINES.md          # faithfulness & fairness notes for the external baselines
├── THIRD_PARTY_NOTICES.md
├── requirements.txt
└── pyproject.toml
```

## 🔧 Installation

EviMap uses Python 3.12.

```bash
git clone https://github.com/EviMap/EviMap.git
cd EviMap
pip install -r requirements.txt
pip install -e .
```

## 📦 Data

- **Evolved harnesses.** The harnesses produced by EviMap — system prompt, workflow, memory,
  and hook code per search run — are released as
  [🤗 **EviMap-Harnesses**](https://huggingface.co/datasets/YanZhanPKU/EviMap-Harnesses).
  No model checkpoints are released.
- **Benchmark tasks.** OfficeQA (the HarnessOpt-Bench split), BrowseComp-Plus and AppWorld
  are public suites; obtain the tasks from their original sources. The task data is not
  redistributed here.

## 🚀 Quick Start

**1. Serve the executor and optimizer.**

```bash
EXEC_GPU=0 EXEC_PORT=8101 bash scripts/serve_executor.sh
PROP_GPU=0,1,2,3 bash scripts/serve_optimizer.sh
export T2E_VLLM_MODELS="qwen38-flash-next=http://127.0.0.1:8100,qwen38-27b=http://127.0.0.1:8101"
```

**2. Point the pipeline at the benchmark tasks** (`train` / `val` / `test` parquet files and
the per-task container definitions obtained from the public sources above).

**3. Evolve a harness and score it.**

```bash
CONFIG=tb/officeqa_evimap \
TASKS="officeqa=/path/to/officeqa/data/tasks" \
TRAIN=/path/to/officeqa/officeqa_dev.parquet \
VAL=/path/to/officeqa/officeqa_val.parquet \
TEST=/path/to/officeqa/officeqa_test.parquet \
bash run.sh
```

BrowseComp-Plus and AppWorld use the same command with their own config (`bcp_*` /
`appworld_*`), parquet files and `T2T_TB_TASKS` entry. The evolved harnesses on Hugging Face
can be loaded directly for inspection or evaluation.

## 📄 Citation

If you find EviMap useful, please consider citing:

```bibtex
@article{evimap,
  title   = {EviMap: Measured Evidence as Memory for Self-Improving LLM Agent Harnesses},
  author  = {Yan Zhan and Ziteng Feng and Yuxiang Xie and Zhenyu Cui and Mengkai Hou and Wanting Zhang and Tingyuan Zhu and Xin Wang and Yunze Song and Shaobo Liu and Zhijun Gao},
  journal = {arXiv preprint arXiv:2612.48915},
  eprint  = {2612.48915},
  year    = {2026}
}
```

## 🙏 Acknowledgements

EviMap is built on the [`verse`](https://github.com/wzekai/VERSE) agent-harness evolution
framework (MIT). The AFlow, GEPA and Reflexion comparison arms are reimplemented from their
respective works; see [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md) for attribution. We
thank the authors and maintainers of the OfficeQA / HarnessOpt-Bench, BrowseComp-Plus and
AppWorld benchmarks, and of the open-weight models used as the executor and optimizer.

## 📜 License

Released under the MIT License. See [`LICENSE`](./LICENSE) for details.

## 📮 Contact

Questions and issues are welcome via
[GitHub Issues](https://github.com/EviMap/EviMap/issues), or contact `gaozhijun@pku.edu.cn`.
