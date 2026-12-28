ifeq ($(OS),Windows_NT)
SHELL := C:/msys64/usr/bin/bash.exe
else
SHELL := /bin/bash
endif
ifeq ($(OS),Windows_NT)
VENV_BIN_DIR := Scripts
VENV_PYTHON  := .venv/$(VENV_BIN_DIR)/python.exe
VENV_PIP     := .venv/$(VENV_BIN_DIR)/pip.exe
VENV_ARGS    := --system-site-packages
PYTHON_BOOTSTRAP ?= py -3.12
else
VENV_BIN_DIR := bin
VENV_PYTHON  := .venv/$(VENV_BIN_DIR)/python
VENV_PIP     := .venv/$(VENV_BIN_DIR)/pip
VENV_ARGS    :=
PYTHON_BOOTSTRAP ?= python3.12
endif

VENV_PYTHON_FROM_BIN := ../$(VENV_PYTHON)
VENV_STAMP := .venv/.installed-$(VENV_BIN_DIR)

# Ordered list of doc chapters for PDF generation
# The PDF leaves out doc/FutureWork.md and doc/DevelopmentHistory.md (plans and
# history, a third of the text): they are read as files, not as chapters.
PDF_CHAPTERS := README.md doc/FormalSpec.md doc/ModelLoop.md doc/Installation.md doc/Glossary.md doc/Architecture.md doc/Componentization.md doc/BasicModel.md doc/Spaces.md doc/STM.md doc/Language.md doc/Orders.md doc/Mereology.md doc/Logic.md doc/Reasoning.md doc/Training.md doc/ModelAge.md doc/GradientFlow.md doc/Ergodic.md doc/MachineMinds.md doc/Philosophy.md doc/Personalities.md doc/Params.md
MODEL ?= data/BasicModel.xml
PYTHON := PYTHONPATH=bin $(VENV_PYTHON)
TRAIN_ARGS ?=
TRAIN_MEMORY_PERCENT ?= 60
TRAIN_SCHEDULING_FLAGS ?= -b
TEST_ARGS ?=
PYTORCH_MPS_HIGH_WATERMARK_RATIO ?= 0.60
PYTORCH_MPS_LOW_WATERMARK_RATIO ?= 0.50

.PHONY : all install xor mnist ergodic run compare test testp test_all preflight preflight_full bench doc spec clean \
         train train_micro bench_local bench_sync bench_remote bench_pull speed_gate speed_gate_remote

all : install

$(VENV_STAMP): requirements.txt
	test -x "$(VENV_PYTHON)" || $(PYTHON_BOOTSTRAP) -m venv $(VENV_ARGS) .venv
	"$(VENV_PYTHON)" -m pip install --upgrade pip setuptools wheel
	"$(VENV_PYTHON)" -m pip install -r requirements.txt
	@touch "$@"

install : $(VENV_STAMP)


run : $(VENV_STAMP)
	cd bin && PYTHONPATH=. $(VENV_PYTHON_FROM_BIN) Models.py $(XML1)

TRAIN_CMD = bin/train_notebook.py --model "$(MODEL)" --local-root "$(CORPUS_LOCAL_ROOT)"
train : MODEL = data/MM_education.xml
train : $(VENV_STAMP)
	@set -eu; \
	case "$(TRAIN_MEMORY_PERCENT)" in \
		''|*[!0-9]*) echo "TRAIN_MEMORY_PERCENT must be an integer from 1 to 100" >&2; exit 2 ;; \
	esac; \
	if [ "$(TRAIN_MEMORY_PERCENT)" -lt 1 ] || [ "$(TRAIN_MEMORY_PERCENT)" -gt 100 ]; then \
		echo "TRAIN_MEMORY_PERCENT must be an integer from 1 to 100" >&2; \
		exit 2; \
	fi; \
	if [ "$$(uname -s)" = "Darwin" ]; then \
		taskpolicy_bin=$$(command -v taskpolicy 2>/dev/null || true); \
		if [ -z "$$taskpolicy_bin" ]; then \
			echo "taskpolicy is required for bounded macOS training" >&2; \
			exit 2; \
		fi; \
		total_bytes=$$(sysctl -n hw.memsize); \
		limit_mib=$$((total_bytes / 1024 / 1024 * $(TRAIN_MEMORY_PERCENT) / 100)); \
		echo "[BasicModel] MPS watermarks: $(PYTORCH_MPS_HIGH_WATERMARK_RATIO)/$(PYTORCH_MPS_LOW_WATERMARK_RATIO); process memory limit: $${limit_mib} MiB ($(TRAIN_MEMORY_PERCENT)%)"; \
		env PYTORCH_MPS_HIGH_WATERMARK_RATIO="$(PYTORCH_MPS_HIGH_WATERMARK_RATIO)" \
			PYTORCH_MPS_LOW_WATERMARK_RATIO="$(PYTORCH_MPS_LOW_WATERMARK_RATIO)" \
			MODEL_COMPILE="$${MODEL_COMPILE:-none}" PYTHONPATH=bin \
			"$$taskpolicy_bin" $(TRAIN_SCHEDULING_FLAGS) -m "$$limit_mib" -P kill \
			"$(VENV_PYTHON)" $(TRAIN_CMD) $(TRAIN_ARGS); \
	else \
		echo "[BasicModel] macOS process limit unavailable; applying allocator environment bounds only"; \
		env PYTORCH_MPS_HIGH_WATERMARK_RATIO="$(PYTORCH_MPS_HIGH_WATERMARK_RATIO)" \
			PYTORCH_MPS_LOW_WATERMARK_RATIO="$(PYTORCH_MPS_LOW_WATERMARK_RATIO)" \
			MODEL_COMPILE="$${MODEL_COMPILE:-none}" PYTHONPATH=bin \
			"$(VENV_PYTHON)" $(TRAIN_CMD) $(TRAIN_ARGS); \
	fi

train_micro : $(VENV_STAMP)
	@$(MAKE) train TRAIN_CMD='bin/train.py --model "$(MODEL)" --data text --log' MODEL="$(MODEL)" TRAIN_ARGS="--max-docs 1000 --num-shards 1 --num-epochs 1 --batches 10 --random-shards $(TRAIN_ARGS)"

xor : data/MM_xor.xml
	PYTORCH_ENABLE_MPS_FALLBACK=1 $(MAKE) run XML1=$<

ergodic : data/ergodic.xml
	$(MAKE) run XML1=$<

mnist : data/mnist.xml
	$(MAKE) run XML1=$<

SigmaPi : $(VENV_STAMP)
	cd bin && PYTHONPATH=. $(VENV_PYTHON_FROM_BIN) etc/SigmaPi.py --demo

SymPercept : $(VENV_STAMP)
	cd bin && PYTHONPATH=. $(VENV_PYTHON_FROM_BIN) etc/SymPercept.py --demo

SPNN : $(VENV_STAMP)
	cd bin && PYTHONPATH=. $(VENV_PYTHON_FROM_BIN) etc/SPNN.py --demo


compare : $(VENV_STAMP)
	cd bin && PYTHONPATH=. $(VENV_PYTHON_FROM_BIN) Models.py --report --compare $(XML1) $(XML2)

# `make test` runs the default (fast) suite; tests tagged slow (>30s wall) are
# skipped via RUN_SLOW (central slow marker and existing per-test gates). `make test_all`
# sets RUN_SLOW=1 to also run them.
# Repeated slow workloads default to half work. RUN_SLOW_FRACTION=1 restores
# their historical budgets; test selection and assertion thresholds are unchanged.
# Run with no TEST_ARGS it is the complete suite, and writes the log that
# `make push` reads (output/tests/latest.json).
test : $(VENV_STAMP)
	BASICMODEL_DEVICE=cpu PYTHONPATH=bin $(VENV_PYTHON) test/test_report.py $(TEST_ARGS)

# Teach until progress stalls and certify the achieved model age on reload.
# Pin the recipe independently of MODEL and TRAIN_ARGS used by other targets.
AGE_GATE_EPOCHS ?= 6
AGE_GATE_BATCH_SIZE ?= 48
AGE_GATE_COMPILE ?= mlx-native
AGE_GATE_PYTHONPATH ?= /private/tmp/arbor-mx:bin
.PHONY: age_gate
age_gate : $(VENV_STAMP)
	PYTORCH_ENABLE_MPS_FALLBACK=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.35 \
		PYTORCH_MPS_LOW_WATERMARK_RATIO=0.30 \
		BASIC_AUTOLOAD=0 PYTHONPATH=$(AGE_GATE_PYTHONPATH) MODEL_COMPILE=$(AGE_GATE_COMPILE) $(VENV_PYTHON) bin/Teacher.py --school --gate \
		--model data/MM_early.xml --epochs $(AGE_GATE_EPOCHS) --batch-size $(AGE_GATE_BATCH_SIZE) $(AGE_GATE_ARGS)

# Steady throughput gate on MPS/MLX (required before submitting to main).
# Runs the 10-brick mlx-native benchmark (B=48 S=4, FUSE=8, SUPERSTEP=4)
# with --four-cortices and requires zero warm rebuilds and STEADY >= 95%
# of our best verified steady speed (306.29 w/s -> 290.98 w/s).
SPEED_GATE_BEST_WPS ?= 306.29
SPEED_GATE_RATIO ?= 0.95
SPEED_GATE_MIN_WPS ?= $(shell awk 'BEGIN { printf "%.2f", $(SPEED_GATE_BEST_WPS) * $(SPEED_GATE_RATIO) }')
SPEED_GATE_ARGS ?= --four-cortices
SPEED_GATE_PYTHONPATH ?= /private/tmp/arbor-mx:bin:test
.PHONY: speed_gate speed_gate_remote
speed_gate : $(VENV_STAMP)
	BASICMODEL_DEVICE=mps MODEL_AMP=bf16 BASIC_AUTOLOAD=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
		PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.35 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.30 \
		MODEL_COMPILE=mlx-native MLX_MAX_FUSE_DISTANCE=8 BASICMODEL_MLX_SUPERSTEP=4 \
		BASICMODEL_MLX_EVAL_EVERY=16 BASICMODEL_MLX_LAYOUT_CAPACITY=64 \
		PYTHONPATH="$(SPEED_GATE_PYTHONPATH)" $(VENV_PYTHON) test/bench_tree_pump.py \
		--batch-size 48 --sentences-per-brick 4 --seed 1 --sigma-pi-cost-critic \
		--bricks 10 --prewarm-native --require-warm --min-words-s "$(SPEED_GATE_MIN_WPS)" \
		$(SPEED_GATE_ARGS)

speed_gate_remote :
	$(ARBOR_SSH) "export PATH=/opt/homebrew/bin:\$$PATH && cd $(ARBOR_DEST) && \
		make speed_gate SPEED_GATE_MIN_WPS=$(SPEED_GATE_MIN_WPS) SPEED_GATE_ARGS='$(SPEED_GATE_ARGS)'"

# The integration. It pushes the current branch only if the last complete
# `make test` is logged, ended, and tested this source, and every case that
# failed has Alec's written ok in test/failures_ok.txt. `make push_check`
# reports the same without pushing.
.PHONY: push push_check
push : age_gate speed_gate
	PYTHONPATH=bin:test $(VENV_PYTHON) test/push_gate.py push $(PUSH_ARGS)
	sh test/bump_superproject.sh

# Submission requires both the age floor and the steady speed gate, omitting
# the full suite receipt. On main, both push and submit then update the superproject pointer.
.PHONY: submit
submit : age_gate speed_gate
	git push origin HEAD
	sh test/bump_superproject.sh

push_check : age_gate speed_gate
	PYTHONPATH=bin:test $(VENV_PYTHON) test/push_gate.py

# Fast local iteration is intentionally not a bounded receipt. The complete
# `make test` path retains process limits and durable source-matched evidence.
# Keep module fixtures and their compile warm-up on one xdist worker too.
TEST_JOBS ?= auto
testp : $(VENV_STAMP)
	BASICMODEL_DEVICE=cpu PYTHONPATH=bin $(VENV_PYTHON) -m pytest -n "$(TEST_JOBS)" --dist loadfile $(TEST_ARGS)

test_all : $(VENV_STAMP)
	RUN_SLOW=1 PYTHONPATH=bin $(VENV_PYTHON) test/test_report.py $(TEST_ARGS)

# Cases marked large_memory (over 4 GiB each) are skipped by `make test` and
# `make test_all`. `make test_large` runs them alone, on a machine with room.
.PHONY: test_large
test_large : $(VENV_STAMP)
	RUN_LARGE=1 BASICMODEL_DEVICE=cpu PYTHONPATH=bin $(VENV_PYTHON) test/test_report.py -m large_memory $(TEST_ARGS)

# Existing environment only; the item 6.9 baseline holds the venv rebuild.
# 8 GiB ordinary workers; 24 GiB only for the native production stage-1 arms.
.PHONY: test_slow_weekly
test_slow_weekly:
	PYTHONPATH=bin:test $(VENV_PYTHON) test/slow_weekly.py

preflight : $(VENV_STAMP)
	BASICMODEL_DEVICE=cpu MODEL_COMPILE=eager PYTHONPATH=bin:test \
		$(VENV_PYTHON) test/test_report.py test/test_fineweb_preflight.py $(TEST_ARGS)

preflight_full : $(VENV_STAMP)
	RUN_FINEWEB_STEP=1 BASICMODEL_DEVICE=cpu MODEL_COMPILE=eager PYTHONPATH=bin:test \
		$(VENV_PYTHON) test/test_report.py test/test_fineweb_preflight.py $(TEST_ARGS)

# Speed reference on ArborStudio. Leave the model and training defaults alone.
.PHONY: bench_graph
bench_graph : $(VENV_STAMP)
	BASICMODEL_DEVICE=mps MODEL_AMP=bf16 BASIC_AUTOLOAD=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
	PYTORCH_ENABLE_MPS_FALLBACK=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.35 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.30 \
	MODEL_COMPILE=inductor MODEL_COMPILE_MODE=max-autotune-no-cudagraphs \
	BASICMODEL_MPS_FUSE=64 BASICMODEL_MPS_IOBUF=24 BASICMODEL_MPS_AGGRESSIVE=1 \
	PYTHONPATH=bin:test $(VENV_PYTHON) test/bench_tree_pump.py --seed 1 --no-backprop \
		--sigma-pi-cost-critic --sentences-per-brick 4 --batch-size 48 --submit-every 0 \
		--timeline --bricks 4 --require-warm $(BENCH_GRAPH_ARGS)

bench : $(VENV_STAMP)
	@echo "=== Baseline (no env tweaks) ==="
	PYTHONPATH=bin $(VENV_PYTHON) test/tools/bench_training.py

# --- Recon fidelity/timing bench (bin/recon_bench.py; doc/plans/2026-07-03-reconstruction-fidelity-execution.md Task 2) ---
# bench_local pins cpu+eager for reproducibility (MPS is seeded-nondeterministic; the iCloud path space breaks inductor).
# bench_remote runs on ArborStudio's native path; REMOTE_COMPILE=auto is the compile experiment (Task 8).
EPOCHS ?= 3
REMOTE_COMPILE ?= auto
BASICMODEL_DEVICE ?= cpu
ARBOR_USER ?= arogers
ARBOR_HOST ?= ArborStudio.local
ARBOR_KEY ?= $(HOME)/.ssh/id_ed25519
ARBOR_DEST ?= ~/WikiOracle/basicmodel
# ARBOR_TUNNEL=1 routes off-LAN via the wikiOracle.org reverse tunnel (parent repo `make ssh`): jump through bitnami@wikiOracle.org to the tunnel listener at 127.0.0.1:2222.
ARBOR_TUNNEL ?= 0
ifeq ($(ARBOR_TUNNEL),1)
ARBOR_HOST = 127.0.0.1
ARBOR_KEY = /bits/cloud/bin/arssh.pem
ARBOR_SSH_OPTS = -o ConnectTimeout=15 -i $(ARBOR_KEY) -o IdentitiesOnly=yes \
	-o HostKeyAlias=ArborStudio-via-wikioracle -o StrictHostKeyChecking=accept-new \
	-o 'ProxyCommand=ssh -i /bits/cloud/bin/wikiOracle.pem -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -W %h:%p bitnami@wikiOracle.org' \
	-p 2222
else
ARBOR_SSH_OPTS = -o ConnectTimeout=10 -i $(ARBOR_KEY)
endif
ARBOR_SSH = ssh $(ARBOR_SSH_OPTS) $(ARBOR_USER)@$(ARBOR_HOST)
# Excludes: venvs/caches/git plus large regenerable artifacts (fineweb 7.8G, embeddings 5.1G, MNIST 80M, ckpt/kv dumps).
BENCH_EXCLUDES = --exclude .venv --exclude venv --exclude output --exclude .git \
	--exclude .claude --exclude .worktrees --exclude __pycache__ --exclude '*.pyc' \
	--exclude .DS_Store --exclude data/fineweb --exclude data/embeddings \
	--exclude data/MNIST --exclude data/mnist_test.csv \
	--exclude 'data/*.ckpt' --exclude 'data/*.kv'

# Benchmarks retain the compact grammar fixture; training defaults to FineWeb.
bench_local bench_remote : MODEL = data/MM_ladder.xml

bench_local : $(VENV_STAMP)
	BASICMODEL_DEVICE=cpu MODEL_COMPILE=eager $(PYTHON) bin/recon_bench.py $(MODEL) --epochs $(EPOCHS) --out output/

bench_sync :
	$(ARBOR_SSH) "mkdir -p $(ARBOR_DEST)"
	rsync -av --progress $(BENCH_EXCLUDES) -e "ssh $(ARBOR_SSH_OPTS)" \
		./ $(ARBOR_USER)@$(ARBOR_HOST):$(ARBOR_DEST)/

# Non-interactive ssh PATH omits /opt/homebrew/bin (python3.12 venv bootstrap lives there), so prefix it remotely.
bench_remote : bench_sync
	$(ARBOR_SSH) "export PATH=/opt/homebrew/bin:\$$PATH && cd $(ARBOR_DEST) && ([ -x .venv/bin/python ] || make install) && \
		BASICMODEL_DEVICE=$(BASICMODEL_DEVICE) MODEL_COMPILE=$(REMOTE_COMPILE) \
		PYTHONPATH=bin .venv/bin/python bin/recon_bench.py $(MODEL) --epochs $(EPOCHS) --out output/"

bench_pull :
	rsync -av -e "ssh $(ARBOR_SSH_OPTS)" \
		--include 'recon_*.json' --include '*.profile.txt' --exclude '*' \
		$(ARBOR_USER)@$(ARBOR_HOST):$(ARBOR_DEST)/output/ output/

clean :
	rm -f BasicModel.pdf FormalSpec.pdf
	rm -rf output/*

doc : BasicModel.pdf

spec : FormalSpec.pdf


TITLE := Basic Model
# Markdown to Typst to PDF, in Python: no pandoc and no TeX installation.
BasicModel.pdf : $(PDF_CHAPTERS) bin/make_pdf.py
	$(PYTHON) bin/make_pdf.py --title "$(TITLE)" -o $@ $(PDF_CHAPTERS)

FormalSpec.pdf : doc/FormalSpec.md bin/make_pdf.py
	$(PYTHON) bin/make_pdf.py --compact --title "BasicModel Formal Specification" -o $@ doc/FormalSpec.md

CORPUS_LOCAL_ROOT ?= .
.PHONY: corpus corpus_audit
corpus:
	$(VENV_PYTHON) bin/lesson_stages.py freeze --seed 20261112 --recipes data/lessons/recipes --out data/lessons
	$(VENV_PYTHON) bin/game_corpus.py freeze --seed 20261112 --recipes data/games/recipes --out data/games --written data/games/written
	$(VENV_PYTHON) bin/felt_world_corpus.py freeze --seed 20261118 --recipes data/felt/recipes --out data/felt
	$(VENV_PYTHON) bin/math_chain_corpus.py freeze --seed 20261112 --out data/math
	$(VENV_PYTHON) bin/study_corpus.py --recipe data/eval/studies/recipe.json --output data/eval/studies --seed 20261113
	$(VENV_PYTHON) bin/graded_lessons.py freeze
	$(VENV_PYTHON) bin/vocabulary_reference.py freeze --local-root "$(CORPUS_LOCAL_ROOT)"
	$(VENV_PYTHON) bin/training_corpus.py freeze --root . --local-root "$(CORPUS_LOCAL_ROOT)"

corpus_audit:
	PYTHONPATH=bin $(VENV_PYTHON) -m pytest -q test/test_felt_corpus.py test/test_math_corpus.py test/test_lesson_stages.py test/test_game_corpus.py test/test_training_corpus.py test/test_graded_lessons.py

.PHONY: colab_bundle
colab_bundle:
	$(VENV_PYTHON) bin/colab_bundle.py --local-root "$(CORPUS_LOCAL_ROOT)"
