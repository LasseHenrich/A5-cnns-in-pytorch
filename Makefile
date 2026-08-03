.PHONY: data data-eurosat \
 test test-a test-b test-c test-d test-e test-f test-g test-h \
 submit submit-a submit-b submit-c submit-d submit-e submit-f submit-g submit-h \
 demo-a demo-b demo-c demo-d demo-e demo-f demo-g demo-h \
 fig-a fig-b-cos fig-b-step fig-b-lrsweep fig-c fig-c-gap fig-c-loss \
		fig-c-acc fig-c-norm fig-c-norm-loss fig-c-norm-acc fig-d fig-e fig-f fig-g fig-h-filters figures \
 train-tiny-cos train-tiny-step lr-sweep \
 reg-clean demo-c-reg reg-crop reg-flip reg-noise reg-all \
 demo-c-leakage deep-vanishing residual-nonorm residual-fix quantize-demo transfer-demo \
 norm-on norm-nobn-off norm-nobn-on demo-c-norm \
 feature-vis \
 install clean clean-results clean-datasets \
 use-reference use-student \

# ---- Data -------------------------------------------------------------------

data:
	uv run python scripts/prepare_data.py

data-eurosat:
	uv run python scripts/prepare_eurosat.py

# ---- Task A  MyConv2d -------------------------------------------------------

test-a:
	uv run pytest tests/test_myconv2d.py -q

demo-a:
	uv run python scripts/myconv2d_timing.py
	$(MAKE) fig-a

fig-a:
	uv run python scripts/plot.py timing --data results/figures/timing.json --out results/figures/fig-a.png

# ---- Task B  TinyCNN + training loop ----------------------------------------

test-b:
	uv run pytest tests/test_blocks.py tests/test_convnet.py tests/test_train.py -q

train-tiny-cos:
	uv run python scripts/train_cnn.py \
		--model tiny --epochs 50 \
		--scheduler cosine \
		--tag tiny-cos
	$(MAKE) fig-b-cos

# Same model/epochs as train-tiny-cos, but with StepLR instead of cosine, so the
# lr history gives a discrete-drop schedule to compare against the smooth
# cosine decay above (feeds b_schedule_observations in answers.py).
train-tiny-step:
	uv run python scripts/train_cnn.py \
		--model tiny --epochs 50 \
		--scheduler step --lr-step-size 10 --lr-gamma 0.1 \
		--tag tiny-step
	$(MAKE) fig-b-schedule

lr-sweep:
	uv run python scripts/lr_sweep.py --tag lr-sweep
	$(MAKE) fig-b-lrsweep

demo-b: train-tiny-cos train-tiny-step lr-sweep

# Run-based figures default to the most-recent run dir(s); override the runs
# with RUNS="dir1:label1 dir2:label2 ..." to overlay specific runs.
LATEST_RUN = $(shell ls -dt results/runs/*/ 2>/dev/null | head -1)
# $(call TAG_RUN,<tag>) -> newest run dir whose name ends in -<tag>.
TAG_RUN = $(shell ls -dt results/runs/*-$(1)/ 2>/dev/null | head -1)

fig-b-cos:
	uv run python scripts/plot.py curves --runs $(if $(RUNS),$(RUNS),"$(call TAG_RUN,tiny-cos):tiny-cos") \
		--metrics train_loss val_loss val_acc train_acc lr \
		--out results/figures/fig-b-cos.png \
		--title "Task B - TinyCNN training (cosine schedule)"

fig-b-step:
	uv run python scripts/plot.py curves --runs $(if $(RUNS),$(RUNS),"$(call TAG_RUN,tiny-step):tiny-step") \
		--metrics train_loss val_loss val_acc train_acc lr \
		--out results/figures/fig-b-step.png \
		--title "Task B - TinyCNN training (step schedule)"

fig-b-lrsweep:
	uv run python scripts/plot.py lr-sweep --data results/figures/lr-sweep.json --out results/figures/fig-b-lrsweep.png

fig-b: fig-b-cos fig-b-step fig-b-lrsweep fig-b-schedule

#### ---- TASK C  TRANSFORMS + REGULARIZATION ---------------------------------

test-c:
	uv run pytest tests/test_transforms.py -q

# --- Normalization demos: the 2x2 input-normalization x BatchNorm grid -------

norm-on:
	uv run python scripts/train_cnn.py --model tiny --epochs 50 \
		--scheduler cosine --normalize --tag c-norm-on

norm-nobn-off:  # BatchNorm off, raw input
	uv run python scripts/train_cnn.py --model tiny --epochs 50 \
		--scheduler cosine --no-norm --tag c-nobn-off

norm-nobn-on:   # BatchNorm off, normalized input
	uv run python scripts/train_cnn.py --model tiny --epochs 50 \
		--scheduler cosine --no-norm --normalize --tag c-nobn-on

demo-c-norm: train-tiny-cos norm-on norm-nobn-off norm-nobn-on
	$(MAKE) fig-c-norm

demo-c-leakage:
	uv run python scripts/leakage_demo.py

# --- Regularization demos ----------------------------------------------------

reg-clean:
	uv run python scripts/train_cnn.py --model tiny --epochs 60 \
		--scheduler cosine --train-limit 250 --eval-train-clean \
		--normalize --tag c-clean

reg-crop:
	uv run python scripts/train_cnn.py --model tiny --epochs 60 \
		--scheduler cosine --train-limit 250 --eval-train-clean \
		--normalize --random-crop --tag c-crop

reg-flip:
	uv run python scripts/train_cnn.py --model tiny --epochs 60 \
		--scheduler cosine --train-limit 250 --eval-train-clean \
		--normalize --random-flip --tag c-flip

reg-noise:
	uv run python scripts/train_cnn.py --model tiny --epochs 60 \
		--scheduler cosine --train-limit 250 --eval-train-clean \
		--normalize --noise-std 0.05 --tag c-noise

reg-all:
	uv run python scripts/train_cnn.py --model tiny --epochs 60 \
		--scheduler cosine --train-limit 250 --eval-train-clean \
		--normalize --random-crop --random-flip --noise-std 0.05 --tag c-all

demo-c-reg: reg-clean reg-crop reg-flip reg-noise reg-all
	$(MAKE) fig-c-gap
	$(MAKE) fig-c-loss
	$(MAKE) fig-c-acc

demo-c: demo-c-norm demo-c-leakage demo-c-reg
	$(MAKE) fig-c

# --- Normalization plots -----------------------------------------------------

C_NORM_RUNS = "$(call TAG_RUN,tiny-cos):BN,raw" \
	"$(call TAG_RUN,c-norm-on):BN,norm" \
	"$(call TAG_RUN,c-nobn-off):noBN,raw" \
	"$(call TAG_RUN,c-nobn-on):noBN,norm"

fig-c-norm-loss:
	uv run python scripts/plot.py curves --runs $(if $(RUNS),$(RUNS),$(C_NORM_RUNS)) \
		--metrics train_loss val_loss lr \
		--out results/figures/fig-c-norm-loss.png \
		--title "Task C - input normalization x BatchNorm (loss)"

fig-c-norm-acc:
	uv run python scripts/plot.py curves --runs $(if $(RUNS),$(RUNS),$(C_NORM_RUNS)) \
		--metrics train_acc val_acc lr \
		--out results/figures/fig-c-norm-acc.png \
		--title "Task C - input normalization x BatchNorm (accuracy)"

fig-c-norm: fig-c-norm-loss fig-c-norm-acc

# --- Regularization plots ----------------------------------------------------

fig-c-gap:
	uv run python scripts/plot.py curves --runs $(if $(RUNS),$(RUNS),\
		"$(call TAG_RUN,c-clean):clean" "$(call TAG_RUN,c-crop):crop" \
		"$(call TAG_RUN,c-flip):flip" "$(call TAG_RUN,c-noise):noise" \
		"$(call TAG_RUN,c-all):all") \
		--metrics cleangap_loss --out results/figures/fig-c-gap.png \
		--title "Task C - overfitting gap by augmentation"

C_CURVE_RUNS = "$(call TAG_RUN,c-clean):clean" "$(call TAG_RUN,c-crop):crop" \
	"$(call TAG_RUN,c-flip):flip" "$(call TAG_RUN,c-noise):noise" \
	"$(call TAG_RUN,c-all):all"

fig-c-loss:
	uv run python scripts/plot.py curves --runs $(if $(RUNS),$(RUNS),$(C_CURVE_RUNS)) \
		--metrics train_loss val_loss lr \
		--out results/figures/fig-c-loss.png \
		--title "Task C - train and validation loss by augmentation"

fig-c-acc:
	uv run python scripts/plot.py curves --runs $(if $(RUNS),$(RUNS),$(C_CURVE_RUNS)) \
		--metrics train_acc val_acc lr \
		--out results/figures/fig-c-acc.png \
		--title "Task C - train and validation accuracy by augmentation"

fig-c: fig-c-norm-loss fig-c-norm-acc fig-c-gap fig-c-loss fig-c-acc

# ---- Task D  Per-layer norms + vanishing gradients --------------------------

test-d:
	uv run pytest tests/test_convnet.py tests/test_train.py -q

deep-vanishing:
	uv run python scripts/train_cnn.py \
		--model deep --depth 6 --norm --activation sigmoid --normalize \
		--track-grad-norms --track-weight-norms --track-update-ratios \
	    --tag deep-vanishing   # TODO(tune): depth/activation

demo-d: deep-vanishing
	$(MAKE) fig-d

fig-d:
	uv run python scripts/plot.py layer-heatmap --run $(if $(RUN),$(RUN),$(LATEST_RUN)) \
		--metric grad_norm weight_norm update_ratio \
		--out results/figures/fig-d.png \
		--title "Task D - vanishing gradients across depth"

# ---- Task E  Residual connections -------------------------------------------

test-e:
	uv run pytest tests/test_blocks.py tests/test_convnet.py -q

# residual-nonorm is the "skip alone" run: the residual model with the SAME
# settings as Task D's deep-vanishing (depth/--no-norm/activation/tracking).
# The only structural change from deep-vanishing is the skip connection — and
# it still vanishes, which is the point.  Must pass an explicit --depth (config
# default is 1, which would build a 1-block-per-stage net and show nothing).
residual-nonorm:
	uv run python scripts/train_cnn.py \
		--model residual --depth 6 --no-norm --activation sigmoid \
		--normalize \
		--track-grad-norms --track-weight-norms --track-update-ratios \
		--tag residual-nonorm   # TODO(tune): depth/activation

# residual-fix is the "skip + normalization" run: identical to residual-nonorm
# but with BatchNorm ON (drop --no-norm).  Normalization is the variable that
# recovers the early-layer gradients — the skip connection alone (above) did not.
residual-fix:
	uv run python scripts/train_cnn.py \
		--model residual --depth 6 --activation sigmoid \
		--normalize \
		--track-grad-norms --track-weight-norms --track-update-ratios \
		--tag residual-fix   # TODO(tune): depth/activation

demo-e: deep-vanishing residual-nonorm residual-fix
	$(MAKE) fig-e

# fig-e defaults to the residual-fix (skip + norm) run; pass
# RUN=results/runs/<residual-nonorm> to render the skip-alone run's heatmap
# instead, for a collapse-vs-recovery side-by-side.
fig-e:
	uv run python scripts/plot.py layer-heatmap --run $(if $(RUN),$(RUN),$(LATEST_RUN)) \
		--metric grad_norm weight_norm update_ratio \
		--out results/figures/fig-e.png \
		--title "Task E - skip + normalization restores gradient flow"

# ---- Task F  Static post-training quantization ------------------------------

test-f:
	uv run pytest tests/test_quantize.py -q

# quantize-demo needs the trained float model from Task B (train-tiny-cos) and the
# CIFAR subset (data).  fp32 vs int8 per-tensor vs int8 per-channel.
quantize-demo:
	uv run python scripts/quantize_demo.py

demo-f: quantize-demo
	$(MAKE) fig-f

fig-f:
	uv run python scripts/plot.py quantization --data results/figures/quantization.json --out results/figures/fig-f.png

# ---- Task G  Transfer learning ----------------------------------------------

test-g:
	uv run pytest tests/test_transfer.py -q

# transfer-demo needs the EuroSAT subset (data-eurosat) and downloads the
# ResNet18 ImageNet weights once (cached afterwards).
transfer-demo:
	uv run python scripts/transfer_demo.py

demo-g: transfer-demo
	$(MAKE) fig-g

G_RUNS = "$(call TAG_RUN,transfer-pretrained):pretrained" \
	"$(call TAG_RUN,transfer-random):random"

fig-g:
	uv run python scripts/plot.py curves --runs $(if $(RUNS),$(RUNS),$(G_RUNS)) \
		--metrics val_acc val_loss --out results/figures/fig-g.png \
		--title "Task G - frozen linear probe: pretrained vs random features"

# ---- Task H  Feature visualization ------------------------------------------

test-h:
	uv run pytest tests/test_analysis.py -q

feature-vis:
	uv run python scripts/feature_vis.py

demo-h: feature-vis
	$(MAKE) fig-h-filters

fig-h-filters:
	uv run python scripts/plot.py filter-grid --data results/figures/filters.pt --out results/figures/fig-h-filters.png

# ---- All figures (regenerate from whatever runs/artifacts exist) ------------

figures: fig-a fig-b fig-b-lrsweep fig-c fig-c-loss fig-c-acc fig-c-norm-loss fig-c-norm-acc fig-d fig-e fig-f fig-g \
         fig-h-filters

# ============================================================================
# All task sections (A–H) are wired, with plotting (fig-*) and submit-* below.
# ============================================================================

# ---- Submission -------------------------------------------------------------

submit-a:
	uv run python submit.py a
submit-b:
	uv run python submit.py b
submit-c:
	uv run python submit.py c
submit-d:
	uv run python submit.py d
submit-e:
	uv run python submit.py e
submit-f:
	uv run python submit.py f
submit-g:
	uv run python submit.py g
submit-h:
	uv run python submit.py h

# ---- Utilities --------------------------------------------------------------

submit:
	uv run python submit.py

test:
	uv run pytest tests/

install:
	git init
	uv sync

clean:
	rm -rf .venv .pytest_cache .mypy_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} +

clean-results:
	find results -mindepth 1 -not -type d -not -name '.gitkeep' -delete

clean-datasets:
	find data -mindepth 1 -not -type d -not -name '.gitkeep' -delete

use-reference:
	@if [ -d src_student_backup ]; then \
	    echo "Already in reference mode. Run 'make use-student' first."; \
	    exit 1; \
	elif [ ! -d src_reference ]; then \
	    echo "src_reference/ not found. Run 'make compile-reference' first."; \
	    exit 1; \
	else \
	    mv src src_student_backup && \
	    cp -r src_reference src && \
	    touch .reference_mode && \
	    echo "Reference mode active. Run 'make use-student' to switch back."; \
	fi

use-student:
	@if [ ! -d src_student_backup ]; then \
	    echo "Already in student mode."; \
	else \
	    rm -rf src && \
	    mv src_student_backup src && \
	    rm -f .reference_mode && \
	    echo "Student mode active."; \
	fi
