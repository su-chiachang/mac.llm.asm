# 07-macos-arm64 — native AArch64 (Apple Silicon) port of llm.asm
# Toolchain: Xcode Command Line Tools clang (integrated assembler).
# Links libSystem, plus Metal / Foundation / libobjc for the GPU path (M3);
# the MSL source is embedded (.incbin) and compiled at run time.

CC      := clang
ARCH    := -arch arm64 -march=armv8.2-a+dotprod+fp16
ASFLAGS := $(ARCH) -Ikernels
BUILD   := build
REPO    := ..
PY      := $(if $(wildcard $(REPO)/.venv/bin/python3),$(REPO)/.venv/bin/python3,python3)

KERNELS := $(BUILD)/math.o $(BUILD)/matmul.o $(BUILD)/matmul_q4.o $(BUILD)/deltanet.o

ENGINE  := $(BUILD)/model.o $(BUILD)/model35.o $(BUILD)/gguf.o $(BUILD)/forward.o $(BUILD)/forward35.o $(BUILD)/tokenizer.o $(BUILD)/io.o \
           $(BUILD)/threads.o $(BUILD)/metal.o $(BUILD)/forward_gpu.o $(BUILD)/forward35_gpu.o $(BUILD)/serve.o $(BUILD)/main.o
GPULIBS := -framework Metal -framework Foundation -lobjc

.PHONY: all test test-math test-q4 test-q8 test-ops test-gpu test-scheduler test-http test-train test-sample train verify verify-synth verify-q4 verify-gguf verify-engine verify-qwen35 clean
all: $(BUILD)/llm-asm $(BUILD)/test_math $(BUILD)/test_q4 $(BUILD)/test_ops $(BUILD)/test_gpu \
     $(BUILD)/libscheduler.dylib $(BUILD)/test_scheduler $(BUILD)/asm-llm-server $(BUILD)/asm-gpt-train \
     $(BUILD)/test_sample

$(BUILD):
	mkdir -p $@

$(BUILD)/%.o: kernels/%.S kernels/macros.h | $(BUILD)
	$(CC) $(ASFLAGS) -c $< -o $@

$(BUILD)/%.o: engine/%.S engine/engine.h kernels/macros.h | $(BUILD)
	$(CC) $(ASFLAGS) -c $< -o $@

$(BUILD)/metal.o: engine/gpu.h kernels/gpu.metal
$(BUILD)/forward_gpu.o $(BUILD)/forward35_gpu.o: engine/gpu.h

$(BUILD)/llm-asm: $(ENGINE) $(KERNELS)
	$(CC) $(ARCH) $^ $(GPULIBS) -o $@

$(BUILD)/test_gpu: $(BUILD)/test_gpu.o $(BUILD)/metal.o $(BUILD)/io.o $(KERNELS)
	$(CC) $(ARCH) $^ $(GPULIBS) -o $@
$(BUILD)/test_gpu.o: engine/gpu.h engine/engine.h

$(BUILD)/test_%.o: tests/test_%.S kernels/macros.h | $(BUILD)
	$(CC) $(ASFLAGS) -c $< -o $@

$(BUILD)/test_%: $(BUILD)/test_%.o $(KERNELS)
	$(CC) $(ARCH) $^ -o $@

test: test-math test-q4 test-q8 test-ops test-sample test-gpu test-scheduler test-http test-train
test-math: $(BUILD)/test_math
	$(PY) $(REPO)/scripts/test_math.py $(BUILD)/test_math

test-q4: $(BUILD)/test_q4
	$(PY) $(REPO)/scripts/test_q4.py --bin $(BUILD)/test_q4

# Q8_0 x Q8_0 (default fast path) at real Qwen3 shapes, K up to 16384
test-q8: $(BUILD)/test_q4
	$(PY) tests/test_q8_shapes.py $(BUILD)/test_q4

# Metal kernels vs the NEON --exact kernels and NumPy (M3)
test-gpu: $(BUILD)/test_gpu
	$(PY) tests/test_gpu.py $(BUILD)/test_gpu

test-ops: $(BUILD)/test_ops
	$(PY) tests/test_ops.py $(BUILD)/test_ops

# temperature / top-p sampling (M5.1): exact token replay, RNG stream, softmax
test-sample: $(BUILD)/test_sample
	$(PY) tests/test_sample.py $(BUILD)/test_sample

# End-to-end checks against the NumPy references (need MODEL, default Qwen3-0.6B Q8_0):
#  1. --exact (Q8_0 x FP32) vs scripts/verify_ref.py: cos ~1.0, every greedy token equal
#  2. default (Q8_0 x Q8_0) vs tests/verify_q8act.py: top-5 equal, cos > 0.999
#  3. --gpu (Metal, FP32 activations) vs scripts/verify_ref.py: every greedy token equal
#  4. --gpu vs CPU --exact on long prompts / generations / --chat (batched prefill,
#     attention part boundaries): logits cos >= 0.99999, every token equal
#  5. CPU batched prefill vs --no-batch: logits / hidden / tokens byte-identical
MODEL   ?= $(REPO)/models/qwen3-0.6b-q8_0.asmbin
THREADS ?= 0
verify: $(BUILD)/llm-asm
	printf '#!/bin/sh\nexec "%s" --exact "$$@"\n' "$(abspath $(BUILD)/llm-asm)" > $(BUILD)/llm-asm-exact
	chmod +x $(BUILD)/llm-asm-exact
	cd $(REPO) && $(abspath $(PY)) scripts/verify_ref.py --model $(abspath $(MODEL)) --max-tokens 64 \
	    --threads $(THREADS) --compare-asm $(abspath $(BUILD)/llm-asm-exact) | tee $(abspath $(BUILD))/verify_exact.txt
	grep -q 'greedy_match     : True' $(BUILD)/verify_exact.txt
	cd $(REPO) && $(abspath $(PY)) 07-macos-arm64/tests/verify_q8act.py $(abspath $(BUILD)/llm-asm) \
	    --model $(abspath $(MODEL)) --max-tokens 64 --threads $(THREADS)
	printf '#!/bin/sh\nexec "%s" --gpu "$$@"\n' "$(abspath $(BUILD)/llm-asm)" > $(BUILD)/llm-asm-gpu
	chmod +x $(BUILD)/llm-asm-gpu
	cd $(REPO) && $(abspath $(PY)) scripts/verify_ref.py --model $(abspath $(MODEL)) --max-tokens 64 \
	    --compare-asm $(abspath $(BUILD)/llm-asm-gpu) | tee $(abspath $(BUILD))/verify_gpu.txt
	grep -q 'greedy_match     : True' $(BUILD)/verify_gpu.txt
	$(PY) tests/compare_gpu_cpu.py $(BUILD)/llm-asm --model $(MODEL)
	$(PY) tests/compare_prefill.py $(BUILD)/llm-asm --model $(MODEL)

# M5.2 without real weights: fabricated checkpoints (random weights, real vocab)
#  untied lm_head (Qwen3-8B style): tests/verify_ref_untied.py vs --exact / --gpu
#  Qwen3-4B dims (unaligned 32-byte row strides): verify_ref.py vs --exact / --gpu
#  both: GPU == CPU --exact (compare_gpu_cpu.py)
SYNTH := $(BUILD)/synth
$(SYNTH)/%.asmbin: tests/make_synth.py
	mkdir -p $(SYNTH)
	$(PY) tests/make_synth.py --out $(SYNTH)/$*-hf --shape $* $(if $(filter u256,$*),--untied)
	$(PY) $(REPO)/scripts/export_weights.py --model-dir $(SYNTH)/$*-hf --out $@
# M5.3 Q4 (.asmbin v4): export Qwen3-0.6B (BF16 checkpoint in Q4SRC) as Q4_0, Q4_K
# (imatrix), mixed Q4/Q8 groups, Q4_0 embedding / tied head (with Q4_0 and with
# Q4_K layers, and with Q8_0 layers); each against tests/verify_q4.py (NumPy
# Q4 x Q8_0-activation reference); --gpu (Metal, Q4 x FP32) against the FP32-
# activation reference (every token, cos > 0.99999), also on a ~300-token prompt
# (GPU prefill chunks); then the loader's v4 rules.
Q4SRC ?= $(REPO)/models/qwen3-0.6b-bf16
Q4DIR := $(BUILD)/q4
Q4_VARIANTS := q4_0 q4_k q4_0_keep_qkv_o q4_0_emb q4_k_emb_keep_down q8_emb_q4
Q4ARGS_q4_0 := --quant q4_0
Q4ARGS_q4_k := --quant q4_k --imatrix $(REPO)/scripts/imatrix/qwen3-0.6b.npz
Q4ARGS_q4_0_keep_qkv_o := --quant q4_0 --q8-keep qkv,o
Q4ARGS_q4_0_emb := --quant q4_0 --embed-quant q4_0
Q4ARGS_q4_k_emb_keep_down := --quant q4_k --embed-quant q4_0 --q8-keep down
Q4ARGS_q8_emb_q4 := --embed-quant q4_0
$(Q4DIR)/%.asmbin:
	mkdir -p $(Q4DIR)
	$(PY) $(REPO)/scripts/export_weights.py --model-dir $(Q4SRC) --out $@ $(Q4ARGS_$*) > /dev/null
verify-q4: $(BUILD)/llm-asm $(Q4_VARIANTS:%=$(Q4DIR)/%.asmbin)
	set -e; for v in $(Q4_VARIANTS); do for t in 1 $(THREADS); do echo "== $$v -t $$t"; \
	  $(PY) tests/verify_q4.py $(BUILD)/llm-asm --model $(Q4DIR)/$$v.asmbin --threads $$t; done; \
	  echo "== $$v --gpu"; \
	  $(PY) tests/verify_q4.py $(BUILD)/llm-asm --model $(Q4DIR)/$$v.asmbin --f32-act --flag=--gpu; done
	set -e; P="Summarize in one sentence: $$(printf 'The quick brown fox jumps over the lazy dog near the river bank. %.0s' $$(seq 24))"; \
	for v in q4_k q4_0_emb; do echo "== $$v --gpu, long prompt"; \
	  $(PY) tests/verify_q4.py $(BUILD)/llm-asm --model $(Q4DIR)/$$v.asmbin --f32-act --flag=--gpu \
	    --prompt "$$P" --max-tokens 32; done
	$(PY) tests/test_q4_loader.py $(BUILD)/llm-asm --q4 $(Q4DIR)/q4_0.asmbin \
	    --q4emb $(Q4DIR)/q4_0_emb.asmbin --q8 $(MODEL)

# M5.5 GGUF direct loading: an official Qwen/Qwen3-*-GGUF Q8_0 file (GGUF), its
# reference conversion (tests/gguf_to_asmbin.py) and the HF export of the same
# model (MODEL): engine image byte-identical to the reference, GGUF runs ==
# reference .asmbin runs in every mode, tokenizer == exporter's, refusals; then
# the whole `make verify` on the reference image (= what -m X.gguf runs).
GGUF    ?= $(REPO)/models/gguf/Qwen3-0.6B-Q8_0.gguf
GGUFREF := $(BUILD)/gguf/$(basename $(notdir $(GGUF))).asmbin
$(GGUFREF): $(GGUF) tests/gguf_to_asmbin.py
	mkdir -p $(dir $@)
	$(PY) tests/gguf_to_asmbin.py $(GGUF) $@
# Round trip for what the 0.6B GGUF lacks (untied output.weight; Qwen3-4B row
# strides with padding between matrices): the verify-synth fixtures written as
# GGUF (tests/asmbin_to_gguf.py) must load back byte-identical to the exporter's
# own .asmbin, and run like it (CPU and --gpu).
verify-gguf: $(BUILD)/llm-asm $(GGUFREF) $(SYNTH)/u256.asmbin $(SYNTH)/q4x2.asmbin
	$(PY) tests/test_gguf.py $(BUILD)/llm-asm --gguf $(GGUF) --ref $(GGUFREF) --asmbin $(MODEL)
	set -e; for m in u256 q4x2; do echo "== round trip $$m"; \
	  $(PY) tests/asmbin_to_gguf.py $(SYNTH)/$$m.asmbin $(BUILD)/gguf/$$m.gguf; \
	  $(PY) tests/test_gguf.py $(BUILD)/llm-asm --gguf $(BUILD)/gguf/$$m.gguf --ref $(SYNTH)/$$m.asmbin \
	    --no-refusals; done
	$(MAKE) verify MODEL=$(GGUFREF)

# M5.6 llm-asm as the asm-llm-server engine (Engine ABI v1, engine/serve.S):
# frames vs the CLI (same prompt count, same greedy answer), prefix KV reuse vs
# a fresh engine, CANCEL, ERROR, a full context, seeded sampling, bad frames;
# CPU and --gpu; then the real server over HTTP (plain, SSE, multi-turn).
ENGINE_MODEL ?= $(GGUF)
verify-engine: $(BUILD)/llm-asm $(BUILD)/asm-llm-server
	$(PY) tests/test_engine.py $(BUILD)/llm-asm $(BUILD)/asm-llm-server --model $(ENGINE_MODEL)

# M6 Qwen3.5 (.asmbin v3, CPU): a fabricated 8-layer hybrid vs the NumPy
# reference on its own Q8_0 weights (layer by layer, --exact and default),
# thread-count independence, damaged files; with the exported 2B
# (scripts/export_weights.py --model-dir models/qwen3.5-2b-bf16): the HF golden
# (prompt ids, "Hello there!"), layers vs NumPy, --think, --chat, and the engine
# adapter (tests/test_engine.py; the cache is reused only by a strict extension).
QWEN35 ?= $(REPO)/models/qwen35-2b-q8_0-v3.asmbin
verify-qwen35: $(BUILD)/llm-asm $(BUILD)/asm-llm-server
	$(PY) tests/test_qwen35.py $(BUILD)/llm-asm --synth $(MODEL) $(if $(wildcard $(QWEN35)),--model $(QWEN35))
	$(if $(wildcard $(QWEN35)),$(PY) tests/test_engine.py $(BUILD)/llm-asm $(BUILD)/asm-llm-server --model $(QWEN35))

verify-synth: $(BUILD)/llm-asm $(SYNTH)/u256.asmbin $(SYNTH)/q4x2.asmbin
	printf '#!/bin/sh\nexec "%s" --exact "$$@"\n' "$(abspath $(BUILD)/llm-asm)" > $(BUILD)/llm-asm-exact
	printf '#!/bin/sh\nexec "%s" --gpu "$$@"\n' "$(abspath $(BUILD)/llm-asm)" > $(BUILD)/llm-asm-gpu
	chmod +x $(BUILD)/llm-asm-exact $(BUILD)/llm-asm-gpu
	set -e; for m in u256 q4x2; do for b in exact gpu; do \
	  $(PY) tests/verify_ref_untied.py --model $(SYNTH)/$$m.asmbin --max-tokens 32 \
	    --compare-asm $(abspath $(BUILD))/llm-asm-$$b | tee $(SYNTH)/$$m-$$b.txt; \
	  grep -q 'greedy_match     : True (32/32' $(SYNTH)/$$m-$$b.txt; done; \
	  $(PY) tests/compare_gpu_cpu.py $(BUILD)/llm-asm --model $(SYNTH)/$$m.asmbin; done


# M4: 00-engine/runtime/scheduler (paged KV, radix cache, batching, speculative
# verification) as an AArch64 dylib; the original ctypes reference suite runs
# unchanged against it. (The ELF GNU_STACK check has no Mach-O counterpart.)
SCHED     := runtime/scheduler
SCHED_DEP := $(SCHED)/scheduler.S $(SCHED)/scheduler_abi.h
$(BUILD)/libscheduler.dylib: $(SCHED_DEP) | $(BUILD)
	$(CC) $(ARCH) -I$(SCHED) -dynamiclib $(SCHED)/scheduler.S -o $@
$(BUILD)/test_scheduler: $(SCHED)/test_native.S $(SCHED_DEP) | $(BUILD)
	$(CC) $(ARCH) -I$(SCHED) $(SCHED)/test_native.S $(SCHED)/scheduler.S -o $@
test-scheduler: $(BUILD)/libscheduler.dylib $(BUILD)/test_scheduler
	$(BUILD)/test_scheduler
	$(PY) $(REPO)/00-engine/runtime/scheduler/test_reference.py $(BUILD)/libscheduler.dylib

# M4: 00-engine/runtime/http-server (OpenAI-style HTTP/1.1 server, epoll -> kqueue).
# The macOS test keeps every protocol assertion of the original and swaps only
# the Linux /proc and ELF introspection (pgrep, lsof, otool).
HTTP     := runtime/http-server
HTTP_SRC := $(wildcard $(HTTP)/*.S $(HTTP)/*.inc $(HTTP)/*.h)
$(BUILD)/asm-llm-server: $(HTTP_SRC) | $(BUILD)
	$(CC) $(ARCH) -I$(HTTP) $(HTTP)/server.S -o $@
test-http: $(BUILD)/asm-llm-server
	$(PY) $(HTTP)/test_server.py $(BUILD)/asm-llm-server

# M4: 03-minigpt-train (pure-asm Mini-GPT trainer, AVX2 -> NEON, clone/futex ->
# pthread + os_sync_wait_on_address). Gate: the original PyTorch reference
# harness (loss / per-tensor grads / 10-step AdamW / -t 1,8,16 determinism),
# plus the independent numpy replay.
TRAIN      := train
TRAIN_OBJS := $(addprefix $(BUILD)/train/,sys.o sgemm.o kernels.o model.o tui.o main.o)
DATA       ?= $(REPO)/data/tinyshakespeare.txt
$(BUILD)/train:
	mkdir -p $@
$(BUILD)/train/%.o: $(TRAIN)/%.S $(TRAIN)/train.h | $(BUILD)/train
	$(CC) $(ARCH) -I$(TRAIN) -c $< -o $@
$(BUILD)/asm-gpt-train: $(TRAIN_OBJS)
	$(CC) $(ARCH) $^ -o $@
train: $(BUILD)/asm-gpt-train
test-train: $(BUILD)/asm-gpt-train
	@test -f $(DATA) || { echo "missing $(DATA): see 03-minigpt-train/README.md" >&2; exit 2; }
	$(PY) $(REPO)/scripts/verify_train_ref.py --bin $(BUILD)/asm-gpt-train --data $(DATA)
	$(PY) $(REPO)/scripts/verify-train-np/verify_train_np.py --bin $(abspath $(BUILD)/asm-gpt-train) --data $(abspath $(DATA))

clean:
	rm -rf $(BUILD)
