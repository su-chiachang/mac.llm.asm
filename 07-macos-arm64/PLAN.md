# 07-macos-arm64：llm.asm 的 Apple Silicon 原生移植計畫

範圍：**CPU（AArch64 NEON 組語）+ Metal GPU**。裸機 OS（Phase 02 / `00-engine/baremetal`）不在範圍內。

## 目標機器與限制

- 開發機：Apple M1 Pro、32 GB 統一記憶體、8 個效能核心 + 2 個節能核心、macOS 26。
- ISA：有 `FEAT_DotProd`、`FEAT_FP16`；**沒有** I8MM、BF16、SME。kernel 只能用 `SDOT`、`FMLA`、`FCVT`，不能用 `smmla`。
- 不能零 libc：arm64 macOS 會直接殺掉 static、不連 libSystem 的 Mach-O（實測 exit 137）。規則是：CPU 路徑**只用 libSystem**，所有運算都手寫組語，不用 C runtime 的計算函式。M3 起另外連 Metal、Foundation、libobjc，但 host 端仍是組語（透過 `objc_msgSend` 呼叫），沒有 Objective-C 或 Swift 原始碼；GPU kernel 用 MSL 寫。
- Darwin 的 syscall 號碼沒有公開、也不保證穩定，所以一律走 libSystem 匯出的函式，不直接寫 `svc #0x80`。
- 模型：主要目標是 Qwen3-0.6B、Qwen3-1.7B、Qwen3.5-2B。Qwen3.5-35B-A3B Q4_K_M（20.5 GiB）是延伸目標；Qwen4-35B-A3B 加上 PLE 表放不進 32 GB。

## 驗證基準

- `scripts/verify_ref.py`：獨立的 NumPy 參考實作，吃 `.asmbin` 格式的 Qwen3-0.6B Q8_0，所有數值都以它為準。
- `scripts/test_math.py`、`scripts/test_q4.py`：比對 kernel 與 NumPy 的結果。
- CI 用的參考提示詞與預期回覆（`scripts/test_qemu_boot.py --expect-text assist`）。

## 與原版的對照

| 原版 | 本移植 |
|---|---|
| `shared/*.asm` AVX2/FMA/F16C | `07-macos-arm64/kernels/*.S` NEON |
| `clone` + `futex` 執行緒池 | `pthread_create` + `os_sync_wait_on_address`（macOS 14.4 以上）或 `__ulock_wait` |
| `sched_getaffinity` / cgroup | `sysctl hw.perflevel0.physicalcpu`，只用效能核心 |
| `mmap` / `madvise` / `openat` | libSystem 的同名函式 |
| SM86 SASS + `nvrm` ioctl | 從組語透過 `objc_msgSend` 呼叫 Metal，kernel 用 `.metal` 寫 |
| `PORTING_GPU.md` 的 8 個 HAL 函式 | `alloc`→`MTLBuffer`（Shared）、`submit_compute`→command buffer、`wait_u64`→`MTLSharedEvent`、`dma_copy`→不需要（統一記憶體） |

## 里程碑

| # | 內容 | 通過標準 |
|---|---|---|
| M0 | 工具鏈（`nasm`、`llvm`、numpy）、在 macOS 上建出 x86 版、取得 Qwen3-0.6B Q8_0 `.asmbin`、產生 NumPy 參考輸出 | 能在 macOS 上 `make all`；`verify_ref.py` 產出參考 token 序列 |
| M1 | NEON kernel：Q8_0/Q4_0/Q4_K GEMV、RMSNorm、RoPE、SwiGLU、softmax、attention | 比對 NumPy，誤差在 `test_math.py` / `test_q4.py` 的容許範圍內 |
| M2 | Phase 01 原生 CLI：GGUF/`.asmbin` 載入、執行緒池、tokenizer、聊天迴圈、GQA attention | 提示詞 token ID 與參考完全相同；第一個 token 的 logits 餘弦相似度 ≥ 0.9999，top-10 相同；greedy 輸出前 N 個 token 一致。若要求逐 token 完全一致，需另做 FP32 啟動值的 Q8_0 kernel（見下方說明） |
| M3 | Metal 路徑：先跑煙霧 kernel（`out[tid] = tid*3 + base`），再做最小解碼集 | GPU 與 CPU 的 logits 一致，argmax 相同 |
| M4 | 移植 `00-engine/runtime`（HTTP/JSON/scheduler）與 Phase 03 訓練器 | `test_server.py`、`test_reference.py`、`verify_train_ref.py` 通過 |
| M5 | 在 macOS 上直接跑 Qwen3 全系列：取樣、0.6B/1.7B/4B/8B、Q4、GGUF 直接載入、CPU 批次 prefill、接上 HTTP server | 每個尺寸 `verify_ref.py --compare-asm`（`--exact`）greedy 全部一致；`--gpu` 與 CPU `--exact` token 一致；GGUF 載入後的映像與參考轉換器逐位元相同、跑出的 logits 與 token 也相同（ggml 與我們的匯出器量化捨入不同，所以跟 HF 匯出的 `.asmbin` 只差在約 0.8% 的 Q8 code 差 1）；`asm-llm-server --engine` 用真模型回答 |
| M6 | Qwen3.5（Gated DeltaNet + gated attention 混合架構）：先 CPU、再 Metal；延伸到 35B-A3B MoE | Qwen3.5-2B 對 `scripts/qwen35/ref_numpy.py` / `golden_2b.json` greedy 一致；Metal 與 CPU token 一致 |

## 與 llm.asm 對照（2026-12-06）

目標：在 macOS 上直接跑 Qwen，不需要 Linux、x86 或 NVIDIA。上游能跑的 Qwen 跟 07 目前的狀態：

| 能力 | 上游（x86 / RTX） | 07 macOS | 歸屬 |
|---|---|---|---|
| Qwen3-0.6B Q8_0 `.asmbin` v1/v2 | 01 CPU | CPU + Metal 完成 | M2/M3 |
| Qwen3-1.7B / 4B（tied embedding） | 01（`export_weights.py`） | 完成，真權重全套 `make verify` 通過（M5.2） | M5 |
| Qwen3-8B（untied `lm_head`） | 01 | loader 與 CPU/GPU 已支援，用合成權重驗過（M5.2）；真權重未測 | M5 |
| Q4_0 / Q4_K（`.asmbin` v4） | 01 | 完成：CPU（M5.3a，同 x86 只有預設 Q8 啟動值模式）與 Metal（M5.3b，Q4 × FP32） | M5 |
| temperature / top-p 取樣 | 01 `--temp/--topp/--seed` | 完成（M5.1） | M5 |
| CPU 批次 prefill | 01 | 完成（M5.4） | M5 |
| GGUF 直接載入 | 只有 00-engine 的 GPU 引擎 | Q8_0 完成（M5.5）；Q4_K_M（混 Q6_K）未做 | M5（超出上游 CPU 路徑，但是「直接跑」最需要的） |
| OpenAI 相容 HTTP 服務 | server + 外部 adapter | 完成：server（M4）+ `llm-asm --model` 當引擎（M5.6） | M5 |
| Qwen3.5-2B（`.asmbin` v3，DeltaNet 混合） | 02 `os-qwen35`（CPU，`shared/transformer.asm` 的 `QWEN35`） | CPU（M6.1）與 Metal（M6.2）完成，與 HF golden 一致，Metal 與 CPU `--exact` token 相同 | M6 |
| Qwen3.5 / Qwen4 35B-A3B MoE | 00-engine（SM86 SASS） | 無 | M6 延伸（Q4_K_M 約 20.5 GiB，32 GB 統一記憶體勉強放得下） |

M5 的順序：
1. M5.1 取樣：`_sample_top_p`（照 `shared/math.asm`）+ `--temp/--topp/--seed`，預設值同 01；取樣時 `--gpu` 不走 GPU argmax 的管線化解碼
2. M5.2 更大的 Qwen3：1.7B、4B 實測；loader 支援 untied `lm_head`（8B，Q8_0 約 8.7 GB）
3. M5.3 Q4：loader 支援 `.asmbin` v4（Q4_0 / Q4_K），接上 M1 的 NEON kernel；Metal Q4 matvec
4. M5.4 CPU 批次 prefill（`matmul_q8_0_batch_range`）
5. M5.5 GGUF：直接讀官方 `Qwen/Qwen3-*-GGUF` 的 Q8_0（載入時把 34 byte 交錯的 block 重排成 row-split），tokenizer 從 GGUF metadata 建 merge 表；Q4_K_M 會混用 Q6_K，需要另做 Q6_K kernel
6. M5.6 服務：照 `engine_abi.inc` 做 `--engine` adapter 模式，`asm-llm-server` 直接用真模型回答

## 進度

- **M0**（2026-12-05）：`make all` 在 macOS 上建出 x86 版（`brew install nasm llvm lld`；`Makefile` 補上 Homebrew `lld` 的路徑；`scripts/ci_fetch_model.sh` 修正 bash 3.2 展開空陣列的問題）。已產生 `models/qwen3-0.6b-q8_0.asmbin`（sha256 `14dc92c1…`）。NumPy 參考輸出存在 `07-macos-arm64/ref/qwen3-0.6b-q8_0.default.txt`：提示詞 25 個 token，生成 32 個 token，第一個 token 的 top-1 是 id 32。
- **M1**（2026-12-05）：`make -C 07-macos-arm64 test` 全部通過，共 23 項。
  - `scripts/test_math.py`（原檔未改）：expf 6e-8、sin/cos 3e-8、rope 頻率 6e-17、rmsnorm 2e-7、silu 1e-7、Q8_0 v1/v2 1e-7 / 5e-7
  - `scripts/test_q4.py`（原檔未改）：Q4_0 與 Q4_K 共 15 組，啟動值量化 bit-exact、切分行 bit-exact、rel_err ≤ 1.4e-6
  - `tests/test_ops.py`（新增）：softmax、RoPE、vec_add、argmax、dot、saxpy，另加不定長度的情況（softmax n=1/3/5/257、silu/vec_add/saxpy n=7、dot n=131，並檢查緩衝區尾端沒被寫壞）。attention 的 softmax 長度是 `pos+1`，所以必須支援任意 n
- **M2**（2026-12-05）：`07-macos-arm64/build/llm-asm` 原生 CLI 完成，`engine/*.S` 共約 1,700 行，只連 libSystem。
  - 內容：`.asmbin` v1/v2 載入、forward pass、GQA attention、BPE tokenizer、Qwen3 chat template、greedy decode、pthread 工作池、`--chat` 多輪對話、`--exact`
  - 參數與 stderr 格式都跟 x86 版相同，所以原檔未改的 `verify_ref.py --compare-asm` 可以直接驅動它
  - `make verify` 通過：
    - `--exact` 對 `verify_ref.py`：prompt token 相同，cos = 1.000000000，max diff 1.4e-5，greedy 52/52 個 token 完全一致，1 執行緒與 8 執行緒結果相同
    - 長序列：`--exact` 生成 280 個 token 也 280/280 完全一致（位置到約 310，cos 1.0，max diff 2.6e-5）
    - 預設模式（Q8 啟動值）對 `tests/verify_q8act.py`：top-5 相同，cos 0.99964，前 31 個 token 一致
  - 預設模式差距的來源（已查證，不是 kernel 錯誤）：
    - `make test-q8`：Q8_0×Q8_0 kernel 在實際形狀（K = 1024–16384、M 到 300、切分行）下，啟動值量化 bit-exact，rel err ≤ 1.3e-7，切分結果 bit-exact
    - `--dump-layers` 逐層比對（單 token "A"）：第 0–26 層 hidden state 的相對誤差都 ≤ 6e-6，第 27 層（最後一層）跳到 3.9e-4。最後一層的 MLP 會把維度 35 的巨大啟動值從約 6500 抵消到約 2400，相減放大了 1 ulp 的差異
    - 單層重播（用引擎自己的上一層輸出當輸入，跑參考實作的那一層）：第 1、13、26、27 層跟引擎的相對誤差都 ≤ 2e-7，可見每一層本身都算對了。進入第 27 層的差只有 0.037；參考實作吃引擎的輸入與吃自己的輸入，第 27 層輸出就差 0.92，恰好等於引擎與參考實作在該層的實測差（0.92）。所以放大來自這一層本身的運算，引擎沒有錯
    - 參考實作自己對自己：只把 rmsnorm 的平方和改成 f64，25 token 的預設提示詞 cos 就降到 0.99965，比引擎的 0.99964 只差一點。所以這個量級的差距是 Q8 量化把捨入差異放大的結果，跟提示詞有關，不是固定的底線
  - 載入器會驗證模型：只接受 Qwen3、QK-norm、tied Q8_0 embedding、2^19 槽的 merge 表；所有張量與 tokenizer 表的範圍都要在檔案內。不符合時印出具體錯誤（測過截斷檔、Q4 flag、沒有 QK-norm、untied、越界 offset），不會默默產生亂碼
  - `--chat`：多輪記憶、`/clear`、`/think`、`/nothink`、`/quit` 都測過
  - 效能（M1 Pro，Qwen3-0.6B Q8_0，8 個效能核心）：decode 約 130–142 tok/s；prefill 約 76–155 tok/s，目前是逐 token 做，還沒做批次 prefill
  - 執行緒要設 `QOS_CLASS_USER_INTERACTIVE`，否則 8 執行緒時會被排到節能核心，decode 掉到 45 tok/s
- **M3**（2026-12-05）：Metal 路徑完成，用 `llm-asm --gpu` 開啟。
  - Host：`engine/metal.S`，用組語透過 `objc_msgSend` 呼叫 Metal
    - selector 在初始化時快取，每個 command buffer 包在 autorelease pool 裡
    - 會檢查 command buffer 的狀態，MSL 編譯錯誤會印出來
  - MSL 內嵌在 binary 裡（`.incbin kernels/gpu.metal`），執行時才編譯，使用 `MTLMathModeSafe`。不依賴需要另外下載的 Metal toolchain
  - 統一記憶體：模型檔的 mmap 和所有 CPU 緩衝區都用 `newBufferWithBytesNoCopy` 包成 MTLBuffer，CPU 和 GPU 共用同一塊記憶體，不需要複製
  - Kernel（`kernels/gpu.metal`）：Q8_0×FP32 matvec、embedding、rmsnorm（也處理 QK-norm）、RoPE、KV 存取、GQA attention、vec_add、SiLU。數學跟 CPU 的 `--exact` 相同
  - Forward pass（`engine/forward_gpu.S`）：一個 token 編碼成一個 command buffer，約 507 次 dispatch（每層 18 次 × 28 層，加上 embedding、最後的 norm、LM head）。`--dump-layers` 時改成逐層送出，方便比對
  - 驗證：
    - `make test-gpu`：煙霧 kernel（n = 11、1000003）；matvec 在實際形狀（K = 1024–3072，含 151936×1024 的 LM head）上，跟 float64 的相對誤差 ≤ 2.4e-7，跟 NEON 的差 ≤ 4.6e-7
    - 原檔未改的 `verify_ref.py --compare-asm` 對 `--gpu`：cos = 1.000000000，greedy 52/52；長序列 280/280 個 token 完全一致
    - 連跑兩次，logits 和 token 都 bit-identical
    - 逐層 hidden state 跟 CPU `--exact` 的相對誤差 ≤ 7e-6
    - `--gpu --chat` 多輪對話的 token 序列跟 CPU 完全相同
  - 效能（Qwen3-0.6B）：decode 約 140 tok/s（生成 50 個 token），跟 CPU 8 執行緒差不多。prefill 約 70–100 tok/s，目前逐 token 送出
    - 實測瓶頸（`GPUEndTime − GPUStartTime` 加總後跟牆鐘時間比較，llm-asm 在 `--gpu` 時會印出）：GPU 忙碌時間佔 76–91%，所以瓶頸在 GPU kernel 本身，不在 CPU 端的編碼與 dispatch
    - 換算有效頻寬：400 個 token 時每個 token 約 8.2 ms GPU 時間，約 78 GB/s，只有 M1 Pro 的四成左右
    - 序列一長就變慢：50 個 token 時 140 tok/s，400 個時 112，2000 個時 59。attention kernel 一個 head 只用一個 threadgroup（共 16 個），而且對 t 是循序迴圈，是下一個要優化的地方
    - 記憶體：生成 50 個和 2000 個 token 時，最大 RSS 都是 17.8 MB，autorelease pool 沒有洩漏
  - 一併修掉的 bug：thread pool 的 worker 原本在啟動時才讀 `tp_gen` 當「已看過的世代」。如果第一個工作在 worker 啟動前就發出，worker 會跳過它，主執行緒就永遠等下去。連結 Metal 之後 thread 啟動變慢，8 執行緒時穩定重現。現在 worker 從世代 0 開始，修好後 2/8/16 執行緒各跑 6 次都正常
- **M3.1 GPU attention 與 prefill 優化**（2026-12-05）
  - Attention 沿 t 切分（flash-decoding）：`attn_part` 一個 threadgroup 處理 (kv head, part, token)，一次讀 K/V 就算完該 kv head 底下的所有 GQA query head（0.6B 是 2 個），用 online softmax，輸出未正規化的 {acc, m, l}。`attn_merge` 依 p = 0..np−1 的固定順序合併，沒有 atomics。part 長度只由 (n, token 數) 決定，所以連跑結果 bit-identical
    - decode：part 粒度 16、最多 16 段。n ≤ 16 時只有一段，直接寫輸出，不發 merge
  - 批次 prefill（`_gpu_prefill`，每 128 個 token 一個 command buffer）
    - `matmul_q8`：Q8_0 權重 × FP32 啟動值，`simdgroup_float8x8`，tile 是 64 列 × 32 token。每個 Q8_0 block 先反量化（q·s）到 threadgroup memory。數值是先乘 scale 再累加，跟 `--exact` 的「block 內點積後再乘 scale」捨入順序不同，對 float64 的相對誤差 ≤ 3.4e-6
    - `attn_prefill_{128,64}`：flash-attention 形式的因果 attention。一個 threadgroup 處理 64 個 query 列（token × GQA head），每 32 個位置把 K、V 各搬進 threadgroup memory 一次，QKᵀ 和 PV 都用 simdgroup 矩陣運算。依 head_dim 特化，讓 Q/O 留在暫存器；threadgroup 列另外 +4 float 的 padding，避免 bank conflict
    - 另外加了 `embed_q8_b`、`rope_b`、`kv_store_b`。cos/sin 仍由 CPU 用同一份 `_compute_rope_cs` 逐位置算，所以 RoPE 數值跟逐 token 路徑相同
    - `--dump-layers` 和只有 1 個 token 的 prompt 照舊走逐 token 的 `_gpu_forward`。批次結束後，`M_X` 放最後一個 token 經 final norm 的 hidden state，`M_LOGITS` 放它的 logits（`--dump-hidden`、`--dump-logits` 不受影響）
  - 驗證
    - `make test-gpu`：attention 涵蓋 part 邊界（n = 15/16/17、63/64/65、256/257）、GQA group 1/2/4/8、hd 64/128、B = 1…128 的因果批次；matmul 涵蓋 B = 1/5/33/77/128 和 M = 1000（不是 tile 的倍數）。全部對 float64 的相對誤差 ≤ 3.4e-6
    - `make verify`：`--gpu` 對 `verify_ref.py` 的 cos = 1.000000000，greedy 52/52
    - `tests/compare_gpu_cpu.py`（新增，已接進 `make verify`）：`--gpu` 對 CPU `--exact`
      - 600 個 token 的生成：600/600 一致
      - 412 token 的 prompt（4 個 chunk）、`-c 512`、三輪 `--chat`（prefill 的 pos0 > 0）都一致，prefill logits 的 cos ≥ 0.9999998
    - prompt 長度 1、2、127、128、129、257（chunk 邊界）：logits 和 hidden state 的 cos ≥ 0.9999996，token 完全一致
    - 連跑三次：logits 和 300 個生成 token 都 bit-identical
  - 效能（M1 Pro，Qwen3-0.6B Q8_0，`--gpu`）：

    | | 之前 | 之後 |
    |---|---|---|
    | decode，生成 50 個 token | 139 tok/s | 138 tok/s |
    | decode，400 個 | 112 | 122 |
    | decode，2000 個 | 59 | 92 |
    | prefill，412 token 的 prompt | 118 tok/s | 1010 tok/s（8.5×） |
    | prefill，1612 token | — | 1075 tok/s |
    | prefill，21 token | 70–90 | 133 |

    - 長序列 decode 剩下的變慢來自 FP32 KV cache 的頻寬：2000 個 token 時每個 token 要讀約 460 MB 的 K/V（28 層 × 8 個 kv head × 2000 × 128 × 4 B × 2），實測約 124 GB/s。要再改善得把 KV cache 改成 FP16，但數值就不再等於 `--exact`
    - 短 prompt 的 prefill 有約 110 ms 不是花在 GPU 上，看起來是第一個 command buffer 時 600 MB 權重 mapping 的 first-touch 成本。原本逐 token 的路徑在第一個 token 也付同樣的成本
    - 1612 token 的 prefill：GPU 時間 1.38 s，其中 attention 約 0.52 s，其餘（主要是 matmul）約 0.85 s，約 1.4 TFLOPS
  - 試過但沒有採用：
    - attention 直接從 device memory `simdgroup_load` K/V，不經 threadgroup memory：轉置讀取很慢，反而慢 2 倍
    - matmul 的 token tile 從 32 加到 64：16 個累加矩陣溢出暫存器，慢 4 倍
- **M3.2 GPU decode 優化**（2026-12-05）
  - 診斷：先前寫的「matvec 約 80 GB/s」是端到端數字（約 600 MB × 138 tok/s）。單獨量 matvec kernel 約 125 GB/s（lm_head 150 GB/s），每個 token 另有約 2 ms 花在約 520 次 dispatch 的小 kernel 與 dispatch 間隙上（實測單次 dispatch 約 2.8 µs）
  - matvec 核心：每個 simdgroup 算 2 列（`MV_R`），128 threads（`GPU_MV_*` 在 `gpu.h`），x 先載入暫存器。matvec 單獨約 4.1 ms/token（原本 5.0 ms），lm_head 約 185 GB/s
  - 融合：`matvec_q8_qkv`（q/k/v 一次 dispatch）、`matvec_q8_glu`（gate、up、silu_mul）、`matvec_q8_add`（o / down 投影直接加回殘差）、`qk_head`（QK-norm + RoPE + 寫 KV cache）。每層 dispatch 從約 18 次降到 8–9 次。prefill 不受影響
  - 結果（M1 Pro，`--gpu`）：

    | | M3.1 | M3.2 |
    |---|---|---|
    | decode，生成 50 個 token | 138 tok/s | 169 tok/s |
    | decode，400 個 | 122 | 147 |
    | decode，2000 個 | 92 | 98–105 |

  - 驗證：`make test`、`make verify`（含 `compare_gpu_cpu.py`）全部通過，GPU 與 CPU `--exact` 的 token 完全一致
  - 試過但沒有採用：一個 token 拆成多個 command buffer（每 4 層先 commit），想讓 GPU 跟 CPU 編碼重疊，結果短 decode 反而慢約 3%（168 → 163 tok/s）
  - 剩下的：每 token GPU 約 5.9 ms（matvec 4.1 ms），token 之間約 0.7 ms 是 CPU 同步與取樣。rmsnorm 併進 matvec 要每個 threadgroup 重算一次範數，未做
- **M3.3 prefill matmul 改寫**（2026-12-05，參考 llama.cpp `kernel_mul_mm` 的 `prec_f32` 版本）
  - threadgroup memory 改成 8×8 分塊排列（每塊 64 個連續 float），`simdgroup_load` stride 8，沒有 bank conflict，W 也不用轉置載入
  - 整塊在界內時直接 `simdgroup_store` 到 device memory，不再用 Cs 暫存。threadgroup memory 從 20 KB 降到 12 KB，每個核心可同時放 2 個 threadgroup
  - 仍是 FP32，數值等級不變：1616 token prefill 1075 → 約 1360 tok/s，419 token prompt 的 GPU 時間 328 → 228 ms。`make test`、`make verify` 全部通過
  - 單獨量 matmul（一個 128 token chunk、28 層）：62.4 → 38.6 ms，1.81 → 2.92 TFLOPS（理論峰值約 5.3）
  - 試過但沒有採用：W 改用 float4 寫入 + 轉置載入（2.65 TFLOPS，較慢）；下一個 k 區塊預先載入暫存器（2.89，沒差，每核心 2 個 threadgroup 已經藏住延遲）
- **M3.4 prefill attention softmax**（2026-12-05）
  - 逐段拿掉 `attn_prefill` 的各階段量時間，發現 softmax 占約 60%：原本每個 simdgroup 依序處理 8 列，每列 2 次 32-lane 歸約
  - 改成 8 列同時處理：每列 4 個 lane、每個 lane 8 個位置，歸約只要 2 次 shuffle。公式不變（仍用 `precise::exp`）
  - 單獨量（128 token chunk × 28 層，pos0 = 1920）：77 → 54 ms。端到端 prefill：1616 token 約 1575 tok/s，419 token 約 1350 tok/s
  - 試過但沒有採用：K/V tile 從 32 改成 16 個位置，讓每核心能放 2 個 threadgroup，反而慢 1.5 倍
  - 未採用但可選：`fast::exp` 再快約 17%，但精度較低，數值會偏離 `--exact`
- **M3.5 decode 管線化**（2026-12-05）
  - 量測：每個 token GPU 約 5.84 ms、wall 約 6.43 ms，約 0.6 ms（9%）是 GPU 在等 CPU（等待喚醒、CPU argmax、印 token、編碼下一個 token）
  - 做法：GPU 自己做 argmax（`argmax_f32`，同值取第一個 index，跟 `_argmax_f32` 一樣），結果寫進 `M_TOKS` 的 4 個 slot（`pos & 3`）；下一個 token 的 command buffer 從 slot 讀 token（`embed_q8_b`）。CPU 在 GPU 跑 pos 時就先編碼並 commit pos + 1，只等 pos 完成
  - 配套：`_gpu_submit`（commit、retain、pop autorelease pool）/ `_gpu_wait(cb)`；RoPE cos/sin 依 `pos & 1` 用兩列，避免覆蓋執行中的 command buffer 正在讀的那列；所有離開迴圈的路徑都先等掉執行中的 command buffer，`O_T2` 在那之前記錄
  - 只在 `--gpu` 且沒有 `--dump-layers` 時使用，其他情況仍走原本的同步迴圈
  - 結果：decode 50 個 token 169 → 187 tok/s，400 個 146 → 160，2000 個 108 → 114
  - 驗證：`make test`（新增 argmax 測試，含同值、全相同、最後一個元素）、`make verify` 全部通過；生成 2000 個 token 連跑 3 次完全相同且等於 CPU `--exact`；context 滿（`-c 256`）、`-n` 1/2/3/17 都跟 CPU 一致
  - 試過但沒有採用：把兩個 rmsnorm 併進 `qkv` / `glu` matvec（每個 threadgroup 自己算範數），反而 169 → 147 tok/s，因為每個 threadgroup 都要先讀完整個 x 並做一次歸約才能開始讀權重
- **M4.1 scheduler（`runtime/scheduler/`）**：把 `00-engine/runtime/scheduler`（paged KV、radix prefix cache、continuous batching、speculative verification，約 1,400 行 NASM）逐行翻成 AArch64，輸出 `libscheduler.dylib`
  - 保留原本的 label 與流程，方便對照；暫存器固定對應（`rdi`→x0 … `rbx`/`rbp`/`r12`–`r15`→x19–x24），內部函式沿用 x86 的「回傳值在 rax」慣例改用 x9，對外的 `sb_*` 是薄包裝：把 u32 參數零延伸、呼叫內部函式、`x0 = x9`
  - x86 用 CF 回傳的 `verify_window` / `bounded_draw` 改成 x15 = 0/1；`rep movs/stos` 改迴圈；`div` 改 `udiv` + `msub`；`mmap` 改走 libSystem（失敗是 -1，不是 `-errno`）
  - 驗證：原版 `test_reference.py`（ctypes）一字不改直接跑 dylib，7 組全部通過；`test_native` 改成 libSystem 的 `main`，呼叫順序不變；兩者都掛進 `make test`（`make test-scheduler`）
  - 原版 Makefile 用 `readelf` 檢查 ELF 的 `GNU_STACK`，Mach-O 沒有對應的東西，所以拿掉
- **M4.2 HTTP server（`runtime/http-server/`）**：把 `00-engine/runtime/http-server`（OpenAI 相容的 HTTP/1.1 server，約 3,400 行 NASM）翻成 AArch64，輸出 `build/asm-llm-server`
  - `CALL`/`RET` 巨集完全照 x86 的呼叫方式：回傳位址放在堆疊上（16 byte 一格）。所以原版「掉進下一個函式」「跳進函式中間」「JSON 解析器直接重設 `rsp`」這些寫法都能照搬；NZCV 在 `CALL`/`RET` 之間不變，用 ZF 回傳的函式照舊，用 CF 回傳的改成 ARM 的 C 旗標
  - epoll 用 kqueue 模擬（`kq_change` / `kq_wait`），每個 fd 記錄目前註冊了哪些 filter：要 `EPOLLIN` 就是 level-triggered 的 `EVFILT_READ`；只要 `EPOLLRDHUP` 就用 `EV_CLEAR` 的 `EVFILT_READ`，推論期間有資料進來也不會讓事件迴圈空轉；`EPOLLOUT` 對應 `EVFILT_WRITE`。`EV_EOF` 帶 socket 錯誤時當成 ERR|HUP（中途斷線），乾淨的 EOF 當成 RDHUP（半關閉）。epoll 就算 mask 是 0 也會回報 ERR/HUP，所以 client socket 至少保留 `EV_CLEAR` 的讀取 filter：client 半關閉之後再送 RST，推論中的請求也會馬上中斷，不用等下一次 `send` 才發現
  - syscall 改走 libSystem：`SYS` 巨集回傳 `-errno`，而且保留參數暫存器，跟 x86 `syscall` 一樣。`fcntl` 是 variadic，第三個參數要放在堆疊上。macOS 的 `sockaddr_in` 第一個 byte 是 `sin_len`；沒有 `MSG_NOSIGNAL`，所以全域忽略 SIGPIPE（原版本來就有忽略）
  - macOS 沒有 `PR_SET_PDEATHSIG`：server 被 SIGKILL 時，engine 改由 stdin 的 EOF 得知要結束（ABI 本來就規定 stdin 關閉代表 shutdown）
  - 驗證：`runtime/http-server/test_server.py` 是原版測試的 macOS 版，HTTP/JSON/SSE/IPC/並行/中斷的斷言一行都沒改，只把 Linux 專屬的檢查換掉：`/proc` 子程序 → `pgrep -P`、`/proc/<pid>/fd` → `lsof`、ELF 檢查 → Mach-O 只連 libSystem。原版檢查沒開 `/dev/nvidia`，用意是確認 HTTP process 不持有 GPU；這裡改由「只連 libSystem（沒有 Metal framework）」保證。外部 adapter 直接用原版的 `test_adapter.py`。連跑 4 次都通過，stress 前後都是 7 個 fd（跟 Linux 的結果一樣），mock 串流中位數：headers 0.26–0.38 ms、第一個內容 0.27–0.39 ms、6.2–7.6 萬 byte token/s。已掛進 `make test`（`make test-http`）
- **M4.3 訓練器（`train/`）**（2026-12-06，M4 完成）：把 `03-minigpt-train`（約 8,300 行 NASM：6x16 SGEMM、執行緒池、RMSNorm/RoPE/attention/SwiGLU/cross-entropy 的前向與反向、AdamW、checkpoint、Braille TUI）加上它用到的 `shared/syscalls.asm` / `shared/math.asm` 函式翻成 AArch64，輸出 `build/asm-gpt-train`（只連 libSystem）
  - 沿用 M4.2 的慣例（`train/train.h`）：暫存器固定對應，`ymmN` 拆成 `vN`（lane 0–3）+ `v(N+16)`（lane 4–7），16 個 ymm 剛好用完 32 個 v 暫存器；`vfmadd231ps` → `fmla`（同樣是 fused，捨入相同）；水平加總保持 x86 的配對順序；`CALL`/`RET` 模擬 x86 呼叫堆疊，所以堆疊參數在 callee 裡是 `[sp+16+8i]`
  - 執行緒池：`clone` + `futex` → pthread（2 MiB 堆疊）+ `os_sync_wait_on_address` / `os_sync_wake_by_address_all`（macOS 14.4+）。x86 是 TSO、ARM 不是，所以發布工作用 `ldaddal`（release）、worker 讀 generation 用 `ldar`、完成旗標用 `stlr`/`ldar`，睡眠/喚醒兩邊各一個 `dmb ish`，不會漏掉喚醒
  - 其他 OS 差異：`fstat` 只把 `st_size` 搬到 Linux `struct stat` 的位置（offset 48）；`sched_getaffinity` → `sysconf(_SC_NPROCESSORS_ONLN)`；`ioctl(TCGETS)` → `isatty`；`open`/`mkdir` 走 libSystem。`cvttsd2si` 溢位時 x86 得到 INT64_MIN、ARM `fcvtzs` 會飽和，有用到的地方都補回 x86 的結果。橫幅文字改成 AArch64/NEON（TUI 標題寬度跟著改），其餘輸出逐字相同
  - 驗證：原版 `scripts/verify_train_ref.py`（PyTorch CPU）一字不改：step 0 loss 差 0、每個 tensor 的梯度 max_abs ≤ 4.5e-8、cos = 1.0、10 步 AdamW 後權重差 1.55e-6、`-t 1` / `-t 8` / `-t 16` 逐位元相同（x86 上游的數字是 4.8e-7 / 3.4e-8 / 6.2e-6）；numpy 版 `verify_train_np.py` 也全部通過。已掛進 `make test`（`make test-train`，需要 `data/tinyshakespeare.txt` 與 torch）
  - 速度（M1 Pro，預設 L=6 D=192 B=16 T=128）：`-t 1` 2,751 tok/s、`-t 8` 16,388 tok/s（6.0 倍）。執行緒池的自旋次數照 x86 原樣，ARM 的 `yield` 比 x86 `pause` 短很多，所以很小的工作量會比較快進入睡眠路徑；沒有重新調
- **M5.1 取樣**（2026-12-06）：`kernels/math.S` 新增 `_sample_top_p`（逐行照 `shared/math.asm`：`logits × (1/temp)` → softmax → xorshift64* 取高 24 bit 當 u → `1 − topp ≤ 1e-5` 走完整 CDF，否則只留 `p ≥ max_p·(1 − topp)` 再按比例取），CLI 加 `--temp/--topp/--seed`，預設值同 01（0 = greedy、0.95、42），`engine/io.S` 加 `_parse_f32`（同 x86 的 double 累加）
  - 取樣時 `--gpu` 不走 GPU argmax 的管線化解碼（每個 token 都要把 logits 拿回 CPU）；greedy 仍走管線
  - 驗證：`make test-sample`（`tests/test_sample.py`）在 vocab 3 / 5 / 37 / 1000 / 151,936 上：RNG 狀態與 xorshift64* 完全相同、每個 token 跟「在 kernel 自己的 probs 上重放選取規則」完全一致（0 個不同）、probs 對 float64 softmax 的誤差 ≤ 2e-5、多次抽樣的分布與保留後重新正規化的機率一致（TV < 0.08）
  - 端到端（Qwen3-0.6B）：`--temp 0` 與預設 greedy 相同；同一個 seed 每次結果相同、不同 seed 不同；`--gpu` 取樣的 token 跟 CPU `--exact` 完全相同（3 組設定）；`make verify`（greedy 對參考、GPU == CPU）照樣全部通過
- **M5.2 更大的 Qwen3（進行中）**（2026-12-06）：loader 支援 untied `lm_head`（header offset 112，Qwen3-8B），`M_HEAD` 指向它（tied 時等於 embedding），CPU 與 Metal 的 LM head 都改讀 `M_HEAD`
  - `scripts/verify_ref.py` 只讀到 header offset 112、永遠拿 embedding 當 LM head；`tests/verify_ref_untied.py` 包一層：有 untied head 時只把最後那個 matvec 換成 `lm_head`，tied 模型的輸出跟原版逐字相同
  - 沒有真權重也能驗：`make verify-synth` 用 `scripts/make_synth_hf.py` 造兩個隨機權重的 checkpoint（真的 Qwen3 詞表與特殊 token）：(a) untied head、dim 256；(b) Qwen3-4B 的尺寸（2560 / 9728、32 heads / 8 kv），v2 row stride 2720 / 10336 只對齊 32 byte。兩者 `--exact` 與 `--gpu` 都 greedy 32/32 一致、logits cos = 1.0，`compare_gpu_cpu.py` 全部通過；原版 `verify_ref.py` 對 (a) 得到 cos ≈ 0、0/32（證明測試分得出用錯 head）
  - 真權重（`make verify MODEL=...`，程式碼不用改）：Qwen3-1.7B、4B 的 `--exact` 與 `--gpu` 都對 NumPy 參考 greedy 全對（1.7B 58/58、4B 64/64，logits cos 1.0），預設 Q8 模式 cos 0.99974 / 0.99947，GPU==CPU 全部通過，批次 prefill 與 `--no-batch` 逐 byte 相同
  - 速度（M1 Pro，128 token 生成；prefill 為 572 token prompt、CPU 批次）：

    | 模型 | CPU decode | `--gpu` decode | CPU prefill（批次 / 逐 token） |
    |---|---|---|---|
    | 0.6B | 131 tok/s | 175 tok/s | 409 / 145 tok/s |
    | 1.7B | 53 tok/s | 76 tok/s | 149 / 57 tok/s |
    | 4B | 25 tok/s | 35 tok/s | 64 / 26 tok/s |
  - 還沒做：Qwen3-8B 真權重（untied head，BF16 約 16 GB）
- **M5.4 CPU 批次 prefill**（2026-12-06）：`_transformer_forward_batch` 一次處理 32 個 token（同 x86 `PREFILL_BATCH`）：每層的 7 個投影用新的 `_matmul_q8_0_batch_range`（row 在外、token 在內：一列權重從記憶體讀一次，給 32 個 token 用），每個 (row, token) 跑的是跟逐 token 一樣的 `ROWDOT`；其餘（norm、QK-norm、RoPE、寫 KV、因果 attention、residual）照順序逐 token 跑同一套函式，只是把 `M_Q`/`M_K`/`M_V`/`M_ATT`/`M_COS`/`M_SIN` 指到該 token 那一列，所以結果逐位元相同。只用在預設的 Q8 模式；`--exact`、`--dump-layers`、`--gpu`、Q4 照舊；`--no-batch` 可關掉（同 01）
  - 驗證：`tests/compare_prefill.py`（掛進 `make verify`）：prompt 1 / 2 / 31 / 32 / 33 / 64 / 65 / 97 / 500 個 token × `-t 1/3/8`，prefill logits、最後的 hidden、生成的 token 跟 `--no-batch` 逐 byte 相同；3 輪 `--chat` 輸出相同；`make test`、`make verify`、`make verify-synth` 全部通過
  - 速度（Qwen3-0.6B，572 token prompt，M1 Pro 8 執行緒）：CPU prefill 145–170 → 約 400 tok/s（2.4–2.8 倍）
- **M5.3a Q4 模型（CPU）**（2026-12-06）：loader 吃 `.asmbin` v4，規則照 x86 `model_init` / `model_check`：要 fp16 scale、至少一個 Q4 flag；Q4_K 一定要有 Q4 layer；offset 120 的 mask 取低 7 bit、0 代表全部；q|k|v 與 gate|up 必須整組 Q4 或整組 Q8；只檢查真的是 Q4 的張量的 K（Q4_0 要 64 的倍數、Q4_K 要 256）；Q4 embedding 只能配 tied head
  - 每個投影的 row stride 各自算（Q4 是 `K/2 + K/16`），embedding / tied head 的 stride 也跟著變；模型多三個欄位 `M_Q4G`（Q4 的投影組）、`M_Q4T`（1 = Q4_0、2 = Q4_K）、`M_Q4E`（embedding 是 Q4_0）
  - forward 在每組 matmul 前設定權重型別（同 x86 `SET_WQ4`），Q8 組會重設成 0，避免 `--q8-keep` 混合檔把 Q4 型別帶到下一組；LM head 用 `M_Q4E`（Q4_0 或 Q8_0，就算 layer 是 Q4_K）；embedding 查表在 Q4 時改用 `_dequant_row_q4_0`
  - 跟 x86 一樣只跑預設的 Q8 啟動值模式：`--exact`、`--gpu` 遇到 Q4 檔會明確拒絕（x86 `FAST_Q8=0` 也拒絕 v4）；CPU 批次 prefill 依模型欄位判斷，Q4 走逐 token
  - 參考：上游沒有讀 v4 的端到端參考（`verify_ref.py` 只收 v1/v2），新增 `tests/verify_q4.py`：沿用 `verify_ref` 的 tokenizer / norm / RoPE / attention 與 `verify_q8act` 的 Q8 matvec，Q4 張量用 exporter 自己的 decoder 反量化後乘上 kernel 看到的 Q8_0 啟動值（Q4_0 與 Q4_K 的 kernel 在數學上正是這個乘積）；門檻同 `verify_q8act`（cos > 0.999、top-5、greedy 前綴 ≥ 8）
  - 驗證 `make verify-q4`（Qwen3-0.6B 匯出 6 種：Q4_0、Q4_K + imatrix、`--q8-keep qkv,o`、Q4_0 embedding、Q4_K layer + Q4_0 head + Q8 down、Q8 layer + Q4_0 embedding；`-t 1` 與全部核心結果相同）：全部通過，cos 0.99917–0.99973；Q4_0 只有 8/64 是 near-tie（第 8 步兩個候選在參考裡差 0.06，logit 約 19）。靈敏度：拿 Q8 檔、Q4_K 檔、混合檔的輸出去比 Q4_0 參考，cos 只有 0.94 / 0.92 / 0.97，top-5 都不符
  - `tests/test_q4_loader.py`（也在 `make verify-q4`）：複製真檔、改 header，11 種 v4 規則（含部分 q|k|v、部分 gate|up、沒有 fp16、Q4_K 沒有 layer、untied + Q4 embedding、v2 檔帶 Q4 flag、version 3）全部照預期載入或拒絕，`--exact` / `--gpu` 拒絕
  - Qwen3-1.7B Q4_0 真權重：cos 0.99973、前 45 個 token 一致。合成的 4B 尺寸模型（隨機權重）Q4_K 與 Q4_0 的誤差跟同一模型的 Q8 檔一樣（max_abs 0.092、cos 0.99979），但隨機權重的 logits 太平，greedy 前綴不適合當門檻（Q8 檔本身也只有 3/32）；只對齊 32 byte 的 Q4 row 已由 `make test-q4` 的 K = 9728 涵蓋
  - `make test`、`make verify`、`make verify-synth` 照舊全部通過
  - 速度（M1 Pro，CPU，128 token）：0.6B Q8 148 → Q4_0 205 / Q4_K 198 / Q4_0 + Q4 embedding 210 tok/s；1.7B Q8 56 → Q4_0 72 tok/s；檔案 0.6B 613 → 403 MB、1.7B 1753 → 1081 MB
- **M5.3b Q4 模型（Metal）**（2026-12-06）：`gpu.metal` 吃權重的 kernel 全部依權重型別產生：`block_dot<WT>` / `wload16<WT>` / `weight_at<WT>` 處理 Q8_0、Q4_0、Q4_K 三種 row（Q4 的 block b 是第 b/2 個 32 byte group 的第 (b & 1) 個 nibble），`MV_KERNELS` 產生 `matvec_T` / `_add` / `_qkv` / `_glu`，`matmul_w<WT>` 用 `host_name` 實體化成 `matmul_q8` / `matmul_q4_0` / `matmul_q4k`，embedding 多 `embed_q4_0` / `embed_q4_0_b`；共多 12 個 pipeline（`G_PIPES` 放大到 40 格）。`forward_gpu.S` 每組（qkv、o、gate/up、down）用 `GWT` / `GPIPE` 選 pipeline，LM head 與 embedding 看 `M_Q4E`
  - 數值是 Q4 權重 × FP32 啟動值（跟 Q8 的 `--gpu` = CPU `--exact` 同一套）；CPU 沒有 Q4 `--exact`（x86 也沒有），所以 `--exact` 遇到 Q4 仍拒絕，`--gpu` 可以
  - 參考：`tests/verify_q4.py --f32-act`（Q4 = 反量化權重 · FP32 x，Q8 = `verify_ref` 的 matvec），門檻同 `verify_ref --compare-asm`：每個 greedy token 相同、cos > 0.99999。Q8 檔當對照：52/52，與原本的 `make verify` 相同
  - 驗證 `make verify-q4`：6 種 0.6B Q4 檔 `--gpu` 全部 token 一致（cos 0.99999989–1.0000003），約 300 token 的 prompt（跨 GPU prefill chunk）也一致；`--dump-layers`（逐 token、非 pipeline，走 `embed_q4_0`）與 pipeline decode 的 token 相同。`--temp 0.01` 在 Q4_0 embedding 檔偏離 greedy 是正常取樣：那一步 " Often" 與 " often" 在參考裡只差 0.0078，temp 0.01 下後者的機率是前者的 46%
  - Q8 不變：舊 build（worktree）與新 build 在 Q8 0.6B `--gpu`、212 token prompt + 100 token 的 logits 與 token 逐位元相同；`make test`、`make verify`、`make verify-synth` 全部通過
  - 速度（M1 Pro，`--gpu`）：decode 0.6B Q8 175 → Q4_0 189 / Q4_K 183 tok/s，1.7B Q8 76 → Q4_0 91 tok/s；572 token prefill 0.6B 1452 → 1561 tok/s、1.7B 646 → 696 tok/s。0.6B 的 GPU decode 受 kernel 啟動開銷限制（M3.5），CPU Q4（205 tok/s）反而比較快
- **M5.5 GGUF 直接載入**（2026-12-06）：`-m` 可以直接給官方 `Qwen/Qwen3-*-GGUF` 的 Q8_0 檔。`model.S` 看到 magic `GGUF` 就交給新的 `engine/gguf.S`：把 GGUF 一次轉成記憶體裡的 `.asmbin` v2 映像（匿名 mapping，`--gpu` 時照樣包成 MTLBuffer），放掉檔案 mapping，再走原本的 header 路徑，所以 loader 檢查、CPU/Metal forward 全部不動
  - 解析：GGUF v2/v3，每次讀取都檢查邊界；metadata 取 `general.architecture`（要 `qwen3`）、`qwen3.*` 的 7 個整數與 eps、rope base、`general.alignment`、`tokenizer.ggml.{model,tokens,token_type,merges}`（model 要 `gpt2`）；巢狀陣列拒絕。張量名稱 `token_embd` / `output_norm` / `output` / `blk.N.{attn_norm, attn_q_norm, attn_k_norm, ffn_norm, attn_q, attn_k, attn_v, attn_output, ffn_gate, ffn_up, ffn_down}`，維度、型別（矩陣 Q8_0、norm F32）與範圍逐一檢查；有 `output.weight` 就當 untied LM head
  - 重排：GGUF Q8_0 block（fp16 d + 32 個 int8，34 byte）→ 每列 `[K int8][K/32 fp16]`；layer 內的位置、64 byte 對齊、fused q|k|v 與 gate|up 不可有 padding，全部照 `export_weights.py`；max_seq_len = min(4096, context_length)，同匯出器預設
  - tokenizer：NORMAL token 用 GPT-2 `bytes_to_unicode` 反解成原始 byte，CONTROL / USER_DEFINED 保留 UTF-8，其他（267 個 `[PAD…]` UNUSED）為空；merge `"a b"` 經暫時的 FNV-1a 字串雜湊查出 a、b、a+b 的 id，照 rank 順序插入 2^19 格的表，所以跟 Python 一格一格相同
  - 參考：`tests/gguf_to_asmbin.py`（自己寫的 GGUF 讀取器，不依賴 `gguf` 套件），同時也是獨立的轉換工具；CLI 加 `--write-asmbin FILE`（把載入後的映像寫出就結束，也能拿來一次轉檔）
  - 驗證 `make verify-gguf`（Qwen3-0.6B-Q8_0.gguf）：引擎映像與參考轉換器逐位元相同（643,469,504 B）；GGUF 與參考 `.asmbin` 在預設、`--exact`、`--no-batch`、`--gpu` 下兩個 prompt（含中文、emoji、tab）的 logits 與 token 逐位元相同；tokenizer 區塊（9,973,824 B）與 header 跟 HF 匯出的 `.asmbin` 完全相同；embedding 的 scale 100% 相同、code 99.16% 相同、其餘差 1（ggml 用 `x·(1/d_f32)`，匯出器用 `x·(1/fp16(d))`）；14 個竄改案例（版本、架構、tokenizer、張量型別/名稱/維度/offset、維度值、非 byte-level token、兩種截斷）各給對應錯誤；接著對映像跑整套 `make verify`：`--exact` 64/64、`--gpu` 64/64、GPU==CPU、批次 prefill 逐位元相同。GGUF 權重與 HF BF16 比對 cos ≈ 0.99995（沒有 Q/K 重排）
  - 來回測試（官方 0.6B 沒有的情況）：`tests/asmbin_to_gguf.py` 把 verify-synth 的合成檔寫回 GGUF（張量反序放、tokenizer 從檔案自己的表重建），u256（untied `output.weight`）與 q4x2（Qwen3-4B 維度，row stride 只是 32 的倍數、矩陣之間有 padding）載入後與 `export_weights.py` 原檔逐位元相同，參考轉換器也一樣；CPU 與 `--gpu` 輸出相同
  - 轉換時間約 0.15 秒（0.6B），之後 decode 速度與 `.asmbin` 相同
  - 限制：GGUF 的 max_seq_len 固定是 min(4096, context_length)，`-c` 超過 4096 會被截到 4096（`.asmbin` 可以重新匯出時用 `--max-seq-len`）
- **M5.6 服務**（2026-12-06）：`llm-asm --model ID` 是 Engine ABI v1 的引擎（新的 `engine/serve.S`），`asm-llm-server --engine build/llm-asm --model ID --engine-arg -m --engine-arg model.gguf [--engine-arg --gpu] --template qwen3` 就能用真模型回答；沒有 `-m` 時 ID 本身就是模型檔。上游沒有真的 adapter（只有 mock 與測試用的 `test_adapter.py`），這是第一個
  - BEGIN：伺服器送來的是套好模板的文字，`_tok_encode_special`（`tokenizer.S`）把 id 151643..151668 的字面拼法（`<|im_start|>`、`<think>`…，從模型自己的 token 表取、最長匹配）換成單一 id，中間的文字照常 BPE；結果跟 CLI 的 `_tok_chat_prompt` 相同。READY 回報實際 token 數與重用的 KV 數：KV 裡已有的 id（上一個請求的 prompt + 已餵進去的 token）跟新 prompt 相同的前綴直接保留，至少重跑最後一個 prompt token 拿 logits；prefill 走 `main.S` 抽出來的 `_prefill_ids`（GPU 批次 / CPU 批次 / 逐 token，同 CLI）
  - NEXT：先把上一個 token 餵進去（延後做，所以 TOKEN 一選出就送出），再用請求的 temperature 取樣（0 = greedy；top-p 與 PRNG 照 CLI 的 `--topp/--seed`）；EOS 或 context 滿了回 END。CANCEL 丟掉待餵的 token 回 ACK；空 prompt、放不進 context 的 prompt、沒有請求的 NEXT 回 ERROR（可恢復）；格式錯的 frame 結束程序（exit 1），stdin EOF 正常結束。max_tokens、stop、JSON 由 server 負責
  - 驗證 `make verify-engine`（`tests/test_engine.py`，CPU 與 `--gpu` 各一輪）：三個 prompt（含中文、emoji、換行）的 READY token 數與 CLI 相同、greedy 回答與 CLI `-p` 逐 byte 相同；第二輪重用 27/49 個 KV token，回答與沒有 cache 的新程序相同；CANCEL 後同一 prompt 重用 48/49、回答相同；ERROR 後繼續服務；`-c 24` 時太長的 prompt 回 ERROR、生成中 context 滿了回 END；同一 seed 的取樣兩次相同；壞 frame 結束程序。接著經過真的 `asm-llm-server`：`/v1/chat/completions` 一般與 SSE 回應都等於 CLI 的回答、prompt_tokens 相同；多輪對話回報 cached_tokens（14/41：server 的 qwen3 模板重繪上一輪 assistant 時不帶空的 think 區塊，所以前綴在那裡分歧，跟官方模板一致）；SIGTERM 正常結束
  - 限制：tokenizer 沒有 pretokenizer（同 CLI 與 x86），BPE 是 O(n²)，很長的 prompt 會慢；KV 重用只看「上一個請求」，沒有多組 cache（那是 `runtime/scheduler` 的事）
- **M6.1 Qwen3.5-2B（CPU）**（2026-12-07）：`-m` 可以直接吃 `scripts/export_weights.py` 匯出的 `.asmbin` v3（`scripts/ASMBIN_V3.md`：18 層 Gated DeltaNet + 6 層帶輸出 gate、部分 RoPE 的 full attention，248k 詞彙）。v1/v2/v4/GGUF 路徑不動
  - `engine/model35.S`：v3 loader，檢查照 x86 `model_check`（QWEN35）：flags 必須剛好是 tied + QK-norm + fp16、flags2 只認 gate / 已烘焙 1+w、rot_dim、DeltaNet 幾何（Hk == Hv ≤ 32、Dk == Dv == 128、conv 4）、聊天 id 與 argmax 上限在詞彙內、描述表每層 type 與 mask 一致、每個用到的 slot 都在檔內。KV cache 只給 full-attention 層（索引是它們的序號），DeltaNet 每層有 state [16][128][128] 與 conv 歷史 [3][6144]，pos 0 時清零
  - `engine/forward35.S`：逐 token forward，順序同 x86 與 `scripts/qwen35/ref_numpy.py`：full attention 一次 matmul 出 q|k|v|gate、逐 head QK-norm、前 64 維 RoPE（`_init_rope_freqs` 用 rot_dim）、attention 輸出先乘 sigmoid(gate) 再 o_proj；DeltaNet 一次 matmul 出 qkv|z、a/b 用 f32 權重對 f32 輸入做 dot、conv4 + SiLU、16 個 head 分給執行緒（`threads.S` 新的 `JOB_DN`，在 batch 分支之前判斷）：l2norm、softplus / decay / beta 用 f64、遞迴、gated rmsnorm（未烘焙的 w），最後 silu(z)·o 再 out_proj。`kernels/deltanet.S`：`sigmoid_mul`、`scale_f32`、`l2norm`、`conv4_step`、`deltanet_head`（每次 32 欄：kv 累加 8 個暫存器、delta 8 個，不碰 v8..v15）
  - 共用部分：聊天模板 id、`_tok_encode_special` 的範圍、`--think`（Qwen3.5 加 `<think>\n`）、聊天收尾的 `<|im_end|>\n` 改從 `g_m` 讀（Qwen3 預設、v3 讀 header）；取樣與 argmax 只看前 `M_NPICK` 個 id（v3 是 argmax_limit 248077，其後是垃圾列）。Qwen3.5 的 prefill 一律逐 token（DeltaNet 是遞迴的），`--gpu` 先拒絕（M6.2 已支援）
  - 引擎介面（`serve.S`）：DeltaNet 的 state 不能倒退、也不能把同一個 token 餵兩次，所以 v3 只有在新 prompt 完全延伸「已餵過的全部 id」時才重用 cache，否則從 0 重建
  - 驗證 `make verify-qwen35`（`tests/test_qwen35.py`；`tests/ref_qwen35_asmbin.py` 是直接讀 v3 檔的 NumPy 參考，數學同 `ref_numpy.py`，用的是引擎自己的 Q8_0 權重）：
    - 合成 8 層混合模型（`tests/make_synth35.py`，兩層 full attention）：每層每個位置的 x 與參考比，`--exact` 6.9e-6、預設模式 7.7e-3（RMS）；`-t 1/3/全部` logits 逐位元相同；15 種損壞檔各得到預期的錯誤；`--gpu` 被拒
    - 真的 Qwen3.5-2B：golden prompt 的 19 個 prompt id 與 HF 相同，greedy 輸出 `Hello there!`（9419, 1017, 0）後 EOS，預設與 `--exact` 都一致；第一個位置 HF top-5 logit 差 0.18（預設）/ 0.06（`--exact`）；24 層 × 19 位置與 NumPy 比 `--exact` 9.9e-6，預設模式 6.1e-2 RMS（int8 捨入在 24 層間放大，跟 W8A8 本身與 f32 的差距 3–6% 同量級，所以只當上限）；`--think`、兩輪 `--chat`（第二輪記得第一輪）
    - `tests/test_engine.py` 用 2B：與 CLI 相同、第二輪重用 81/104 且回答等於新程序、CANCEL 後同 prompt 重用 0、HTTP 一般 / SSE 等於 CLI、第二輪 HTTP cached 0（模板重繪的歷史與已餵的不同）
    - 上游 `scripts/verify_export_qwen35.py` 對匯出檔 PASS；Qwen3 回歸 `test`、`verify`、`verify-q4`、`verify-gguf`、`verify-engine` 全過（`test_q4_loader.py` 的「version 3」改為：被 v3 loader 拒絕；另加 version 5）
  - 速度（M 系列 P-core，預設模式）：decode 約 35 tok/s，prefill 約 45 tok/s（逐 token）
  - 限制：只有 CPU（M6.2 補上 Metal）；prefill 不批次；KV/state 不能部分重用；tokenizer 沒有 pretokenizer（同 x86，程式碼與縮排較可能和 HF 不同）；只測到一兩百個位置
- **M6.2 Qwen3.5-2B（Metal）**（2026-12-07）：`--gpu` 可以跑 `.asmbin` v3。數值同 Qwen3 的 Metal 路徑：Q8_0 權重 × FP32 啟動值，對應 CPU `--exact`
  - `engine/forward35_gpu.S`：逐 token 一個 command buffer，順序同 `forward35.S`。`_gpu_forward` 一進來看到 `M_ARCH35` 就轉過去，所以 `_gpu_forward_async`（流水線 decode）也走這裡；`transformer_forward` 改成先看 `--gpu` 再看 v3。full attention 重用 Qwen3 的 `matvec_q8`、`attn_part` / `attn_merge`（`_gpu_attn`，KV 位移是 full-attention 序號 × 每層大小；hd 256、group 4 第一次用到）、`matvec_q8_add` / `_glu`（gate|up 是同一個矩陣，up 指到第 hid 列）；cos/sin 由 CPU 寫在 `M_BCOS` / `M_BSIN` 的第 pos & 1 列（前一個 command buffer 可能還在讀另一列），pos 0 時 CPU 清 DeltaNet state（此時沒有在跑的 command buffer）
  - `kernels/gpu.metal` 新增三個 kernel：`qk_head_rot`（QK-norm + 只轉前 rot_dim 維的 RoPE，其餘維只正規化；`qk_head` 改成共用同一個函式，rot = hd 時與原本相同）、`sigmoid_mul`（attention 輸出 gate，公式同 NEON）、`deltanet_step`（一個 threadgroup 一個 head、128 執行緒，執行緒 j 管 q/k/v/z 的第 j 個通道與 S 的第 j 欄，S 的一列 128 個 float 由 128 個執行緒一起讀：a/b dot、conv4 + SiLU 與歷史更新、l2norm、softplus / decay / beta、遞迴、gated rmsnorm、silu(z) 乘上去，一次 dispatch）。Metal 沒有 f64，softplus / decay / beta 用 f32 `precise::`（CPU 用 f64）
  - `model35.S`：`--gpu` 時另配 attention partials（一個 token）、`M_BCOS` / `M_BSIN` 兩列、`M_TOKS`。流水線 decode 的 argmax 改看 `M_NPICK`（Qwen3 等於 vocab）
  - `main.S`：v3 不先送出 pos + 1 的推測 command buffer。Qwen3 在 pos 的 argmax 是 EOS 時直接丟掉即可（KV 那列之後會被覆寫），DeltaNet 的 state 卻已經吃進那個 EOS，聊天收尾又會再餵一次 `<|im_end|>`。回答文字幾乎不受影響（delta rule 對同一個 key 再寫一次的變化很小），但下一輪的 logits 差約 1：測試改用 logits 抓（拿掉這個判斷後實測差 0.97，有判斷時 1e-5）
  - 驗證 `make verify-qwen35`：
    - 合成模型 `--gpu` 每層每位置與 NumPy f32 參考比 6.3e-6（CPU `--exact` 6.9e-6），原本的「`--gpu` 被拒」拿掉
    - 2B：golden prompt id 與 `Hello there!` 一致，第一個位置 HF top-5 差 0.064（同 `--exact`）；24 層 × 19 位置與 NumPy 比 9.0e-6；三個 prompt 各生成 60 / 163 / 149 個 token，`--gpu` 與 `--exact` 的 id 全部相同；三輪 `--gpu --chat` 與 `--exact --chat` 逐 byte 相同，最後一輪 prefill logits 差 9.8e-6
    - `tests/test_engine.py` 對 v3 也跑 `--gpu`：與 CLI 相同、第二輪重用 81/104 且回答等於新程序、CANCEL 後重用 0、錯誤後繼續服務、`-c 24`、取樣可重現
    - Qwen3 回歸 `test`、`verify`、`verify-q4`、`verify-gguf`、`verify-engine` 全過
  - 速度（M1 Pro，30 token prompt、生成 156 token）：`--gpu` decode 約 66 tok/s、prefill 約 52 tok/s（逐 token）；同條件 CPU 預設模式 decode 約 42 tok/s、prefill 約 52 tok/s
  - 限制：prefill 逐 token、每個 token 一個 command buffer 並等它做完；`deltanet_step` 只有 H = 16 個 threadgroup；不做推測 decode
- **尚未移植**（`shared/` 裡有、arm64 還沒有）：
  - Qwen3.5 的批次 prefill（CPU 與 Metal；投影可以批次，DeltaNet 遞迴仍逐 token）
  - Q4 的 CPU 批次 prefill（目前 Q4 prefill 逐 token）；Metal Q4 matvec 調校（目前每個 lane 讀 32 byte 只用一半）
  - GGUF 的 Q4_K_M / Q6_K（官方 4B/8B 的 Q4_K_M 混用 Q6_K，而且各層型別不一致）；4B/8B 的官方 Q8_0 GGUF 未實測
  - 效能調校：多行並行、prefetch
  - GPU：decode 剩下的小 kernel 開銷（M3.5 後約 187 tok/s）、prefill attention 的其餘部分（softmax 仍約占一半；QK 用轉置載入 K）、FP16 KV cache（選配，會改變數值）、Q4 kernel
- **驗證基準的注意事項**：`verify_ref.py` 的 `matvec_q8_f32` 是 Q8_0 權重 × FP32 啟動值，相當於 x86 的 `FAST_Q8=0`，arm64 用 `--exact` 對應它（`_matmul_q8_f32_range`）。預設模式跟 x86 預設一樣是 `FAST_Q8=1`，會把啟動值量化成 Q8_0，所以另寫了 `tests/verify_q8act.py` 當它的參考。`--compare-asm` 只要求 CLI 介面相同，原生的 Mach-O 也能用

選配（研究性質）：Apple AMX 矩陣運算、直接寫 AGX 機器碼、35B MoE。

## 參考

- [`sapotero/llm.asm-macos`](https://github.com/sapotero/llm.asm-macos)：AArch64 + Metal 的移植。它的 kernel 用了 I8MM，M1 上不能跑，可參考 Metal host 的寫法。
- [`jpr5/llm.asm`](https://github.com/jpr5/llm.asm)：Phase 01 的 AArch64 Linux 版，宣稱與 x86 精確模式的輸出 byte-identical。
