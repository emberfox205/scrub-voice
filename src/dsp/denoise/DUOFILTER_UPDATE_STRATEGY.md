# Strategy: Integrating the New `DuoFilter` (SM-DM) Model & Checkpoint

* **Module:** DSP Acoustic Front-End (`src/dsp/denoise/`)
* **Target Model:** `src/dsp/denoise/model/DuoFilter/DuoFilter.py` (`use_sm_dm=True`)
* **Target Runtime:** `src/dsp/denoise/stateful_onnx/duofilter_streaming_denoiser.py` (`duofilter_stateful.onnx`)

---

## 1. Objective

Update the production stateful streaming denoiser (`DuoFilterStreamingDenoiser`) to use the new `DuoFilter` model and checkpoint with **Subband Magnitude Decoupled Masking (SM-DM)** enabled, eliminating redundant external band-splitting and phase-overwriting while preserving Vosk/Kaldi ASR stability.

---

## 2. Step-by-Step Implementation Plan

### Step 1: Port SM-DM into `DuoFilterStreaming`
* **File:** `src/dsp/denoise/stateful_onnx/DuoFilterStreaming.py`
* **Current State:** `DuoFilterStreaming.forward()` (lines 126–135) unconditionally calls `self.base.erb.bs(crm_sub)` and applies full-band Complex Ratio Masking (CRM) across all 257 bins, bypassing `DuoFilter.use_sm_dm`.
* **Action:**
  1. Port the SM-DM masking logic from `DuoFilter.forward()` (`src/dsp/denoise/model/DuoFilter/DuoFilter.py`, lines 217–258) into `DuoFilterStreaming.forward()` conditioned on `self.base.use_sm_dm`:
     * **0–2 kHz (bins `0..63`):** Apply full CRM (`m_low_r`, `m_low_i`) to `Yr[:, :, :64]`, `Yi[:, :, :64]`.
     * **2–8 kHz (subbands `64..127` → bins `64..256`):** Compute real magnitude gain `g_erb = torch.sqrt(m_high_r.pow(2) + m_high_i.pow(2) + 1e-8)`, project to 193 linear bins via `torch.matmul(g_erb, self.base.erb.bs_matrix.t())`, and scale `Yr[:, :, 64:]`, `Yi[:, :, 64:]` by `g_linear` (preserving high-frequency phase).
  2. Verify whether any encoder, bottleneck, or decoder layer dimensions changed in the new `DuoFilter` version. If so, update `self.cache_shapes` in `DuoFilterStreamingDenoiser.__init__()` (`src/dsp/denoise/stateful_onnx/duofilter_streaming_denoiser.py`, lines 150–157).

### Step 2: Align Checkpoint Loading & Re-Export ONNX
* **File:** `src/dsp/denoise/stateful_onnx/export_duofilter_streaming_onnx.py`
* **Action:**
  1. Ensure `DuoFilter(...)` initialization (line 27) matches the new checkpoint's training config (`use_ema_norm=False`, `use_sm_dm=True`, `use_skip_pconv`, `beta`).
  2. Temporarily test with `strict=True` in `base_model.load_state_dict(state_dict)` (line 31) so any key mismatches fail fast rather than being silently ignored.
  3. Export the updated stateful ONNX model (`T=32` frames = 0.5 s chunk @ 16 kHz) and verify PyTorch vs. ONNX Runtime parity (`max_diff < 1e-4`):
     ```bash
     python src/dsp/denoise/stateful_onnx/export_duofilter_streaming_onnx.py \
         --checkpoint src/dsp/denoise/checkpoint/<new_checkpoint>.ckpt \
         --output src/dsp/denoise/onnx/duofilter_stateful.onnx
     ```

### Step 3: Adjust Post-Processing in `DuoFilterStreamingDenoiser`
* **File:** `src/dsp/denoise/stateful_onnx/duofilter_streaming_denoiser.py`
* **Action:**
  1. **Remove external `phase_preservation` from `DuoFilterStreamingDenoiser`:**
     Because SM-DM already preserves `2–8 kHz` phase inside the ONNX graph, external `phase_preservation` is redundant and would overwrite the `0–2 kHz` phase denoised by SM-DM with raw DAS-beamformed phase. Remove the `phase_preservation` parameter/branch from `DuoFilterStreamingDenoiser.__init__()` and `enhance_chunk()` so `continuous_slope` scales the model's complex `enh_stft_t` directly via `effective_mag / (enh_mag + 1e-12)`.
  2. **Disable `ContinuousSlopeGainFloor` and legacy split-band/attenuation clamping by default:**
     Set `continuous_slope=False`, `atten_lim_db=None`, and `split_band_hz=None` as defaults in `DuoFilterStreamingDenoiser` and `src/dsp/run_dsp.py`, so the new `DuoFilter` (SM-DM) output goes directly to `torch.istft` without external frequency-floor clamping.
  3. **Retain time-domain ASR safety rails:**
     * **Micro-dither (`dither_dbfs=-65.0`) & `SoftKneeSNRBlender` (`snr_low_db=8.0`, `snr_high_db=18.0`):** Keep enabled to prevent Kaldi CMVN zero-variance collapse during pauses and to bypass denoising on clean/loud speech.

---

## 3. Verification & Benchmark Plan

Compare the updated ONNX model against the current production baseline (`0.7%` 6-scenario WER, `14.8%` 20s clinical macro WER, `< 500 ms` E2E latency budget):

1. **6-Scenario Continuous Slope & WER Check:**
   ```bash
   python test/test_continuous_slope.py
   ```
2. **20-Second Intraoperative Clinical Suite:**
   ```bash
   python test/test_denoiser_eval.py --suite 20s
   ```
3. **End-to-End Streaming Latency & SNR Sweep:**
   ```bash
   python test/benchmarks/bench_e2e.py \
       --manifest data/asr/bench_manifest.jsonl \
       --snr-sweep "20,10,0" \
       --seeds 1 \
       --out artifacts/bench_e2e_report
   ```
4. **Recommended A/B Matrix during Evaluation:**
   * `continuous_slope=True` vs. `continuous_slope=False` (with `split_band_hz=None`, `atten_lim_db=100.0`) to check if the new checkpoint preserves consonants without the magnitude floor.
