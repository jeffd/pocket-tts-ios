# Pocket TTS iOS

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Platform: Apple](https://img.shields.io/badge/Platform-iOS%2017%2B%20%7C%20macOS-blue?logo=apple)](https://developer.apple.com/ios/)
[![Rust](https://img.shields.io/badge/Rust-1.75%2B-orange?logo=rust)](https://www.rust-lang.org/)
[![Backers](https://opencollective.com/unamentis/backers/badge.svg)](https://opencollective.com/unamentis)
[![Rust CI](https://github.com/UnaMentis/pocket-tts-ios/actions/workflows/rust.yml/badge.svg)](https://github.com/UnaMentis/pocket-tts-ios/actions/workflows/rust.yml)
[![iOS Build](https://github.com/UnaMentis/pocket-tts-ios/actions/workflows/ios.yml/badge.svg)](https://github.com/UnaMentis/pocket-tts-ios/actions/workflows/ios.yml)
[![Security](https://github.com/UnaMentis/pocket-tts-ios/actions/workflows/security.yml/badge.svg)](https://github.com/UnaMentis/pocket-tts-ios/actions/workflows/security.yml)

Native Apple implementation of Kyutai Pocket TTS using Rust/Candle (iOS + macOS).

## Overview

This crate provides on-device text-to-speech for iOS using the Kyutai Pocket TTS model. It uses the Candle ML framework for inference and UniFFI for Swift bindings.

## Releases

Pre-built XCFrameworks are available on the [Releases](https://github.com/UnaMentis/pocket-tts-ios/releases) page.

Each release includes:
- `PocketTTS.xcframework` - iOS static library (device + simulator)
- Swift bindings and wrapper files
- Integration documentation

See [docs/INTEGRATION.md](docs/INTEGRATION.md) for detailed integration instructions.

## Demo App

A full-featured iOS demo app is included for testing and validation.

<a href="tests/ios-harness/screenshot.png">
  <img src="tests/ios-harness/screenshot.png" width="300" alt="PocketTTS Demo App">
</a>

The demo app includes:
- **Text-to-Speech Synthesis** with the full upstream 21-voice catalog
- **Real-time Resource Monitoring** (memory, CPU, thermal state)
- **Performance Metrics** (synthesis time, audio duration, RTF)
- **Waveform Visualization** of generated audio
- **Audio Export** for validation testing

See [tests/ios-harness/README.md](tests/ios-harness/README.md) for setup instructions.

## Architecture

```
┌─────────────────────────────────────────────────┐
│              Swift/SwiftUI App                   │
├─────────────────────────────────────────────────┤
│         Generated Swift Bindings (UniFFI)        │
├─────────────────────────────────────────────────┤
│               PocketTTSEngine                    │
├─────────────────────────────────────────────────┤
│  FlowLM    │   MLPSampler   │   MimiDecoder    │
│ (70M)      │    (10M)       │     (20M)        │
└─────────────────────────────────────────────────┘
```

## Building

### Prerequisites

1. Rust toolchain with iOS targets:
   ```bash
   rustup target add aarch64-apple-ios
   rustup target add aarch64-apple-ios-sim
   ```

2. Xcode with iOS SDK

### Build XCFramework

```bash
./scripts/build-ios.sh
```

This creates:
- `target/xcframework/PocketTTS.xcframework` - Static library
- `target/xcframework/pocket_tts_ios.swift` - Swift bindings

### Build macOS XCFramework (non-Catalyst)

```bash
./scripts/build-macos.sh
```

This creates:
- `target/xcframework-macos/PocketTTS.xcframework` - macOS static library (arm64 + x86_64)
- `target/xcframework-macos/pocket_tts_ios.swift` - Swift bindings

### Integration with Xcode

1. Drag `PocketTTS.xcframework` into your Xcode project
2. Add `pocket_tts_ios.swift` to your Swift sources
3. Import and use:

```swift
import Foundation

// Bundle the full Models/ directory and pick a shipped language pack at load time.
let modelRootPath = Bundle.main.path(forResource: "Models", ofType: nil)!
let tts = PocketTTSSwift(modelRootPath: modelRootPath, variant: "english")
try await tts.load()

let shippedVariants = PocketTTSSwift.variants
let shippedVoices = PocketTTSSwift.voices

// Configure
let config = PocketTTSSwift.Config(
    voiceIndex: 0,  // Alba
    temperature: 0.7,
    topP: 0.9,
    speed: 1.0,
    consistencySteps: 2,
    useFixedSeed: false,
    seed: 42
)
try await tts.configure(config)

// Synthesize
let result = try await tts.synthesize(text: "Hello, world!")
// result.audioData contains WAV bytes
```

## Model Files

The model files should be placed in:
```
Models/
├── english/
│   ├── config.yaml
│   ├── model.safetensors
│   ├── tokenizer.model
│   └── voices/
│       ├── alba.safetensors
│       ├── anna.safetensors
│       ├── ...
│       └── vera.safetensors
├── german/
│   └── ...
└── spanish_24l/
    └── ...
```

Legacy flat English bundles remain loadable for backwards compatibility, but new
downloads and releases should ship the pack-based `Models/<variant>/...` layout.

## Features

- **21 Upstream Preset Voices**: `alba`, `anna`, `azelma`, `bill_boerst`, `caro_davy`, `charles`, `cosette`, `eponine`, `eve`, `fantine`, `george`, `jane`, `javert`, `jean`, `marius`, `mary`, `michael`, `paul`, `peter_yearsley`, `stuart_bell`, `vera`
- **Variant-Aware Loading**: Load English, German, Italian, Portuguese, Spanish, and preview 24-layer packs from one bundled `Models/` root
- **Reference Audio Voice Cloning**: Preserved for cloning-enabled upstream packs
- **Streaming Synthesis**: Low-latency audio generation with overlap-add
- **Configurable**: Temperature, top-p, speed, consistency steps
- **CPU Optimized**: Designed for efficient CPU inference

## Performance

- Stable 6-layer packs remain the default recommendation for Apple devices.
- Preview 24-layer packs should be benchmarked separately for TTFA, peak RSS,
  and RTF before enabling them by default on-device.

### Latency Benchmarking

Run latency tests to validate performance:
```bash
./scripts/run-latency-bench.sh --variant english --streaming
./scripts/run-latency-bench.sh --variant spanish_24l --all
```

See [docs/LATENCY_TESTING.md](docs/LATENCY_TESTING.md) for detailed benchmarking instructions.

## Audio Quality Assurance 🎯

**Why**: When optimizing a complex ML pipeline like TTS, it's easy to introduce regressions—small changes that degrade speech quality in subtle ways. Without objective measurements, you might only notice quality degradation after it's too late, or worse, ship degraded audio to users.

**The Challenge**: Getting the last few percentage points of quality requires rigorous validation:
- Is the Rust decoder producing identical output to Python?
- Do optimizations improve or degrade intelligibility?
- Are we introducing noise, distortion, or artifacts?

**Our Solution**: Comprehensive audio quality metrics with automated regression detection.

### Quality Metrics Suite

We measure five key aspects of TTS output quality:

| Metric | What It Measures | Target |
|--------|------------------|--------|
| **WER** (Word Error Rate) | Intelligibility via Whisper ASR | <5% excellent |
| **MCD** (Mel-Cepstral Distortion) | Spectral similarity to reference | <6 dB good |
| **SNR** (Signal-to-Noise Ratio) | Signal health and cleanliness | >25 dB excellent |
| **THD** (Total Harmonic Distortion) | Audio distortion level | <40% acceptable |
| **Spectral** (Centroid, Rolloff, Flatness) | Frequency characteristics | Tracked |

### Automated Regression Detection

Every code change is validated automatically:

1. **Generate Test Audio** - Run full TTS pipeline on standard phrases
2. **Compute Quality Metrics** - Measure all 5 dimensions
3. **Compare to Baseline** - Detect regressions automatically
4. **Block on Failure** - PRs with quality regressions cannot merge

```bash
# Run quality check locally
cd validation
python quality_metrics.py \
  --audio output.wav \
  --text "Hello, this is a test." \
  --whisper-model base \
  --output-json quality_results.json

# Compare to baseline
python baseline_tracker.py \
  --check-regression \
  --baseline baselines/baseline_v0.4.1.json \
  --metrics quality_results.json
```

### CI Integration

Quality metrics run automatically in GitHub Actions:

- **On Pull Requests**: Check for regressions (blocking)
- **On Main Branch**: Update baseline after successful merge
- **Quality Reports**: Uploaded as artifacts for every run

See [validation/README.md](validation/README.md) for detailed usage.

### Meta-Validation: Testing the Tests

Before trusting quality metrics, we validate them against known cases:

- ✅ **Run 0** (Meta-validation): Test metrics on synthetic audio with known properties
- ✅ **Run 1** (Sanity check): Verify metrics produce reasonable values on real TTS
- 🔄 **Run 2** (Cross-validation): Compare Rust vs Python outputs
- 🔄 **Run 3** (Stability check): Verify metrics are stable across runs

Only after all validation runs pass do we establish the quality baseline.

**Docs**:
- [validation/docs/QUALITY_METRICS.md](validation/docs/QUALITY_METRICS.md) - Metric definitions and formulas
- [validation/docs/ITERATIVE_VALIDATION.md](validation/docs/ITERATIVE_VALIDATION.md) - Validation process
- [validation/docs/REGRESSION_DETECTION.md](validation/docs/REGRESSION_DETECTION.md) - Usage guide

### Why This Matters

This system enables us to:
- **Catch regressions early** - Before they reach production
- **Optimize confidently** - Know if changes help or hurt quality
- **Track progress** - Quantify improvements over time
- **Ship with confidence** - Every release is validated against baseline

The last few percentage points of quality matter—they're the difference between "good enough" and "production ready."

## Autonomous Quality Optimization

An [autoresearch](https://github.com/karpathy/autoresearch)-style optimization loop that autonomously improves TTS audio quality. An AI agent iteratively modifies parameters or code, evaluates against a composite quality score, keeps improvements, and discards regressions — looping indefinitely toward a perfect score.

**How it works**: Each iteration follows: REMEMBER → ANALYZE → CHECK (dead ends) → MODIFY one thing → EVALUATE → COMPARE → DECIDE (commit or reset) → RECORD → REPEAT. A persistent memory system tracks dead ends, promising leads, and learned rules across sessions so the agent never repeats mistakes.

```bash
# Phase 1: Establish baseline
python autotuning/autotune.py --phase baseline --model-dir kyutai-pocket-ios

# Phase 2: Sweep individual parameters
python autotuning/autotune.py --phase sweep --param temperature --model-dir kyutai-pocket-ios

# Phase 3: Joint optimization
python autotuning/autotune.py --phase optimize --iterations 100 --model-dir kyutai-pocket-ios

# Phase 4: Autonomous AI agent loop (start a fresh Claude Code session, paste autotuning/program.md)
```

The composite score combines intelligibility (40%, WER), acoustic similarity (25%, MCD), signal quality (15%, SNR), waveform correlation (10%), and low distortion (10%, THD) into a single 0-1 scalar.

See [autotuning/README.md](autotuning/README.md) for details and [docs/research/autoresearch-tts-adaptation.md](docs/research/autoresearch-tts-adaptation.md) for the full design document.

## Development Quality

This project uses comprehensive development infrastructure:

- **Pre-commit hooks**: rustfmt, clippy, gitleaks, tests
- **CI/CD pipelines**: Lint, test, coverage, iOS build, security scan
- **Code coverage**: cargo-tarpaulin with 70% minimum threshold
- **AI review**: CodeRabbit integration

See [docs/quality/QUALITY_PLAN.md](docs/quality/QUALITY_PLAN.md) for details.

## Credits

This implementation builds upon excellent work from:

- **[Kyutai Labs](https://kyutai.org/)** - Original Pocket TTS model architecture and trained weights
- **[babybirdprd/pocket-tts](https://github.com/babybirdprd/pocket-tts)** - Complete Rust/Candle port that made iOS integration possible
- **[HuggingFace Candle](https://github.com/huggingface/candle)** - ML framework for efficient inference

See [ATTRIBUTION.md](ATTRIBUTION.md) for detailed attribution information.

## License

MIT (code), CC-BY-4.0 (model weights)
