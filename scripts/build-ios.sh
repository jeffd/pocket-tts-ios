#!/bin/bash
# Build pocket-tts-ios for iOS targets
#
# This script builds the Rust library for both iOS device and simulator,
# then packages them into an XCFramework for use in Xcode.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
OUTPUT_DIR="$PROJECT_DIR/target/xcframework"
FRAMEWORK_NAME="PocketTTS"
source "$SCRIPT_DIR/patch-swift-bindings.sh"

echo "Building pocket-tts-ios for iOS..."
echo "Project: $PROJECT_DIR"
echo "Output: $OUTPUT_DIR"

# Ensure required tools are available
if ! command -v cargo >/dev/null 2>&1; then
    echo "Error: cargo not found in PATH. Install Rust (https://rustup.rs) and try again."
    exit 1
fi

# Prefer rustup-managed cargo when available (ensures cross targets)
CARGO_CMD=(cargo)
if command -v rustup >/dev/null 2>&1; then
    if rustup run stable cargo --version >/dev/null 2>&1; then
        CARGO_CMD=(rustup run stable cargo)
    fi
fi

# Ensure rustc points at the rustup toolchain when available
if command -v rustup >/dev/null 2>&1; then
    if rustup which rustc >/dev/null 2>&1; then
        export RUSTC
        RUSTC="$(rustup which rustc)"
    fi
fi

# Ensure iOS targets are installed
echo ""
echo "Checking Rust targets..."
if command -v rustup >/dev/null 2>&1; then
    rustup target add aarch64-apple-ios 2>/dev/null || true
    rustup target add aarch64-apple-ios-sim 2>/dev/null || true
else
    echo "Warning: rustup not found; skipping target installation."
fi

# Clean previous builds
rm -rf "$OUTPUT_DIR"
mkdir -p "$OUTPUT_DIR"

# Build for iOS device (arm64)
echo ""
echo "Building for iOS device (aarch64-apple-ios)..."
cd "$PROJECT_DIR"

# Configure CMake for iOS cross-compilation with sentencepiece-sys:
# - CMAKE_GENERATOR=Xcode enables Xcode-specific CMake functions
# - CMAKE_TOOLCHAIN_FILE provides set_xcode_property function that sentencepiece needs
#   (cmake-rs doesn't use sentencepiece's bundled ios.toolchain.cmake)
export CMAKE_GENERATOR=Xcode
export CMAKE_TOOLCHAIN_FILE="$PROJECT_DIR/cmake/ios-device.toolchain.cmake"

${CARGO_CMD[@]} build --release --target aarch64-apple-ios

# Build for iOS simulator (arm64)
echo ""
echo "Building for iOS simulator (aarch64-apple-ios-sim)..."
export CMAKE_TOOLCHAIN_FILE="$PROJECT_DIR/cmake/ios-simulator.toolchain.cmake"
${CARGO_CMD[@]} build --release --target aarch64-apple-ios-sim

# Generate Swift bindings
# Unset iOS CMake variables so uniffi-bindgen builds for the host
echo ""
echo "Generating Swift bindings..."
unset CMAKE_GENERATOR
unset CMAKE_TOOLCHAIN_FILE
${CARGO_CMD[@]} run --bin uniffi-bindgen generate \
    src/pocket_tts.udl \
    --language swift \
    --out-dir "$OUTPUT_DIR/bindings"
patch_generated_swift_bindings "$OUTPUT_DIR/bindings/pocket_tts_ios.swift"

# Create header directory
HEADERS_DIR="$OUTPUT_DIR/headers"
mkdir -p "$HEADERS_DIR"

# Copy module map
cat > "$HEADERS_DIR/module.modulemap" << 'EOF'
framework module PocketTTS {
    umbrella header "PocketTTS.h"
    export *
    module * { export * }
}

module pocket_tts_iosFFI {
    header "pocket_tts_iosFFI.h"
    export *
}
EOF

# Create umbrella header
cat > "$HEADERS_DIR/PocketTTS.h" << 'EOF'
#ifndef PocketTTS_h
#define PocketTTS_h

#include "pocket_tts_iosFFI.h"

#endif /* PocketTTS_h */
EOF

# Copy FFI header from bindings
if [ -f "$OUTPUT_DIR/bindings/pocket_tts_iosFFI.h" ]; then
    cp "$OUTPUT_DIR/bindings/pocket_tts_iosFFI.h" "$HEADERS_DIR/"
fi

# Create XCFramework
echo ""
echo "Creating XCFramework..."

DEVICE_LIB="$PROJECT_DIR/target/aarch64-apple-ios/release/libpocket_tts_ios.a"
SIM_LIB="$PROJECT_DIR/target/aarch64-apple-ios-sim/release/libpocket_tts_ios.a"

if [ ! -f "$DEVICE_LIB" ]; then
    echo "Error: Device library not found at $DEVICE_LIB"
    exit 1
fi

if [ ! -f "$SIM_LIB" ]; then
    echo "Error: Simulator library not found at $SIM_LIB"
    exit 1
fi

xcodebuild -create-xcframework \
    -library "$DEVICE_LIB" \
    -headers "$HEADERS_DIR" \
    -library "$SIM_LIB" \
    -headers "$HEADERS_DIR" \
    -output "$OUTPUT_DIR/$FRAMEWORK_NAME.xcframework"

# Copy Swift bindings
echo ""
echo "Copying Swift bindings..."
cp "$OUTPUT_DIR/bindings/pocket_tts_ios.swift" "$OUTPUT_DIR/"

# Summary
echo ""
echo "Build complete!"
echo ""
echo "Output files:"
echo "  XCFramework: $OUTPUT_DIR/$FRAMEWORK_NAME.xcframework"
echo "  Swift file:  $OUTPUT_DIR/pocket_tts_ios.swift"
echo ""
echo "To use in Xcode:"
echo "  1. Drag $FRAMEWORK_NAME.xcframework into your Xcode project"
echo "  2. Add pocket_tts_ios.swift to your project"
echo "  3. Import and use PocketTTSEngine in your Swift code"
