#!/bin/bash
# Build pocket-tts-ios for macOS targets.
#
# Default output is arm64-only for deterministic vendoring in Reprise.
# Pass --arch universal (or set POCKET_TTS_MACOS_ARCH=universal) to include
# both arm64 and x86_64 slices for standalone distribution.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
OUTPUT_DIR="$PROJECT_DIR/target/xcframework-macos"
FRAMEWORK_NAME="PocketTTS"
ARCH_MODE="${POCKET_TTS_MACOS_ARCH:-arm64}"
source "$SCRIPT_DIR/patch-swift-bindings.sh"

usage() {
    cat <<'EOF'
Usage: ./scripts/build-macos.sh [--arch arm64|universal]

Modes:
  arm64      Build an arm64-only macOS XCFramework (default).
  universal  Build a macOS XCFramework containing arm64 + x86_64 slices.
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --arch)
            if [ "$#" -lt 2 ]; then
                echo "Error: --arch requires a value."
                usage
                exit 1
            fi
            ARCH_MODE="$2"
            shift 2
            ;;
        --help|-h)
            usage
            exit 0
            ;;
        *)
            echo "Error: unknown argument '$1'."
            usage
            exit 1
            ;;
    esac
done

case "$ARCH_MODE" in
    arm64) ;;
    universal|arm64+x86_64|arm64,x86_64) ARCH_MODE="universal" ;;
    *)
        echo "Error: unsupported arch mode '$ARCH_MODE'. Use arm64 or universal."
        exit 1
        ;;
esac

echo "Building pocket-tts-ios for macOS..."
echo "Project: $PROJECT_DIR"
echo "Output: $OUTPUT_DIR"
echo "Architecture mode: $ARCH_MODE"

if ! command -v cargo >/dev/null 2>&1; then
    echo "Error: cargo not found in PATH. Install Rust (https://rustup.rs) and try again."
    exit 1
fi

CARGO_CMD=(cargo)
if command -v rustup >/dev/null 2>&1; then
    if rustup run stable cargo --version >/dev/null 2>&1; then
        CARGO_CMD=(rustup run stable cargo)
    fi
fi

if command -v rustup >/dev/null 2>&1; then
    if rustup which rustc >/dev/null 2>&1; then
        export RUSTC
        RUSTC="$(rustup which rustc)"
    fi
fi

build_target() {
    local target="$1"
    local arch="$2"
    echo ""
    echo "Building for macOS ($target)..."
    export CMAKE_OSX_ARCHITECTURES="$arch"
    "${CARGO_CMD[@]}" build --release --target "$target"
}

echo ""
echo "Checking Rust targets..."
if command -v rustup >/dev/null 2>&1; then
    rustup target add aarch64-apple-darwin 2>/dev/null || true
    if [ "$ARCH_MODE" = "universal" ]; then
        rustup target add x86_64-apple-darwin 2>/dev/null || true
    fi
else
    echo "Warning: rustup not found; skipping target installation."
fi

rm -rf "$OUTPUT_DIR"
mkdir -p "$OUTPUT_DIR"

cd "$PROJECT_DIR"
unset CMAKE_GENERATOR
unset CMAKE_TOOLCHAIN_FILE

build_target "aarch64-apple-darwin" "arm64"

ARM_LIB="$PROJECT_DIR/target/aarch64-apple-darwin/release/libpocket_tts_ios.a"
if [ ! -f "$ARM_LIB" ]; then
    echo "Error: arm64 library not found at $ARM_LIB"
    exit 1
fi

MACOS_LIB="$ARM_LIB"
MACOS_LIB_LABEL="arm64"

if [ "$ARCH_MODE" = "universal" ]; then
    build_target "x86_64-apple-darwin" "x86_64"

    X86_LIB="$PROJECT_DIR/target/x86_64-apple-darwin/release/libpocket_tts_ios.a"
    if [ ! -f "$X86_LIB" ]; then
        echo "Error: x86_64 library not found at $X86_LIB"
        exit 1
    fi

    MACOS_LIB="$OUTPUT_DIR/libpocket_tts_ios_universal.a"
    MACOS_LIB_LABEL="arm64+x86_64"

    echo ""
    echo "Creating universal library..."
    lipo -create -output "$MACOS_LIB" "$ARM_LIB" "$X86_LIB"
fi

echo ""
echo "Generating Swift bindings..."
unset CMAKE_OSX_ARCHITECTURES
"${CARGO_CMD[@]}" run --bin uniffi-bindgen generate \
    src/pocket_tts.udl \
    --language swift \
    --out-dir "$OUTPUT_DIR/bindings"
patch_generated_swift_bindings "$OUTPUT_DIR/bindings/pocket_tts_ios.swift"

HEADERS_DIR="$OUTPUT_DIR/headers"
mkdir -p "$HEADERS_DIR"

cat > "$HEADERS_DIR/module.modulemap" <<'EOF'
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

cat > "$HEADERS_DIR/PocketTTS.h" <<'EOF'
#ifndef PocketTTS_h
#define PocketTTS_h

#include "pocket_tts_iosFFI.h"

#endif /* PocketTTS_h */
EOF

if [ -f "$OUTPUT_DIR/bindings/pocket_tts_iosFFI.h" ]; then
    cp "$OUTPUT_DIR/bindings/pocket_tts_iosFFI.h" "$HEADERS_DIR/"
fi

echo ""
echo "Creating XCFramework..."
xcodebuild -create-xcframework \
    -library "$MACOS_LIB" \
    -headers "$HEADERS_DIR" \
    -output "$OUTPUT_DIR/$FRAMEWORK_NAME.xcframework"

echo ""
echo "Copying Swift bindings..."
cp "$OUTPUT_DIR/bindings/pocket_tts_ios.swift" "$OUTPUT_DIR/"

echo ""
echo "Build complete!"
echo ""
echo "Output files:"
echo "  XCFramework: $OUTPUT_DIR/$FRAMEWORK_NAME.xcframework"
echo "  Swift file:  $OUTPUT_DIR/pocket_tts_ios.swift"
echo "  macOS slice: $MACOS_LIB_LABEL"
