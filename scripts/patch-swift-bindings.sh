#!/bin/bash
# Normalize UniFFI-generated Swift bindings for Swift 6 strict concurrency.

set -euo pipefail

patch_generated_swift_bindings() {
    local swift_file="$1"

    if [ ! -f "$swift_file" ]; then
        echo "Error: Swift bindings not found at $swift_file"
        exit 1
    fi

    perl -0pi -e '
        s/public struct PocketVoiceInfo(?:\: Sendable)? \{/public struct PocketVoiceInfo: Sendable {/;
        s/fileprivate (?:final class UniffiHandleMap<T>: \s*Sendable|class UniffiHandleMap<T>) \{/fileprivate final class UniffiHandleMap<T>: \@unchecked Sendable {/;
        s/(?:nonisolated\(unsafe\)\s+)?static (?:let|var) vtable: UniffiVTableCallbackInterfaceTtsEventHandler =/nonisolated(unsafe) static var vtable: UniffiVTableCallbackInterfaceTtsEventHandler =/;
        s/fileprivate static (?:let|var) handleMap = UniffiHandleMap<TtsEventHandler>\(\)/fileprivate static let handleMap = UniffiHandleMap<TtsEventHandler>()/;
        s/private (?:let|var) initializationResult: InitializationResult = \{/private let initializationResult: InitializationResult = {/;
    ' "$swift_file"
}
