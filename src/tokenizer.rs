//! Tokenizer for Pocket TTS
//!
//! Uses SentencePiece for proper subword tokenization matching the Python reference.
//!
//! Portions of this file derived from:
//! https://github.com/babybirdprd/pocket-tts
//! Licensed under MIT

use std::path::{Path, PathBuf};

use sentencepiece::SentencePieceProcessor;

use crate::config::default_variant_slug;
use crate::error::PocketTTSError;

/// Wrapper for the SentencePiece tokenizer
pub struct PocketTokenizer {
    processor: SentencePieceProcessor,
}

impl PocketTokenizer {
    /// Load tokenizer from SentencePiece .model file
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, PocketTTSError> {
        let processor = SentencePieceProcessor::open(path.as_ref())
            .map_err(|e| PocketTTSError::TokenizationFailed(format!("Failed to load SentencePiece model: {}", e)))?;

        Ok(Self { processor })
    }

    /// Load tokenizer from bytes (for bundled models)
    pub fn from_bytes(data: &[u8]) -> Result<Self, PocketTTSError> {
        let processor = SentencePieceProcessor::from_serialized_proto(data).map_err(|e| {
            PocketTTSError::TokenizationFailed(format!("Failed to load SentencePiece from bytes: {}", e))
        })?;

        Ok(Self { processor })
    }

    /// Encode text to token IDs
    /// Uses SentencePiece BPE/Unigram tokenization for proper subword tokens
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, PocketTTSError> {
        // SentencePiece encode returns PieceWithId, we need to extract the IDs
        let pieces = self
            .processor
            .encode(text)
            .map_err(|e| PocketTTSError::TokenizationFailed(format!("Encoding failed: {}", e)))?;

        // Convert to u32 IDs
        let tokens: Vec<u32> = pieces.iter().map(|p| p.id as u32).collect();

        Ok(tokens)
    }

    /// Decode token IDs back to text
    pub fn decode(&self, ids: &[u32]) -> Result<String, PocketTTSError> {
        let text = self
            .processor
            .decode_piece_ids(ids)
            .map_err(|e| PocketTTSError::TokenizationFailed(format!("Decoding failed: {}", e)))?;

        Ok(text)
    }

    /// Get vocabulary size
    pub fn vocab_size(&self) -> usize {
        self.processor.len()
    }

    /// Get BOS token ID
    pub fn bos_token_id(&self) -> Option<u32> {
        self.processor.bos_id().map(|id| id as u32)
    }

    /// Get EOS token ID
    pub fn eos_token_id(&self) -> Option<u32> {
        self.processor.eos_id().map(|id| id as u32)
    }

    /// Get PAD token ID
    pub fn pad_token_id(&self) -> Option<u32> {
        self.processor.pad_id().map(|id| id as u32)
    }

    /// Get UNK token ID
    pub fn unk_token_id(&self) -> u32 {
        self.processor.unk_id()
    }
}

/// Public tokenizer wrapper exposed over UniFFI for lightweight token counting.
pub struct PocketTTSTokenizer {
    tokenizer: PocketTokenizer,
}

impl PocketTTSTokenizer {
    pub fn new(model_path: String) -> Result<Self, PocketTTSError> {
        Self::new_with_variant(model_path, None)
    }

    pub fn new_with_variant(model_path: String, variant: Option<String>) -> Result<Self, PocketTTSError> {
        let model_path = PathBuf::from(model_path);
        let requested_variant = variant.as_deref().unwrap_or(default_variant_slug());
        let tokenizer_path = if model_path.join("tokenizer.model").exists() {
            model_path.join("tokenizer.model")
        } else if model_path.join(requested_variant).join("tokenizer.model").exists() {
            model_path.join(requested_variant).join("tokenizer.model")
        } else {
            model_path.join(default_variant_slug()).join("tokenizer.model")
        };
        let tokenizer = PocketTokenizer::from_file(tokenizer_path)?;
        Ok(Self { tokenizer })
    }

    pub fn count_tokens(&self, text: String) -> Result<u32, PocketTTSError> {
        Ok(self.tokenizer.encode(&text)?.len() as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn bundled_tokenizer_model() -> Option<PathBuf> {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        [
            manifest_dir.join("../reprise/Models/tokenizer.model"),
            manifest_dir
                .join("../reprise/artifacts/pocket-tts-reading-voice-derivation/prepared-model/tokenizer.model"),
        ]
        .into_iter()
        .find(|path| path.exists())
    }

    #[test]
    fn test_tokenizer_creation() {
        // This test would require a .model file
        // Just verify the type compiles
        let _: fn() -> Option<PocketTokenizer> = || None;
    }

    #[test]
    fn test_public_token_counter_loads_bundled_sentencepiece_model() {
        let Some(tokenizer_path) = bundled_tokenizer_model() else {
            eprintln!("Skipping tokenizer model load test: bundled tokenizer.model not found.");
            return;
        };

        let model_dir = tokenizer_path.parent().unwrap().to_string_lossy().to_string();
        let tokenizer = PocketTTSTokenizer::new(model_dir).expect("load bundled tokenizer");
        let short_count = tokenizer.count_tokens("Hello world.".to_string()).expect("count short text");
        let long_count = tokenizer
            .count_tokens("Hello world. This is a longer PocketTTS chunking sample.".to_string())
            .expect("count longer text");

        assert!(short_count > 0);
        assert!(long_count > short_count);
    }
}
