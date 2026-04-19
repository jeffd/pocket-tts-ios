//! Kyutai Pocket TTS for iOS
//!
//! This crate provides native iOS inference for Kyutai Pocket TTS using Candle.
//! It exposes a `UniFFI` interface for Swift integration.

// Allow clippy warnings in generated UniFFI code
#![allow(clippy::empty_line_after_doc_comments)]

pub mod audio;
pub mod audio_analysis;
pub mod config;
pub mod engine;
pub mod error;
pub mod models;
pub mod modules;
pub mod tokenizer;
pub mod voices;

// Test modules
#[cfg(test)]
mod audio_tests;
#[cfg(test)]
mod config_tests;
#[cfg(test)]
mod error_tests;
#[cfg(test)]
mod lib_tests;

pub use config::{PocketVoiceInfo, TTSConfig};
pub use engine::PocketTTSEngine;
pub use error::PocketTTSError;
pub use tokenizer::PocketTTSTokenizer;

// UniFFI scaffolding
uniffi::include_scaffolding!("pocket_tts");

/// Library version
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// Get available voices
pub fn available_voices() -> Vec<PocketVoiceInfo> {
    voices::available_voice_infos()
}

/// Audio chunk for streaming synthesis
#[derive(Debug, Clone)]
pub struct AudioChunk {
    pub audio_data: Vec<u8>,
    pub sample_rate: u32,
    pub is_final: bool,
}

/// Synthesis result
#[derive(Debug, Clone)]
pub struct SynthesisResult {
    pub audio_data: Vec<u8>,
    pub sample_rate: u32,
    pub channels: u32,
    pub duration_seconds: f64,
}

/// Event handler trait for streaming synthesis
pub trait TTSEventHandler: Send + Sync {
    fn on_audio_chunk(&self, chunk: AudioChunk);
    fn on_progress(&self, progress: f32);
    fn on_complete(&self);
    fn on_error(&self, message: String);
}
