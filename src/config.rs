//! Configuration types for Pocket TTS.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::PocketTTSError;

/// Voice information
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PocketVoiceInfo {
    pub index: u32,
    pub slug: String,
    pub name: String,
    pub gender: String,
    pub style: String,
    pub description: String,
}

/// Public metadata for a shipped Pocket TTS language pack.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PocketTTSVariantInfo {
    pub slug: String,
    pub language: String,
    pub display_name: String,
    pub num_layers: u32,
    pub is_preview: bool,
    pub is_recommended_default: bool,
}

/// Public metadata for the currently loaded model pack.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PocketTTSModelInfo {
    pub variant: String,
    pub language: String,
    pub display_name: String,
    pub num_layers: u32,
    pub sample_rate: u32,
    pub frame_rate: f32,
    pub voice_count: u32,
    pub supports_voice_cloning: bool,
    pub is_preview: bool,
    pub uses_legacy_layout: bool,
}

#[derive(Debug, Clone, Copy)]
struct VariantSpec {
    slug: &'static str,
    language: &'static str,
    display_name: &'static str,
    num_layers: u32,
    is_preview: bool,
    is_recommended_default: bool,
}

const VARIANT_SPECS: [VariantSpec; 12] = [
    VariantSpec {
        slug: "english",
        language: "English",
        display_name: "English",
        num_layers: 6,
        is_preview: false,
        is_recommended_default: true,
    },
    VariantSpec {
        slug: "english_2026-01",
        language: "English",
        display_name: "English 2026-01",
        num_layers: 6,
        is_preview: false,
        is_recommended_default: false,
    },
    VariantSpec {
        slug: "english_2026-04",
        language: "English",
        display_name: "English 2026-04",
        num_layers: 6,
        is_preview: false,
        is_recommended_default: false,
    },
    VariantSpec {
        slug: "french_24l",
        language: "French",
        display_name: "French 24L",
        num_layers: 24,
        is_preview: true,
        is_recommended_default: false,
    },
    VariantSpec {
        slug: "german",
        language: "German",
        display_name: "German",
        num_layers: 6,
        is_preview: false,
        is_recommended_default: false,
    },
    VariantSpec {
        slug: "german_24l",
        language: "German",
        display_name: "German 24L",
        num_layers: 24,
        is_preview: true,
        is_recommended_default: false,
    },
    VariantSpec {
        slug: "italian",
        language: "Italian",
        display_name: "Italian",
        num_layers: 6,
        is_preview: false,
        is_recommended_default: false,
    },
    VariantSpec {
        slug: "italian_24l",
        language: "Italian",
        display_name: "Italian 24L",
        num_layers: 24,
        is_preview: true,
        is_recommended_default: false,
    },
    VariantSpec {
        slug: "portuguese",
        language: "Portuguese",
        display_name: "Portuguese",
        num_layers: 6,
        is_preview: false,
        is_recommended_default: false,
    },
    VariantSpec {
        slug: "portuguese_24l",
        language: "Portuguese",
        display_name: "Portuguese 24L",
        num_layers: 24,
        is_preview: true,
        is_recommended_default: false,
    },
    VariantSpec {
        slug: "spanish",
        language: "Spanish",
        display_name: "Spanish",
        num_layers: 6,
        is_preview: false,
        is_recommended_default: false,
    },
    VariantSpec {
        slug: "spanish_24l",
        language: "Spanish",
        display_name: "Spanish 24L",
        num_layers: 24,
        is_preview: true,
        is_recommended_default: false,
    },
];

fn variant_spec(slug: &str) -> Option<VariantSpec> {
    VARIANT_SPECS.iter().copied().find(|spec| spec.slug == slug)
}

pub fn available_variant_infos() -> Vec<PocketTTSVariantInfo> {
    VARIANT_SPECS
        .iter()
        .map(|spec| PocketTTSVariantInfo {
            slug: spec.slug.into(),
            language: spec.language.into(),
            display_name: spec.display_name.into(),
            num_layers: spec.num_layers,
            is_preview: spec.is_preview,
            is_recommended_default: spec.is_recommended_default,
        })
        .collect()
}

pub fn default_variant_slug() -> &'static str {
    "english"
}

pub fn default_variant_info() -> PocketTTSVariantInfo {
    variant_info_for_slug(default_variant_slug()).expect("default Pocket TTS variant should exist")
}

pub fn variant_info_for_slug(slug: &str) -> Option<PocketTTSVariantInfo> {
    variant_spec(slug).map(|spec| PocketTTSVariantInfo {
        slug: spec.slug.into(),
        language: spec.language.into(),
        display_name: spec.display_name.into(),
        num_layers: spec.num_layers,
        is_preview: spec.is_preview,
        is_recommended_default: spec.is_recommended_default,
    })
}

/// TTS synthesis configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TTSConfig {
    /// Voice index into the built-in voice catalog
    pub voice_index: u32,

    /// Temperature for sampling (0.0-1.0)
    /// Lower = more deterministic, Higher = more creative
    pub temperature: f32,

    /// Top-P (nucleus) sampling threshold (0.1-1.0)
    pub top_p: f32,

    /// Speech speed multiplier (0.5-2.0)
    pub speed: f32,

    /// Number of consistency steps (1-5)
    /// Higher = better quality, slower
    pub consistency_steps: u32,

    /// Use fixed seed for reproducibility
    pub use_fixed_seed: bool,

    /// Random seed (if use_fixed_seed is true)
    pub seed: u32,
}

impl Default for TTSConfig {
    fn default() -> Self {
        Self {
            voice_index: 0,
            temperature: 0.7,
            top_p: 0.9,
            speed: 1.0,
            consistency_steps: 2,
            use_fixed_seed: false,
            seed: 42,
        }
    }
}

impl TTSConfig {
    /// Create a low-latency configuration
    pub fn low_latency() -> Self {
        Self {
            consistency_steps: 1,
            ..Default::default()
        }
    }

    /// Create a high-quality configuration
    pub fn high_quality() -> Self {
        Self {
            consistency_steps: 5,
            temperature: 0.5,
            ..Default::default()
        }
    }

    /// Validate configuration values
    pub fn validate(&self) -> Result<(), String> {
        if self.voice_index as usize >= crate::voices::VOICE_CATALOG.len() {
            return Err(format!(
                "Voice index must be 0-{}, got {}",
                crate::voices::max_voice_index(),
                self.voice_index
            ));
        }
        if self.temperature < 0.0 || self.temperature > 1.0 {
            return Err(format!("Temperature must be 0.0-1.0, got {}", self.temperature));
        }
        if self.top_p < 0.1 || self.top_p > 1.0 {
            return Err(format!("Top-P must be 0.1-1.0, got {}", self.top_p));
        }
        if self.speed < 0.5 || self.speed > 2.0 {
            return Err(format!("Speed must be 0.5-2.0, got {}", self.speed));
        }
        if self.consistency_steps < 1 || self.consistency_steps > 5 {
            return Err(format!("Consistency steps must be 1-5, got {}", self.consistency_steps));
        }
        Ok(())
    }
}

/// Model configuration loaded from manifest
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelManifest {
    pub version: String,
    pub model_id: String,
    pub license: String,
    pub parameters: u64,
    pub sample_rate: u32,
    pub frame_rate: f32,
    pub hidden_size: u32,
    pub num_layers: u32,
    pub num_heads: u32,
    pub vocab_size: u32,
}

impl Default for ModelManifest {
    fn default() -> Self {
        Self {
            version: "2.0.0".into(),
            model_id: "kyutai/pocket-tts".into(),
            license: "CC-BY-4.0".into(),
            parameters: 117_856_642,
            sample_rate: 24000,
            frame_rate: 12.5,
            hidden_size: 1024,
            num_layers: 6,
            num_heads: 16,
            vocab_size: 4001,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct PocketTTSPackConfig {
    pub flow_lm: PocketTTSPackFlowLMConfig,
    pub mimi: PocketTTSPackMimiConfig,
    pub weights_path: Option<String>,
    pub weights_path_without_voice_cloning: Option<String>,
    #[serde(default)]
    pub pad_with_spaces_for_short_inputs: bool,
    #[serde(default)]
    pub remove_semicolons: bool,
    pub model_recommended_frames_after_eos: Option<usize>,
}

impl PocketTTSPackConfig {
    pub fn from_yaml_path(path: &Path) -> Result<Self, PocketTTSError> {
        let yaml = std::fs::read_to_string(path)
            .map_err(|e| PocketTTSError::ModelLoadFailed(format!("Failed to read {}: {}", path.display(), e)))?;
        serde_yaml::from_str(&yaml)
            .map_err(|e| PocketTTSError::ModelLoadFailed(format!("Failed to parse {}: {}", path.display(), e)))
    }

    pub fn legacy_default() -> Self {
        Self {
            flow_lm: PocketTTSPackFlowLMConfig {
                dtype: "float32".into(),
                flow: PocketTTSPackFlowConfig { dim: 512, depth: 6 },
                transformer: PocketTTSPackFlowTransformerConfig {
                    hidden_scale: 4,
                    max_period: 10_000.0,
                    d_model: 1024,
                    num_heads: 16,
                    num_layers: 6,
                },
                lookup_table: PocketTTSPackLookupTableConfig {
                    dim: 1024,
                    n_bins: 4000,
                    tokenizer: "sentencepiece".into(),
                    tokenizer_path: "tokenizer.model".into(),
                },
                weights_path: None,
                insert_bos_before_voice: false,
            },
            mimi: PocketTTSPackMimiConfig {
                dtype: "float32".into(),
                sample_rate: 24_000,
                channels: 1,
                frame_rate: 12.5,
                seanet: PocketTTSPackSEANetConfig {
                    dimension: 512,
                    channels: 1,
                    n_filters: 64,
                    n_residual_layers: 1,
                    ratios: vec![6, 5, 4],
                    kernel_size: 7,
                    residual_kernel_size: 3,
                    last_kernel_size: 3,
                    dilation_base: 2,
                    pad_mode: "constant".into(),
                    compress: 2,
                },
                transformer: PocketTTSPackMimiTransformerConfig {
                    d_model: 512,
                    input_dimension: 512,
                    output_dimensions: vec![512],
                    num_heads: 8,
                    num_layers: 2,
                    layer_scale: 0.01,
                    context: 250,
                    max_period: 10_000.0,
                    dim_feedforward: 2048,
                },
                quantizer: PocketTTSPackQuantizerConfig {
                    dimension: 32,
                    output_dimension: 512,
                },
                weights_path: None,
                inner_dim: None,
                outer_dim: Some(512),
            },
            weights_path: None,
            weights_path_without_voice_cloning: None,
            pad_with_spaces_for_short_inputs: false,
            remove_semicolons: false,
            model_recommended_frames_after_eos: None,
        }
    }

    pub fn supports_voice_cloning(&self) -> bool {
        self.weights_path.is_some()
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct PocketTTSPackFlowLMConfig {
    pub dtype: String,
    pub flow: PocketTTSPackFlowConfig,
    pub transformer: PocketTTSPackFlowTransformerConfig,
    pub lookup_table: PocketTTSPackLookupTableConfig,
    pub weights_path: Option<String>,
    #[serde(default)]
    pub insert_bos_before_voice: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PocketTTSPackFlowConfig {
    pub dim: usize,
    pub depth: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PocketTTSPackFlowTransformerConfig {
    pub hidden_scale: usize,
    pub max_period: f32,
    pub d_model: usize,
    pub num_heads: usize,
    pub num_layers: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PocketTTSPackLookupTableConfig {
    pub dim: usize,
    pub n_bins: usize,
    pub tokenizer: String,
    pub tokenizer_path: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PocketTTSPackMimiConfig {
    pub dtype: String,
    pub sample_rate: usize,
    pub channels: usize,
    pub frame_rate: f32,
    pub seanet: PocketTTSPackSEANetConfig,
    pub transformer: PocketTTSPackMimiTransformerConfig,
    pub quantizer: PocketTTSPackQuantizerConfig,
    pub weights_path: Option<String>,
    pub inner_dim: Option<usize>,
    pub outer_dim: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PocketTTSPackSEANetConfig {
    pub dimension: usize,
    pub channels: usize,
    pub n_filters: usize,
    pub n_residual_layers: usize,
    pub ratios: Vec<usize>,
    pub kernel_size: usize,
    pub residual_kernel_size: usize,
    pub last_kernel_size: usize,
    pub dilation_base: usize,
    pub pad_mode: String,
    pub compress: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PocketTTSPackMimiTransformerConfig {
    pub d_model: usize,
    pub input_dimension: usize,
    pub output_dimensions: Vec<usize>,
    pub num_heads: usize,
    pub num_layers: usize,
    pub layer_scale: f32,
    pub context: usize,
    #[serde(default = "default_max_period")]
    pub max_period: f32,
    pub dim_feedforward: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PocketTTSPackQuantizerConfig {
    pub dimension: usize,
    pub output_dimension: usize,
}

fn default_max_period() -> f32 {
    10_000.0
}
