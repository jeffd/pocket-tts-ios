//! Tests for configuration types

#[cfg(test)]
mod tests {
    use crate::config::{available_variant_infos, ModelManifest, PocketTTSPackConfig, PocketVoiceInfo, TTSConfig};

    #[test]
    fn test_default_config() {
        let config = TTSConfig::default();
        assert_eq!(config.voice_index, 0);
        assert!((config.temperature - 0.7).abs() < 0.001);
        assert!((config.top_p - 0.9).abs() < 0.001);
        assert!((config.speed - 1.0).abs() < 0.001);
        assert_eq!(config.consistency_steps, 2);
        assert!(!config.use_fixed_seed);
        assert_eq!(config.seed, 42);
    }

    #[test]
    fn test_low_latency_config() {
        let config = TTSConfig::low_latency();
        assert_eq!(config.consistency_steps, 1);
    }

    #[test]
    fn test_high_quality_config() {
        let config = TTSConfig::high_quality();
        assert_eq!(config.consistency_steps, 5);
        assert!((config.temperature - 0.5).abs() < 0.001);
    }

    #[test]
    fn test_config_validation_valid() {
        let config = TTSConfig::default();
        assert!(config.validate().is_ok());
    }

    #[test]
    fn test_config_validation_invalid_voice() {
        let config = TTSConfig {
            voice_index: 21, // Invalid: must be 0-20
            ..Default::default()
        };
        assert!(config.validate().is_err());
        assert!(config.validate().unwrap_err().contains("Voice index"));
    }

    #[test]
    fn test_config_validation_invalid_temperature_high() {
        let config = TTSConfig {
            temperature: 1.5, // Invalid: must be 0.0-1.0
            ..Default::default()
        };
        assert!(config.validate().is_err());
        assert!(config.validate().unwrap_err().contains("Temperature"));
    }

    #[test]
    fn test_config_validation_invalid_temperature_low() {
        let config = TTSConfig {
            temperature: -0.1, // Invalid: must be 0.0-1.0
            ..Default::default()
        };
        assert!(config.validate().is_err());
    }

    #[test]
    fn test_config_validation_invalid_top_p_high() {
        let config = TTSConfig {
            top_p: 1.5, // Invalid: must be 0.1-1.0
            ..Default::default()
        };
        assert!(config.validate().is_err());
        assert!(config.validate().unwrap_err().contains("Top-P"));
    }

    #[test]
    fn test_config_validation_invalid_top_p_low() {
        let config = TTSConfig {
            top_p: 0.05, // Invalid: must be 0.1-1.0
            ..Default::default()
        };
        assert!(config.validate().is_err());
    }

    #[test]
    fn test_config_validation_invalid_speed_high() {
        let config = TTSConfig {
            speed: 3.0, // Invalid: must be 0.5-2.0
            ..Default::default()
        };
        assert!(config.validate().is_err());
        assert!(config.validate().unwrap_err().contains("Speed"));
    }

    #[test]
    fn test_config_validation_invalid_speed_low() {
        let config = TTSConfig {
            speed: 0.3, // Invalid: must be 0.5-2.0
            ..Default::default()
        };
        assert!(config.validate().is_err());
    }

    #[test]
    fn test_config_validation_invalid_consistency_steps_high() {
        let config = TTSConfig {
            consistency_steps: 6, // Invalid: must be 1-5
            ..Default::default()
        };
        assert!(config.validate().is_err());
        assert!(config.validate().unwrap_err().contains("Consistency"));
    }

    #[test]
    fn test_config_validation_invalid_consistency_steps_zero() {
        let config = TTSConfig {
            consistency_steps: 0, // Invalid: must be 1-5
            ..Default::default()
        };
        assert!(config.validate().is_err());
    }

    #[test]
    fn test_config_boundary_values() {
        // Test minimum valid values
        let min_config = TTSConfig {
            voice_index: 0,
            temperature: 0.0,
            top_p: 0.1,
            speed: 0.5,
            consistency_steps: 1,
            use_fixed_seed: false,
            seed: 0,
        };
        assert!(min_config.validate().is_ok());

        // Test maximum valid values
        let max_config = TTSConfig {
            voice_index: 20,
            temperature: 1.0,
            top_p: 1.0,
            speed: 2.0,
            consistency_steps: 5,
            use_fixed_seed: true,
            seed: u32::MAX,
        };
        assert!(max_config.validate().is_ok());
    }

    #[test]
    fn test_voice_info_creation() {
        let voice = PocketVoiceInfo {
            index: 0,
            slug: "alba".to_string(),
            name: "Alba".to_string(),
            gender: "male".to_string(),
            style: "reading".to_string(),
            description: "Clear male reading voice".to_string(),
        };
        assert_eq!(voice.index, 0);
        assert_eq!(voice.slug, "alba");
        assert_eq!(voice.name, "Alba");
        assert_eq!(voice.gender, "male");
        assert_eq!(voice.style, "reading");
    }

    #[test]
    fn test_model_manifest_default() {
        let manifest = ModelManifest::default();
        assert_eq!(manifest.version, "2.0.0");
        assert_eq!(manifest.model_id, "kyutai/pocket-tts");
        assert_eq!(manifest.license, "CC-BY-4.0");
        assert_eq!(manifest.parameters, 117_856_642);
        assert_eq!(manifest.sample_rate, 24000);
        assert!((manifest.frame_rate - 12.5).abs() < 0.001);
        assert_eq!(manifest.hidden_size, 1024);
        assert_eq!(manifest.num_layers, 6);
        assert_eq!(manifest.num_heads, 16);
        assert_eq!(manifest.vocab_size, 4001);
    }

    #[test]
    fn test_available_variants_include_stable_and_preview_packs() {
        let variants = available_variant_infos();
        assert_eq!(variants.len(), 12);
        assert!(variants.iter().any(|variant| variant.slug == "english" && !variant.is_preview));
        assert!(variants
            .iter()
            .any(|variant| variant.slug == "german_24l" && variant.is_preview));
    }

    #[test]
    fn test_legacy_pack_defaults_match_expected_runtime_shape() {
        let config = PocketTTSPackConfig::legacy_default();
        assert_eq!(config.flow_lm.transformer.num_layers, 6);
        assert_eq!(config.flow_lm.lookup_table.n_bins, 4000);
        assert_eq!(config.mimi.quantizer.dimension, 32);
        assert_eq!(config.mimi.inner_dim, None);
        assert_eq!(config.mimi.outer_dim, Some(512));
    }

    #[test]
    fn test_pack_config_parses_upstream_yaml_shape() {
        let yaml = r#"
weights_path: hf://kyutai/pocket-tts/languages/german/model.safetensors@main
weights_path_without_voice_cloning: hf://kyutai/pocket-tts-without-voice-cloning/languages/german/model.safetensors@main
pad_with_spaces_for_short_inputs: true
remove_semicolons: true
model_recommended_frames_after_eos: 4
flow_lm:
  insert_bos_before_voice: true
  dtype: float32
  flow:
    depth: 6
    dim: 512
  transformer:
    d_model: 1024
    hidden_scale: 4
    max_period: 10000
    num_heads: 16
    num_layers: 24
  lookup_table:
    dim: 1024
    n_bins: 4000
    tokenizer: sentencepiece
    tokenizer_path: hf://kyutai/pocket-tts-without-voice-cloning/languages/german/tokenizer.model@main
mimi:
  dtype: float32
  sample_rate: 24000
  inner_dim: 32
  outer_dim: 512
  channels: 1
  frame_rate: 12.5
  seanet:
    dimension: 512
    channels: 1
    n_filters: 64
    n_residual_layers: 1
    ratios: [6, 5, 4]
    kernel_size: 7
    residual_kernel_size: 3
    last_kernel_size: 3
    dilation_base: 2
    pad_mode: constant
    compress: 2
  transformer:
    d_model: 512
    input_dimension: 512
    output_dimensions: [512]
    num_heads: 8
    num_layers: 2
    layer_scale: 0.01
    context: 250
    dim_feedforward: 2048
  quantizer:
    dimension: 32
    output_dimension: 512
"#;
        let config: PocketTTSPackConfig = serde_yaml::from_str(yaml).expect("parse upstream pack yaml");
        assert!(config.flow_lm.insert_bos_before_voice);
        assert_eq!(config.flow_lm.transformer.num_layers, 24);
        assert_eq!(config.mimi.inner_dim, Some(32));
        assert_eq!(config.model_recommended_frames_after_eos, Some(4));
    }
}
