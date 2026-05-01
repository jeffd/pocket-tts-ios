//! Complete Pocket TTS Model
//!
//! Combines FlowLM transformer (with FlowNet) and Mimi decoder
//! into a complete text-to-speech pipeline.
//!
//! Portions of this file derived from:
//! https://github.com/babybirdprd/pocket-tts
//! Licensed under MIT

use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;

use super::flowlm::{FlowLM, FlowLMConfig, LatentStreamControl};
use super::mimi::{MimiConfig, MimiDecoder, MimiEncoder, StreamingMimiState};
use crate::config::{
    default_variant_slug, variant_info_for_slug, PocketTTSModelInfo, PocketTTSPackConfig, PocketTTSVariantInfo,
    TTSConfig,
};
use crate::error::PocketTTSError;
use crate::modules::embeddings::{VoiceBank, VoiceEmbedding};
use crate::tokenizer::PocketTokenizer;

#[derive(Debug, Clone)]
struct ResolvedModelPack {
    variant: String,
    variant_info: PocketTTSVariantInfo,
    model_path: PathBuf,
    tokenizer_path: PathBuf,
    voices_dir: PathBuf,
    config: PocketTTSPackConfig,
    uses_legacy_layout: bool,
}

impl ResolvedModelPack {
    fn model_info(&self, voice_count: usize, supports_voice_cloning: bool) -> PocketTTSModelInfo {
        PocketTTSModelInfo {
            variant: self.variant.clone(),
            language: self.variant_info.language.clone(),
            display_name: self.variant_info.display_name.clone(),
            num_layers: self.config.flow_lm.transformer.num_layers as u32,
            sample_rate: self.config.mimi.sample_rate as u32,
            frame_rate: self.config.mimi.frame_rate,
            voice_count: voice_count as u32,
            supports_voice_cloning,
            is_preview: self.variant_info.is_preview,
            uses_legacy_layout: self.uses_legacy_layout,
        }
    }
}

fn is_explicit_pack_dir(path: &Path) -> bool {
    path.join("model.safetensors").exists()
        || path.join("config.yaml").exists()
        || path.join("tokenizer.model").exists()
}

fn fallback_variant_info(slug: &str, num_layers: usize) -> PocketTTSVariantInfo {
    variant_info_for_slug(slug).unwrap_or(PocketTTSVariantInfo {
        slug: slug.into(),
        language: slug.replace('_', " "),
        display_name: slug.replace('_', " "),
        num_layers: num_layers as u32,
        is_preview: num_layers > 6,
        is_recommended_default: false,
    })
}

fn resolve_model_pack(model_root: &Path, variant: Option<&str>) -> Result<ResolvedModelPack, PocketTTSError> {
    let requested_variant = variant.unwrap_or(default_variant_slug());

    let pack_dir = if is_explicit_pack_dir(model_root) {
        model_root.to_path_buf()
    } else if model_root.join(requested_variant).is_dir() {
        model_root.join(requested_variant)
    } else if model_root.join(default_variant_slug()).is_dir() {
        model_root.join(default_variant_slug())
    } else {
        return Err(PocketTTSError::ModelLoadFailed(format!(
            "Could not resolve model pack in {}",
            model_root.display()
        )));
    };

    let uses_legacy_layout = !pack_dir.join("config.yaml").exists();
    let variant_slug = if is_explicit_pack_dir(model_root) && variant.is_some() {
        requested_variant.to_string()
    } else {
        pack_dir
            .file_name()
            .and_then(|name| name.to_str())
            .filter(|slug| variant_info_for_slug(slug).is_some())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| default_variant_slug().to_string())
    };

    let config = if pack_dir.join("config.yaml").exists() {
        PocketTTSPackConfig::from_yaml_path(&pack_dir.join("config.yaml"))?
    } else {
        PocketTTSPackConfig::legacy_default()
    };

    let model_path = pack_dir.join("model.safetensors");
    if !model_path.exists() {
        return Err(PocketTTSError::ModelLoadFailed(format!(
            "Missing model weights at {}",
            model_path.display()
        )));
    }

    let tokenizer_path = pack_dir.join("tokenizer.model");
    if !tokenizer_path.exists() {
        return Err(PocketTTSError::ModelLoadFailed(format!(
            "Missing tokenizer at {}",
            tokenizer_path.display()
        )));
    }

    let voices_dir = if pack_dir.join("voices").is_dir() {
        pack_dir.join("voices")
    } else if pack_dir.join("embeddings").is_dir() {
        pack_dir.join("embeddings")
    } else {
        return Err(PocketTTSError::ModelLoadFailed(format!(
            "Missing voices directory in {}",
            pack_dir.display()
        )));
    };

    let variant_info = fallback_variant_info(&variant_slug, config.flow_lm.transformer.num_layers);

    Ok(ResolvedModelPack {
        variant: variant_slug,
        variant_info,
        model_path,
        tokenizer_path,
        voices_dir,
        config,
        uses_legacy_layout,
    })
}

fn flowlm_config_from_pack(config: &PocketTTSPackConfig) -> FlowLMConfig {
    FlowLMConfig {
        vocab_size: config.flow_lm.lookup_table.n_bins + 1,
        hidden_size: config.flow_lm.transformer.d_model,
        intermediate_size: config.flow_lm.transformer.d_model * config.flow_lm.transformer.hidden_scale,
        num_layers: config.flow_lm.transformer.num_layers,
        num_heads: config.flow_lm.transformer.num_heads,
        max_seq_len: 2048,
        rope_base: config.flow_lm.transformer.max_period,
        rms_norm_eps: 1e-5,
        latent_dim: config.mimi.quantizer.dimension,
        flow_dim: config.flow_lm.flow.dim,
        flow_depth: config.flow_lm.flow.depth,
        insert_bos_before_voice: config.flow_lm.insert_bos_before_voice,
        model_recommended_frames_after_eos: config.model_recommended_frames_after_eos,
    }
}

fn mimi_config_from_pack(config: &PocketTTSPackConfig) -> MimiConfig {
    MimiConfig {
        latent_dim: config.mimi.quantizer.dimension,
        encoder_output_dim: config.mimi.inner_dim.unwrap_or(config.mimi.seanet.dimension),
        mimi_dim: config.mimi.outer_dim.unwrap_or(config.mimi.seanet.dimension),
        sample_rate: config.mimi.sample_rate,
        frame_rate: config.mimi.frame_rate,
        num_transformer_layers: config.mimi.transformer.num_layers,
        transformer_context: config.mimi.transformer.context,
    }
}

/// Complete Pocket TTS Model
pub struct PocketTTSModel {
    flowlm: FlowLM,
    mimi: MimiDecoder,
    mimi_encoder: MimiEncoder,
    tokenizer: PocketTokenizer,
    voice_bank: VoiceBank,
    device: Device,
    config: TTSConfig,
    custom_voice: Option<VoiceEmbedding>,
    /// Pre-loaded noise tensors for correlation testing.
    /// When set, these are used instead of random noise during FlowNet generation.
    /// Each tensor corresponds to one autoregressive step.
    noise_tensors: Option<Vec<Tensor>>,
    speaker_proj: Option<Tensor>,
    pack_config: PocketTTSPackConfig,
    model_info: PocketTTSModelInfo,
}

impl PocketTTSModel {
    /// Load model from directory containing all components
    pub fn load<P: AsRef<Path>>(model_dir: P, device: &Device) -> std::result::Result<Self, PocketTTSError> {
        Self::load_with_variant(model_dir, None::<&str>, device)
    }

    /// Load model from a root directory containing one or more language packs.
    pub fn load_with_variant<P: AsRef<Path>, S: AsRef<str>>(
        model_dir: P,
        variant: Option<S>,
        device: &Device,
    ) -> std::result::Result<Self, PocketTTSError> {
        let resolved_pack = resolve_model_pack(model_dir.as_ref(), variant.as_ref().map(AsRef::as_ref))?;

        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[&resolved_pack.model_path], DType::F32, device)
                .map_err(|e| PocketTTSError::ModelLoadFailed(e.to_string()))?
        };

        let tokenizer = PocketTokenizer::from_file(&resolved_pack.tokenizer_path)?;

        let flowlm_config = flowlm_config_from_pack(&resolved_pack.config);
        let flowlm = FlowLM::new(flowlm_config.clone(), vb.pp("flow_lm"), device)
            .map_err(|e| PocketTTSError::ModelLoadFailed(format!("FlowLM: {}", e)))?;

        let speaker_proj_input_dim = resolved_pack
            .config
            .mimi
            .inner_dim
            .unwrap_or(resolved_pack.config.mimi.seanet.dimension);
        let speaker_proj = vb
            .pp("flow_lm")
            .get((flowlm_config.hidden_size, speaker_proj_input_dim), "speaker_proj_weight")
            .ok()
            .or_else(|| {
                vb.pp("flow_lm")
                    .get(
                        (flowlm_config.hidden_size, resolved_pack.config.mimi.seanet.dimension),
                        "speaker_proj_weight",
                    )
                    .ok()
            });

        let voice_bank = VoiceBank::load_from_dir(&resolved_pack.voices_dir, device, speaker_proj.as_ref())
            .map_err(|e| PocketTTSError::ModelLoadFailed(format!("Failed to load voices: {}", e)))?;

        let mimi_config = mimi_config_from_pack(&resolved_pack.config);
        let mimi = MimiDecoder::new(mimi_config.clone(), vb.pp("mimi"))
            .map_err(|e| PocketTTSError::ModelLoadFailed(format!("Mimi: {}", e)))?;
        let mimi_encoder = MimiEncoder::new(mimi_config, vb.pp("mimi"))
            .map_err(|e| PocketTTSError::ModelLoadFailed(format!("MimiEncoder: {}", e)))?;

        let model_info = resolved_pack.model_info(voice_bank.len(), speaker_proj.is_some());

        Ok(Self {
            flowlm,
            mimi,
            mimi_encoder,
            tokenizer,
            voice_bank,
            device: device.clone(),
            config: TTSConfig::default(),
            custom_voice: None,
            noise_tensors: None,
            speaker_proj,
            pack_config: resolved_pack.config,
            model_info,
        })
    }

    /// Configure synthesis parameters
    pub fn configure(&mut self, config: TTSConfig) -> std::result::Result<(), PocketTTSError> {
        config.validate().map_err(PocketTTSError::InvalidConfig)?;
        if self.custom_voice.is_none() && (config.voice_index as usize) >= self.voice_bank.len() {
            return Err(PocketTTSError::InvalidVoice(config.voice_index));
        }
        self.config = config;
        Ok(())
    }

    /// Set custom voice from reference audio embedding
    pub fn set_custom_voice(&mut self, embedding: VoiceEmbedding) {
        self.custom_voice = Some(embedding);
    }

    /// Load a voice embedding directly from a safetensors embedding file without mutating model state.
    pub fn voice_embedding_from_file(&self, path: &Path) -> std::result::Result<VoiceEmbedding, PocketTTSError> {
        VoiceEmbedding::from_file_with_projection(path, &self.device, self.speaker_proj.as_ref())
            .map_err(|error| PocketTTSError::InferenceFailed(format!("Voice embedding: {}", error)))
    }

    /// Load a custom voice directly from a safetensors embedding file.
    pub fn set_custom_voice_from_file(&mut self, path: &Path) -> std::result::Result<(), PocketTTSError> {
        let embedding = self.voice_embedding_from_file(path)?;
        self.custom_voice = Some(embedding);
        Ok(())
    }

    /// Clear custom voice (use built-in)
    pub fn clear_custom_voice(&mut self) {
        self.custom_voice = None;
    }

    fn prepare_text_prompt(&self, text: &str) -> std::result::Result<String, PocketTTSError> {
        let mut text = text.trim().to_string();
        if text.is_empty() {
            return Err(PocketTTSError::InferenceFailed("Text prompt cannot be empty".into()));
        }

        text = text.replace('\n', " ").replace('\r', " ");
        while text.contains("  ") {
            text = text.replace("  ", " ");
        }

        if self.pack_config.remove_semicolons {
            text = text.replace(';', ",");
        }

        if let Some(first) = text.chars().next() {
            if first.is_lowercase() {
                let first_upper = first.to_uppercase().to_string();
                text.replace_range(..first.len_utf8(), &first_upper);
            }
        }

        if text.chars().last().is_some_and(|c| c.is_alphanumeric()) {
            text.push('.');
        }

        if self.pack_config.pad_with_spaces_for_short_inputs && text.split_whitespace().count() < 5 {
            text = format!("        {text}");
        }

        Ok(text)
    }

    pub fn model_info(&self) -> &PocketTTSModelInfo {
        &self.model_info
    }

    /// Load pre-captured noise tensors from a directory for correlation testing.
    ///
    /// The directory should contain .npy files named like:
    /// `phrase_XX_noise_step_000.npy`, `phrase_XX_noise_step_001.npy`, etc.
    ///
    /// These tensors are used instead of random noise during FlowNet generation,
    /// eliminating RNG differences between Python and Rust for correlation measurement.
    pub fn load_noise_tensors(
        &mut self,
        noise_dir: &Path,
        phrase_id: &str,
    ) -> std::result::Result<usize, PocketTTSError> {
        let mut tensors = Vec::new();
        let mut step = 0;

        loop {
            let npy_path = noise_dir.join(format!("{}_noise_step_{:03}.npy", phrase_id, step));
            if !npy_path.exists() {
                break;
            }

            // Load .npy file
            let data = std::fs::read(&npy_path).map_err(|e| {
                PocketTTSError::ModelLoadFailed(format!("Failed to read noise file {:?}: {}", npy_path, e))
            })?;

            // Parse .npy header to get shape and find data offset
            let tensor = Self::parse_npy_f32(&data, &self.device).map_err(|e| {
                PocketTTSError::ModelLoadFailed(format!("Failed to parse noise file {:?}: {}", npy_path, e))
            })?;

            tensors.push(tensor);
            step += 1;
        }

        let count = tensors.len();
        if count > 0 {
            eprintln!(
                "[PocketTTS] Loaded {} noise tensors from {:?} for {}",
                count, noise_dir, phrase_id
            );
            self.noise_tensors = Some(tensors);
        } else {
            eprintln!(
                "[PocketTTS] WARNING: No noise tensors found for {} in {:?}",
                phrase_id, noise_dir
            );
            self.noise_tensors = None;
        }
        Ok(count)
    }

    /// Clear pre-loaded noise tensors
    pub fn clear_noise_tensors(&mut self) {
        self.noise_tensors = None;
    }

    /// Parse a NumPy .npy file containing float32 data into a Tensor
    fn parse_npy_f32(data: &[u8], device: &Device) -> std::result::Result<Tensor, String> {
        // Validate magic number
        if data.len() < 10 || &data[0..6] != b"\x93NUMPY" {
            return Err("Invalid .npy magic number".to_string());
        }

        let major = data[6];
        let _minor = data[7];

        // Get header length
        let header_len = if major == 1 {
            u16::from_le_bytes([data[8], data[9]]) as usize
        } else if major == 2 {
            u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize
        } else {
            return Err(format!("Unsupported .npy version {}", major));
        };

        let header_start = if major == 1 { 10 } else { 12 };
        let data_start = header_start + header_len;

        // Parse header to extract shape
        let header_str =
            std::str::from_utf8(&data[header_start..data_start]).map_err(|e| format!("Invalid header UTF-8: {}", e))?;

        // Extract shape from header dict, e.g., "'shape': (1, 1, 32)"
        let shape = Self::parse_npy_shape(header_str)?;

        // Read float32 data
        let float_data = &data[data_start..];
        let n_floats = float_data.len() / 4;
        let values: Vec<f32> = (0..n_floats)
            .map(|i| {
                f32::from_le_bytes([
                    float_data[i * 4],
                    float_data[i * 4 + 1],
                    float_data[i * 4 + 2],
                    float_data[i * 4 + 3],
                ])
            })
            .collect();

        Tensor::from_vec(values, shape.as_slice(), device).map_err(|e| format!("Tensor creation failed: {}", e))
    }

    /// Parse shape tuple from .npy header string
    fn parse_npy_shape(header: &str) -> std::result::Result<Vec<usize>, String> {
        // Find 'shape': (...) in the header dict
        let shape_start = header
            .find("'shape':")
            .or_else(|| header.find("\"shape\":"))
            .ok_or("No 'shape' field in .npy header")?;

        let paren_start = header[shape_start..].find('(').ok_or("No '(' in shape")? + shape_start;
        let paren_end = header[paren_start..].find(')').ok_or("No ')' in shape")? + paren_start;

        let shape_str = &header[paren_start + 1..paren_end];
        let dims: Vec<usize> = shape_str
            .split(',')
            .filter_map(|s| {
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    trimmed.parse().ok()
                }
            })
            .collect();

        if dims.is_empty() {
            return Err("Empty shape".to_string());
        }

        Ok(dims)
    }

    /// Set custom voice from reference audio samples
    pub fn set_reference_audio(&mut self, samples: &[f32]) -> std::result::Result<(), PocketTTSError> {
        let voice = self.reference_voice_embedding(samples)?;
        self.set_custom_voice(voice);
        Ok(())
    }

    /// Build a voice embedding from reference audio samples without mutating model state.
    pub fn reference_voice_embedding(&self, samples: &[f32]) -> std::result::Result<VoiceEmbedding, PocketTTSError> {
        if samples.is_empty() {
            return Err(PocketTTSError::InferenceFailed("Reference audio is empty".into()));
        }

        let speaker_proj = self
            .speaker_proj
            .as_ref()
            .ok_or_else(|| PocketTTSError::InferenceFailed("Speaker projection weight not available".into()))?;

        let audio = Tensor::from_vec(samples.to_vec(), (1, 1, samples.len()), &self.device)
            .map_err(|e| PocketTTSError::InferenceFailed(e.to_string()))?;

        let encoded = self
            .mimi_encoder
            .encode_to_latent(&audio)
            .map_err(|e| PocketTTSError::InferenceFailed(e.to_string()))?;

        let latents = encoded
            .transpose(1, 2)
            .map_err(|e| PocketTTSError::InferenceFailed(e.to_string()))?;

        let proj_t = speaker_proj
            .transpose(0, 1)
            .map_err(|e| PocketTTSError::InferenceFailed(e.to_string()))?;

        let seq_len = latents.dim(1).map_err(|e| PocketTTSError::InferenceFailed(e.to_string()))?;
        let input_dim = latents.dim(2).map_err(|e| PocketTTSError::InferenceFailed(e.to_string()))?;
        let output_dim = speaker_proj
            .dim(0)
            .map_err(|e| PocketTTSError::InferenceFailed(e.to_string()))?;
        let expected_input_dim = speaker_proj
            .dim(1)
            .map_err(|e| PocketTTSError::InferenceFailed(e.to_string()))?;
        if input_dim != expected_input_dim {
            return Err(PocketTTSError::InferenceFailed(format!(
                "Reference audio latents have dimension {}, expected {}",
                input_dim, expected_input_dim
            )));
        }
        let latents_2d = latents
            .reshape((seq_len, input_dim))
            .map_err(|e| PocketTTSError::InferenceFailed(e.to_string()))?;
        let projected = latents_2d
            .matmul(&proj_t)
            .map_err(|e| PocketTTSError::InferenceFailed(e.to_string()))?;
        let conditioning = projected
            .reshape((1, seq_len, output_dim))
            .map_err(|e| PocketTTSError::InferenceFailed(e.to_string()))?;
        let conditioning = conditioning
            .squeeze(0)
            .map_err(|e| PocketTTSError::InferenceFailed(e.to_string()))?;

        VoiceEmbedding::from_tensor(conditioning).map_err(|e| PocketTTSError::InferenceFailed(e.to_string()))
    }

    /// Synthesize text to audio using the full sync path.
    ///
    /// Keep this separate from `synthesize_true_streaming`: Reprise relies on
    /// `PocketTTSEngine.synthesize` matching the demo app's Sync button exactly
    /// because the true-streaming path has different audible quality.
    pub fn synthesize(&mut self, text: &str) -> std::result::Result<Vec<f32>, PocketTTSError> {
        eprintln!("[PocketTTS] synthesize called with text len: {}", text.len());

        let prepared_text = self.prepare_text_prompt(text)?;

        // Tokenize text
        let token_ids = self.tokenizer.encode(&prepared_text)?;
        eprintln!("[PocketTTS] tokenized to {} tokens: {:?}", token_ids.len(), token_ids);

        // Create tensor
        let token_tensor = Tensor::from_vec(
            token_ids.iter().map(|&id| id as i64).collect::<Vec<_>>(),
            (1, token_ids.len()),
            &self.device,
        )
        .map_err(|e| PocketTTSError::InferenceFailed(e.to_string()))?;
        eprintln!("[PocketTTS] token tensor shape: {:?}", token_tensor.dims());

        // Get voice embedding
        let voice = if let Some(ref custom) = self.custom_voice {
            Some(custom)
        } else {
            self.voice_bank.get(self.config.voice_index as usize)
        };
        eprintln!("[PocketTTS] voice embedding loaded: {}", voice.is_some());

        // Reset caches for new sequence
        self.flowlm.reset_cache();

        // Generate latents with the configured consistency-step budget.
        let num_flow_steps = self.config.consistency_steps.max(1) as usize;
        eprintln!(
            "[PocketTTS] generating latents with {} flow steps",
            num_flow_steps
        );
        let seed = if self.config.use_fixed_seed {
            Some(self.config.seed as u64)
        } else {
            None
        };
        let noise_ref = self.noise_tensors.as_deref();
        let latents = self
            .flowlm
            .generate_latents(&token_tensor, voice, num_flow_steps, self.config.temperature, seed, noise_ref)
            .map_err(|e| PocketTTSError::InferenceFailed(format!("FlowLM: {}", e)))?;
        eprintln!("[PocketTTS] latents shape: {:?}", latents.dims());

        // DIAGNOSTIC: Log latent statistics to verify FlowLM output quality.
        let latents_flat: Vec<f32> = latents
            .flatten_all()
            .map_err(|e| PocketTTSError::InferenceFailed(e.to_string()))?
            .to_vec1()
            .map_err(|e| PocketTTSError::InferenceFailed(e.to_string()))?;
        let lat_mean = latents_flat.iter().sum::<f32>() / latents_flat.len() as f32;
        let lat_max = latents_flat.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let lat_min = latents_flat.iter().cloned().fold(f32::INFINITY, f32::min);
        let lat_std =
            (latents_flat.iter().map(|x| (x - lat_mean).powi(2)).sum::<f32>() / latents_flat.len() as f32).sqrt();
        eprintln!(
            "[PocketTTS] latent stats: mean={:.4}, std={:.4}, min={:.4}, max={:.4}",
            lat_mean, lat_std, lat_min, lat_max
        );

        // Denormalize latents before passing to Mimi.
        let latents = self
            .flowlm
            .denormalize_latents(&latents)
            .map_err(|e| PocketTTSError::InferenceFailed(format!("Denormalize: {}", e)))?;

        // Decode as one full sequence. The decoder transformer uses non-causal
        // attention, so this sync path must not be replaced by chunked true
        // streaming when audio quality is the priority.
        eprintln!("[PocketTTS] decoding with Mimi (batch transformer, streaming SEANet)...");
        let audio = self
            .mimi
            .forward_streaming(&latents)
            .map_err(|e| PocketTTSError::InferenceFailed(format!("Mimi: {}", e)))?;
        eprintln!("[PocketTTS] audio tensor shape: {:?}", audio.dims());

        // Convert to Vec<f32>
        let audio = audio.squeeze(0).map_err(|e| PocketTTSError::InferenceFailed(e.to_string()))?;
        let audio_vec: Vec<f32> = audio.to_vec1().map_err(|e| PocketTTSError::InferenceFailed(e.to_string()))?;

        // Debug: check amplitude to verify audio has signal.
        let audio_max = audio_vec.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        let audio_mean = audio_vec.iter().map(|s| s.abs()).sum::<f32>() / audio_vec.len() as f32;
        eprintln!("[PocketTTS] final audio samples: {}", audio_vec.len());
        eprintln!("[PocketTTS] audio max amplitude: {:.4} (expect > 0.01)", audio_max);
        eprintln!("[PocketTTS] audio mean amplitude: {:.4}", audio_mean);

        Ok(audio_vec)
    }

    fn decode_streaming_batch(
        mimi: &mut MimiDecoder,
        mimi_state: &mut StreamingMimiState,
        batch: &[Tensor],
        emb_mean: &Tensor,
        emb_std: &Tensor,
    ) -> std::result::Result<Vec<f32>, PocketTTSError> {
        let latents_batch = Tensor::cat(batch, 1).map_err(|e| PocketTTSError::InferenceFailed(e.to_string()))?;
        let denormalized = latents_batch
            .broadcast_mul(emb_std)
            .and_then(|t| t.broadcast_add(emb_mean))
            .map_err(|e| PocketTTSError::InferenceFailed(e.to_string()))?;
        let audio = mimi
            .forward_streaming_stateful(&denormalized, mimi_state)
            .map_err(|e| PocketTTSError::InferenceFailed(e.to_string()))?;

        audio
            .squeeze(0)
            .and_then(|a| a.to_vec1())
            .map_err(|e| PocketTTSError::InferenceFailed(e.to_string()))
    }

    fn queue_streaming_audio<F>(
        pending_audio: &std::cell::RefCell<Option<Vec<f32>>>,
        audio_vec: Vec<f32>,
        chunk_callback: &mut F,
    ) -> bool
    where
        F: FnMut(&[f32], bool) -> bool,
    {
        if audio_vec.is_empty() {
            return true;
        }

        let previous = pending_audio.borrow_mut().replace(audio_vec);
        if let Some(previous) = previous {
            chunk_callback(&previous, false)
        } else {
            true
        }
    }

    /// True streaming synthesis - yields audio as soon as possible (PREFERRED METHOD)
    ///
    /// **This is the PREFERRED method for on-device TTS.** Latency is king - this
    /// method achieves ~200ms Time To First Audio (TTFA), delivering audio to the
    /// user as quickly as possible.
    ///
    /// Unlike `synthesize_streaming` which chunks by tokens, this method:
    /// 1. Tokenizes ALL text upfront
    /// 2. Generates latents one at a time (streaming FlowLM)
    /// 3. Decodes and yields audio in small batches DURING generation
    ///
    /// This achieves minimum TTFA by starting audio output as soon as
    /// the first batch of latents is generated.
    ///
    /// The callback receives:
    /// - `samples`: Audio samples for this chunk
    /// - `is_final`: Whether this is the last chunk
    ///
    /// Returns `false` from the callback to stop early.
    pub fn synthesize_true_streaming<F>(
        &mut self,
        text: &str,
        mut chunk_callback: F,
    ) -> std::result::Result<(), PocketTTSError>
    where
        F: FnMut(&[f32], bool) -> bool,
    {
        use std::cell::RefCell;

        let prepared_text = self.prepare_text_prompt(text)?;

        // Tokenize ALL text upfront (not chunked)
        let token_ids = self.tokenizer.encode(&prepared_text)?;

        // Create tensor for all tokens
        let token_tensor = Tensor::from_vec(
            token_ids.iter().map(|&id| id as i64).collect::<Vec<_>>(),
            (1, token_ids.len()),
            &self.device,
        )
        .map_err(|e| PocketTTSError::InferenceFailed(e.to_string()))?;

        // Get voice embedding
        let voice = if let Some(ref custom) = self.custom_voice {
            Some(custom)
        } else {
            self.voice_bank.get(self.config.voice_index as usize)
        };

        // Pre-extract normalization tensors (to avoid borrowing self.flowlm in callback)
        let emb_mean = self.flowlm.emb_mean().clone();
        let emb_std = self.flowlm.emb_std().clone();

        // Reset caches for new sequence
        self.flowlm.reset_cache();
        self.mimi.reset_decoder_cache();

        let num_flow_steps = self.config.consistency_steps.max(1) as usize;
        let seed = if self.config.use_fixed_seed {
            Some(self.config.seed as u64)
        } else {
            None
        };

        // Decode batch size - how many latents to accumulate before decoding
        // Smaller = lower TTFA, larger = more efficient
        // 4 latents ≈ 320ms of audio, good balance for TTFA
        let decode_batch_size = 4;

        // Initialize persistent Mimi streaming state ONCE before streaming starts.
        // This state MUST persist across ALL decode batches for proper overlap-add.
        // Per Python reference: streaming ConvTranspose1d maintains partial buffers
        // that accumulate overlapping output contributions between frames.
        let mimi_state = self
            .mimi
            .init_streaming_state(1, &self.device)
            .map_err(|e| PocketTTSError::InferenceFailed(e.to_string()))?;
        let mimi_state = RefCell::new(mimi_state);

        // SAFETY: We use raw pointer to access mimi from within the callback.
        // This is safe because:
        // 1. flowlm and mimi are separate fields with no shared state
        // 2. flowlm is borrowed mutably for generate_latents_streaming
        // 3. mimi is accessed mutably in the callback
        // 4. These are non-overlapping borrows of different struct fields
        // Rust's borrow checker can't prove this is safe, but we know it is.
        let mimi_ptr = &mut self.mimi as *mut MimiDecoder;

        // State for the callback
        let current_batch: RefCell<Vec<Tensor>> = RefCell::new(Vec::new());
        let pending_audio_chunk: RefCell<Option<Vec<f32>>> = RefCell::new(None);
        let should_continue = RefCell::new(true);
        let callback_error: RefCell<Option<PocketTTSError>> = RefCell::new(None);

        // NOTE: No crossfade needed - Mimi's streaming ConvTranspose1d state
        // handles overlap-add internally via partial buffers that persist
        // across frames. Adding crossfade would blend DIFFERENT audio content
        // (end of chunk A with start of chunk B) causing artifacts.

        // Generate latents with streaming callback that decodes INLINE
        let result = self.flowlm.generate_latents_streaming(
            &token_tensor,
            voice,
            num_flow_steps,
            self.config.temperature,
            seed,
            None, // noise_tensors: not used in production streaming
            |latent: &Tensor, _step: usize, is_eos: bool| {
                if !*should_continue.borrow() {
                    return LatentStreamControl::Stop;
                }

                // Add latent to current batch
                current_batch.borrow_mut().push(latent.clone());

                // Decode when batch is full or at EOS
                let batch_ready = current_batch.borrow().len() >= decode_batch_size || is_eos;

                if batch_ready && !current_batch.borrow().is_empty() {
                    let batch: Vec<Tensor> = current_batch.borrow_mut().drain(..).collect();

                    let audio_vec = {
                        // SAFETY: Access mimi through raw pointer - see safety comment above
                        let mimi = unsafe { &mut *mimi_ptr };
                        let mut state = mimi_state.borrow_mut();
                        match Self::decode_streaming_batch(mimi, &mut state, &batch, &emb_mean, &emb_std) {
                            Ok(v) => v,
                            Err(e) => {
                                *callback_error.borrow_mut() = Some(e);
                                *should_continue.borrow_mut() = false;
                                return LatentStreamControl::Stop;
                            },
                        }
                    };

                    if !Self::queue_streaming_audio(&pending_audio_chunk, audio_vec, &mut chunk_callback) {
                        *should_continue.borrow_mut() = false;
                        return LatentStreamControl::Stop;
                    }
                }

                // Always continue - let generate_latents_streaming handle EOS termination
                // with proper frames_after_eos logic (generates additional latents after EOS)
                // Returning Stop here would skip those additional latents!
                LatentStreamControl::Continue
            },
        );

        // Check for callback errors
        if let Some(err) = callback_error.into_inner() {
            return Err(err);
        }

        // Handle FlowLM errors
        result.map_err(|e| PocketTTSError::InferenceFailed(format!("FlowLM streaming: {}", e)))?;

        if !*should_continue.borrow() {
            return Ok(());
        }

        let remaining_batch = current_batch.into_inner();
        if !remaining_batch.is_empty() {
            let audio_vec = {
                // SAFETY: Access mimi through raw pointer - see safety comment above
                let mimi = unsafe { &mut *mimi_ptr };
                let mut state = mimi_state.borrow_mut();
                Self::decode_streaming_batch(mimi, &mut state, &remaining_batch, &emb_mean, &emb_std)?
            };

            if !Self::queue_streaming_audio(&pending_audio_chunk, audio_vec, &mut chunk_callback) {
                return Ok(());
            }
        }

        if let Some(final_chunk) = pending_audio_chunk.into_inner() {
            chunk_callback(&final_chunk, true);
        }

        Ok(())
    }

    /// Get sample rate
    pub fn sample_rate(&self) -> u32 {
        self.mimi.sample_rate() as u32
    }

    /// Get parameter count
    pub fn parameter_count(&self) -> u64 {
        117_856_642 // From model manifest
    }

    /// Get model version
    pub fn version(&self) -> &str {
        "2.0.0"
    }

    pub fn loaded_variant(&self) -> &str {
        &self.model_info.variant
    }

    /// Decode raw latents to audio (for reference testing)
    ///
    /// Takes raw f32 latent data (already denormalized) and decodes it through Mimi.
    /// The latents should be [num_frames, 32] f32 values.
    ///
    /// Note: The latents are NOT denormalized here - they should already be
    /// in the denormalized form (matching Python's mimi_decoding_input).
    pub fn decode_latents(
        &mut self,
        latents_f32: &[f32],
        num_frames: usize,
    ) -> std::result::Result<Vec<f32>, PocketTTSError> {
        let latent_dim = self.flowlm.config().latent_dim;
        let expected_len = num_frames * latent_dim;

        if latents_f32.len() != expected_len {
            return Err(PocketTTSError::InferenceFailed(format!(
                "Expected {} floats for {} frames, got {}",
                expected_len,
                num_frames,
                latents_f32.len()
            )));
        }

        // Create tensor [1, num_frames, 32]
        let latents = Tensor::from_vec(latents_f32.to_vec(), (1, num_frames, latent_dim), &self.device)
            .map_err(|e| PocketTTSError::InferenceFailed(e.to_string()))?;

        eprintln!("[PocketTTS] decode_latents: input shape {:?}", latents.dims());

        // Decode with Mimi (batch transformer, streaming SEANet)
        let audio = self
            .mimi
            .forward_streaming(&latents)
            .map_err(|e| PocketTTSError::InferenceFailed(format!("Mimi decode: {}", e)))?;

        // Convert to Vec<f32>
        let audio = audio.squeeze(0).map_err(|e| PocketTTSError::InferenceFailed(e.to_string()))?;
        let audio_vec: Vec<f32> = audio.to_vec1().map_err(|e| PocketTTSError::InferenceFailed(e.to_string()))?;

        eprintln!("[PocketTTS] decode_latents: output {} samples", audio_vec.len());

        Ok(audio_vec)
    }

    /// Synthesize text to audio, also returning raw latents for debugging
    pub fn synthesize_with_latents(
        &mut self,
        text: &str,
    ) -> std::result::Result<(Vec<f32>, Vec<f32>, [usize; 3]), PocketTTSError> {
        eprintln!("[PocketTTS] synthesize_with_latents called with text len: {}", text.len());

        let prepared_text = self.prepare_text_prompt(text)?;

        // Tokenize text
        let token_ids = self.tokenizer.encode(&prepared_text)?;
        eprintln!("[PocketTTS] tokenized to {} tokens: {:?}", token_ids.len(), token_ids);

        // Create tensor
        let token_tensor = Tensor::from_vec(
            token_ids.iter().map(|&id| id as i64).collect::<Vec<_>>(),
            (1, token_ids.len()),
            &self.device,
        )
        .map_err(|e| PocketTTSError::InferenceFailed(e.to_string()))?;

        // Get voice embedding
        let voice = if let Some(ref custom) = self.custom_voice {
            Some(custom)
        } else {
            self.voice_bank.get(self.config.voice_index as usize)
        };

        // Reset caches for new sequence
        self.flowlm.reset_cache();

        // Generate latents with FlowLM + FlowNet
        let num_flow_steps = self.config.consistency_steps.max(1) as usize;
        let seed = if self.config.use_fixed_seed {
            Some(self.config.seed as u64)
        } else {
            None
        };
        let latents = self
            .flowlm
            .generate_latents(&token_tensor, voice, num_flow_steps, self.config.temperature, seed, None)
            .map_err(|e| PocketTTSError::InferenceFailed(format!("FlowLM: {}", e)))?;

        // Get latent shape and data
        let latent_dims = latents.dims();
        let latent_shape = [latent_dims[0], latent_dims[1], latent_dims[2]];
        let latents_flat: Vec<f32> = latents
            .flatten_all()
            .map_err(|e| PocketTTSError::InferenceFailed(e.to_string()))?
            .to_vec1()
            .map_err(|e| PocketTTSError::InferenceFailed(e.to_string()))?;

        eprintln!("[PocketTTS] latents shape: {:?}", latent_shape);

        // Denormalize latents before passing to Mimi
        let latents = self
            .flowlm
            .denormalize_latents(&latents)
            .map_err(|e| PocketTTSError::InferenceFailed(format!("Denormalize: {}", e)))?;

        // Decode to audio using TRUE streaming mode for correct amplitude
        let audio = self
            .mimi
            .forward_true_streaming(&latents)
            .map_err(|e| PocketTTSError::InferenceFailed(format!("Mimi: {}", e)))?;

        // Convert to Vec<f32>
        let audio = audio.squeeze(0).map_err(|e| PocketTTSError::InferenceFailed(e.to_string()))?;
        let audio_vec: Vec<f32> = audio.to_vec1().map_err(|e| PocketTTSError::InferenceFailed(e.to_string()))?;

        Ok((audio_vec, latents_flat, latent_shape))
    }

    /// Synthesize audio and dump Mimi decoder intermediates for diagnostic comparison.
    ///
    /// Same pipeline as `synthesize` but uses `forward_streaming_with_dump` to save
    /// per-block .npy files for the first N frames.
    pub fn synthesize_with_mimi_dump(
        &mut self,
        text: &str,
        dump_dir: &std::path::Path,
        dump_frames: usize,
    ) -> std::result::Result<Vec<f32>, PocketTTSError> {
        eprintln!("[PocketTTS] synthesize_with_mimi_dump");

        let prepared_text = self.prepare_text_prompt(text)?;
        let token_ids = self.tokenizer.encode(&prepared_text)?;
        let token_tensor = Tensor::from_vec(
            token_ids.iter().map(|&id| id as i64).collect::<Vec<_>>(),
            (1, token_ids.len()),
            &self.device,
        )
        .map_err(|e| PocketTTSError::InferenceFailed(e.to_string()))?;

        let voice = if let Some(ref custom) = self.custom_voice {
            Some(custom)
        } else {
            self.voice_bank.get(self.config.voice_index as usize)
        };

        self.flowlm.reset_cache();

        let num_flow_steps = self.config.consistency_steps.max(1) as usize;
        let seed = if self.config.use_fixed_seed {
            Some(self.config.seed as u64)
        } else {
            None
        };
        let noise_ref = self.noise_tensors.as_deref();
        let latents = self
            .flowlm
            .generate_latents(&token_tensor, voice, num_flow_steps, self.config.temperature, seed, noise_ref)
            .map_err(|e| PocketTTSError::InferenceFailed(format!("FlowLM: {}", e)))?;

        // Denormalize
        let latents = self
            .flowlm
            .denormalize_latents(&latents)
            .map_err(|e| PocketTTSError::InferenceFailed(format!("Denormalize: {}", e)))?;

        // Create dump directory
        std::fs::create_dir_all(dump_dir).map_err(|e| PocketTTSError::InferenceFailed(format!("mkdir: {}", e)))?;

        // Decode with dump
        let audio = self
            .mimi
            .forward_streaming_with_dump(&latents, dump_dir, dump_frames)
            .map_err(|e| PocketTTSError::InferenceFailed(format!("Mimi: {}", e)))?;

        let audio = audio.squeeze(0).map_err(|e| PocketTTSError::InferenceFailed(e.to_string()))?;
        let audio_vec: Vec<f32> = audio.to_vec1().map_err(|e| PocketTTSError::InferenceFailed(e.to_string()))?;

        Ok(audio_vec)
    }
}

impl std::fmt::Debug for PocketTTSModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PocketTTSModel")
            .field("version", &self.version())
            .field("parameter_count", &self.parameter_count())
            .field("sample_rate", &self.sample_rate())
            .field("voice_count", &self.voice_bank.len())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::{resolve_model_pack, PocketTTSModel};
    use crate::{audio, voices::VOICE_CATALOG};
    use candle_core::Device;
    use hound::{SampleFormat, WavReader};
    use std::collections::HashSet;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_dir(name: &str) -> PathBuf {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).expect("system time").as_nanos();
        std::env::temp_dir().join(format!("pocket-tts-ios-{name}-{nanos}"))
    }

    fn write_file(path: &Path, contents: &str) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create parent");
        }
        fs::write(path, contents).expect("write file");
    }

    fn write_voice_fixture_dir(dir: &Path) {
        fs::create_dir_all(dir).expect("create voices dir");
        for spec in VOICE_CATALOG {
            write_file(&dir.join(spec.bundled_filename), "voice");
        }
    }

    fn pack_yaml(variant: &str, num_layers: usize) -> String {
        format!(
            r#"
weights_path: hf://kyutai/pocket-tts/languages/{variant}/model.safetensors@main
weights_path_without_voice_cloning: hf://kyutai/pocket-tts-without-voice-cloning/languages/{variant}/model.safetensors@main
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
    num_layers: {num_layers}
  lookup_table:
    dim: 1024
    n_bins: 4000
    tokenizer: sentencepiece
    tokenizer_path: hf://kyutai/pocket-tts-without-voice-cloning/languages/{variant}/tokenizer.model@main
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
"#
        )
    }

    fn load_wav_mono(path: &Path) -> (Vec<f32>, u32) {
        let mut reader = WavReader::open(path).expect("open reference wav");
        let spec = reader.spec();
        let channels = spec.channels.max(1) as usize;

        let interleaved: Vec<f32> = match spec.sample_format {
            SampleFormat::Float => reader
                .samples::<f32>()
                .collect::<Result<Vec<_>, _>>()
                .expect("read float samples"),
            SampleFormat::Int => {
                let scale = if spec.bits_per_sample > 0 {
                    (1_i64 << (spec.bits_per_sample - 1)) as f32
                } else {
                    32_768.0
                };
                reader
                    .samples::<i32>()
                    .map(|sample| sample.map(|value| value as f32 / scale))
                    .collect::<Result<Vec<_>, _>>()
                    .expect("read int samples")
            },
        };

        let samples = if channels == 1 {
            interleaved
        } else {
            interleaved
                .chunks(channels)
                .map(|frame| frame.iter().copied().sum::<f32>() / channels as f32)
                .collect()
        };

        (samples, spec.sample_rate)
    }

    fn smoke_model_root() -> PathBuf {
        PathBuf::from(
            std::env::var("POCKET_TTS_MODEL_ROOT")
                .expect("POCKET_TTS_MODEL_ROOT must point at the pack root for ignored smoke tests"),
        )
    }

    fn smoke_reference_audio_path() -> PathBuf {
        PathBuf::from(
            std::env::var("POCKET_TTS_REFERENCE_AUDIO")
                .expect("POCKET_TTS_REFERENCE_AUDIO must point at a reference WAV for ignored smoke tests"),
        )
    }

    fn smoke_variant(name: &str, default: &str) -> String {
        std::env::var(name).unwrap_or_else(|_| default.to_string())
    }

    fn smoke_text_for_language(language: &str) -> (&'static str, &'static str) {
        match language {
            "french" => (
                "Bonjour. Ceci est un test Pocket TTS.",
                "Bonjour. Cette voix verifie le clonage audio.",
            ),
            "german" => (
                "Hallo. Dies ist ein Pocket TTS Test.",
                "Hallo. Diese Stimme prueft das Audio Cloning.",
            ),
            "italian" => (
                "Ciao. Questo e un test Pocket TTS.",
                "Ciao. Questa voce verifica il cloning audio.",
            ),
            "portuguese" => ("Ola. Este e um teste Pocket TTS.", "Ola. Esta voz valida o cloning por audio."),
            "spanish" => (
                "Hola. Esta es una prueba de Pocket TTS.",
                "Hola. Esta voz valida el clon por audio.",
            ),
            _ => (
                "Hello. This is a Pocket TTS smoke test.",
                "Hello. This voice validates reference audio cloning.",
            ),
        }
    }

    fn run_pack_smoke_test(variant_env: &str, default_variant: &str) {
        let model_root = smoke_model_root();
        let reference_audio_path = smoke_reference_audio_path();
        let variant = smoke_variant(variant_env, default_variant);
        let device = Device::Cpu;
        let mut model = PocketTTSModel::load_with_variant(&model_root, Some(variant.as_str()), &device)
            .expect("load pack for smoke test");

        assert_eq!(model.loaded_variant(), variant);
        assert_eq!(model.model_info().voice_count as usize, VOICE_CATALOG.len());

        let (preset_text, clone_text) = smoke_text_for_language(&model.model_info().language);

        let preset_audio = model.synthesize(preset_text).expect("preset synthesis should succeed");
        assert!(!preset_audio.is_empty(), "preset synthesis should return audio");

        let (samples, sample_rate) = load_wav_mono(&reference_audio_path);
        let samples = if sample_rate != model.sample_rate() {
            audio::resample(&samples, sample_rate, model.sample_rate()).expect("resample reference audio")
        } else {
            samples
        };

        model.set_reference_audio(&samples).expect("reference audio should load");
        let cloned_audio = model.synthesize(clone_text).expect("reference audio synthesis should succeed");
        assert!(!cloned_audio.is_empty(), "reference audio synthesis should return audio");
    }

    #[test]
    fn voice_catalog_uses_unique_upstream_filenames() {
        let unique_filenames: HashSet<_> = VOICE_CATALOG.iter().map(|spec| spec.bundled_filename).collect();
        assert_eq!(unique_filenames.len(), VOICE_CATALOG.len());
    }

    #[test]
    fn resolves_legacy_flat_english_bundle() {
        let root = unique_temp_dir("legacy-pack");
        write_file(&root.join("model.safetensors"), "weights");
        write_file(&root.join("tokenizer.model"), "tokenizer");
        write_voice_fixture_dir(&root.join("voices"));

        let pack = resolve_model_pack(&root, None).expect("resolve legacy bundle");
        assert_eq!(pack.variant, "english");
        assert!(pack.uses_legacy_layout);
        assert_eq!(pack.config.flow_lm.transformer.num_layers, 6);
        assert_eq!(
            fs::read_dir(&pack.voices_dir).expect("read voices dir").count(),
            VOICE_CATALOG.len()
        );

        fs::remove_dir_all(root).ok();
    }

    #[test]
    fn resolves_stable_language_pack_bundle() {
        let root = unique_temp_dir("stable-pack");
        let pack_dir = root.join("german");
        write_file(&pack_dir.join("model.safetensors"), "weights");
        write_file(&pack_dir.join("tokenizer.model"), "tokenizer");
        write_file(&pack_dir.join("config.yaml"), &pack_yaml("german", 6));
        write_voice_fixture_dir(&pack_dir.join("voices"));

        let pack = resolve_model_pack(&root, Some("german")).expect("resolve stable pack");
        assert_eq!(pack.variant, "german");
        assert!(!pack.uses_legacy_layout);
        assert_eq!(pack.config.flow_lm.transformer.num_layers, 6);
        assert_eq!(pack.voices_dir.file_name().and_then(|name| name.to_str()), Some("voices"));
        assert_eq!(
            fs::read_dir(&pack.voices_dir).expect("read voices dir").count(),
            VOICE_CATALOG.len()
        );

        fs::remove_dir_all(root).ok();
    }

    #[test]
    fn resolves_requested_pack_when_root_contains_legacy_embeddings_dir() {
        let root = unique_temp_dir("root-with-legacy-embeddings");
        fs::create_dir_all(root.join("embeddings")).expect("create legacy embeddings dir");
        let pack_dir = root.join("english");
        write_file(&pack_dir.join("model.safetensors"), "weights");
        write_file(&pack_dir.join("tokenizer.model"), "tokenizer");
        write_file(&pack_dir.join("config.yaml"), &pack_yaml("english", 6));
        write_voice_fixture_dir(&pack_dir.join("voices"));

        let pack = resolve_model_pack(&root, Some("english")).expect("resolve requested pack");
        assert_eq!(pack.variant, "english");
        assert!(!pack.uses_legacy_layout);
        assert_eq!(pack.model_path, pack_dir.join("model.safetensors"));

        fs::remove_dir_all(root).ok();
    }

    #[test]
    fn resolves_preview_language_pack_bundle() {
        let root = unique_temp_dir("preview-pack");
        let pack_dir = root.join("spanish_24l");
        write_file(&pack_dir.join("model.safetensors"), "weights");
        write_file(&pack_dir.join("tokenizer.model"), "tokenizer");
        write_file(&pack_dir.join("config.yaml"), &pack_yaml("spanish_24l", 24));
        write_voice_fixture_dir(&pack_dir.join("voices"));

        let pack = resolve_model_pack(&root, Some("spanish_24l")).expect("resolve preview pack");
        assert_eq!(pack.variant, "spanish_24l");
        assert_eq!(pack.config.flow_lm.transformer.num_layers, 24);
        assert!(pack.variant_info.is_preview);
        assert_eq!(
            fs::read_dir(&pack.voices_dir).expect("read voices dir").count(),
            VOICE_CATALOG.len()
        );

        fs::remove_dir_all(root).ok();
    }

    #[test]
    #[ignore = "requires downloaded cloning-enabled stable pack plus POCKET_TTS_MODEL_ROOT and POCKET_TTS_REFERENCE_AUDIO"]
    fn synthesizes_stable_pack_with_preset_and_reference_voice() {
        run_pack_smoke_test("POCKET_TTS_STABLE_VARIANT", "english");
    }

    #[test]
    #[ignore = "requires downloaded cloning-enabled preview pack plus POCKET_TTS_MODEL_ROOT and POCKET_TTS_REFERENCE_AUDIO"]
    fn synthesizes_preview_pack_with_preset_and_reference_voice() {
        run_pack_smoke_test("POCKET_TTS_PREVIEW_VARIANT", "spanish_24l");
    }
}
