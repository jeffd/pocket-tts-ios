//! Embedding modules for text and voice
//!
//! Portions of this file derived from:
//! https://github.com/babybirdprd/pocket-tts
//! Licensed under MIT

use candle_core::{DType, Device, Result, Tensor};
use candle_nn::{Embedding, Module, VarBuilder};

use crate::voices::VOICE_CATALOG;

/// Text token embeddings
#[derive(Debug)]
pub struct TextEmbedding {
    embedding: Embedding,
    hidden_size: usize,
}

impl TextEmbedding {
    pub fn new(vocab_size: usize, hidden_size: usize, vb: VarBuilder) -> Result<Self> {
        let embedding = candle_nn::embedding(vocab_size, hidden_size, vb)?;
        Ok(Self { embedding, hidden_size })
    }

    pub fn forward(&self, token_ids: &Tensor) -> Result<Tensor> {
        let result = self.embedding.forward(token_ids)?;

        // Debug: print first few embedding values
        if let Ok(flat) = result.flatten_all() {
            if let Ok(vals) = flat.to_vec1::<f32>() {
                let first8: Vec<f32> = vals.iter().take(8).cloned().collect();
                let mean: f32 = vals.iter().sum::<f32>() / vals.len() as f32;
                let std: f32 = (vals.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / vals.len() as f32).sqrt();
                eprintln!("[TextEmbed] first 8: {:?}", first8);
                eprintln!("[TextEmbed] mean: {:.6}, std: {:.4}", mean, std);
            }
        }

        Ok(result)
    }

    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }
}

/// Voice embedding (speaker identity)
#[derive(Debug, Clone)]
pub struct VoiceEmbedding {
    embedding: Option<Tensor>,
    cached_kv: Option<Vec<(Tensor, Tensor)>>,
    voice_dim: usize,
}

impl VoiceEmbedding {
    /// Load voice embedding from safetensors file
    pub fn from_file(path: &std::path::Path, device: &Device) -> Result<Self> {
        let data = std::fs::read(path)?;
        Self::from_bytes(&data, device)
    }

    /// Load voice embedding from safetensors file with optional speaker projection
    pub fn from_file_with_projection(
        path: &std::path::Path,
        device: &Device,
        speaker_proj: Option<&Tensor>,
    ) -> Result<Self> {
        let data = std::fs::read(path)?;
        Self::from_bytes_with_projection(&data, device, speaker_proj)
    }

    /// Load voice embedding from bytes
    pub fn from_bytes(data: &[u8], device: &Device) -> Result<Self> {
        Self::from_bytes_with_projection(data, device, None)
    }

    /// Load voice embedding from bytes with optional speaker projection
    pub fn from_bytes_with_projection(data: &[u8], device: &Device, speaker_proj: Option<&Tensor>) -> Result<Self> {
        let tensors = safetensors::SafeTensors::deserialize(data)?;

        // Find the embedding tensor (Kyutai uses "audio_prompt")
        let embedding_data = tensors
            .tensor("audio_prompt")
            .or_else(|_| tensors.tensor("embedding"))
            .or_else(|_| tensors.tensor("voice"))
            .or_else(|_| tensors.tensor("speaker"));

        if let Ok(embedding_data) = embedding_data {
            let shape = embedding_data.shape();
            // Kyutai voice embeddings are [1, seq_len, dim] where dim is typically 1024
            let voice_dim = shape.last().copied().unwrap_or(1024);

            let candle_dtype = convert_safetensors_dtype(embedding_data.dtype())?;
            let embedding = Tensor::from_raw_buffer(embedding_data.data(), candle_dtype, shape, device)?;

            // Squeeze out batch dimension if present: [1, seq, dim] -> [seq, dim]
            let embedding = if shape.len() == 3 && shape[0] == 1 {
                embedding.squeeze(0)?
            } else {
                embedding
            };

            return Ok(Self {
                embedding: Some(embedding),
                cached_kv: None,
                voice_dim,
            });
        }

        if let Some((cached_kv, voice_dim)) = Self::cached_transformer_state(&tensors, device)? {
            return Ok(Self {
                embedding: None,
                cached_kv: Some(cached_kv),
                voice_dim,
            });
        }

        // Fallback for speaker_wavs (Mimi latents) with speaker projection
        let speaker_wavs = tensors
            .tensor("speaker_wavs")
            .map_err(|e| candle_core::Error::Msg(format!("Voice embedding not found: {}", e)))?;
        let speaker_proj = speaker_proj
            .ok_or_else(|| candle_core::Error::Msg("Speaker projection weight not available".to_string()))?;

        let shape = speaker_wavs.shape();
        let candle_dtype = convert_safetensors_dtype(speaker_wavs.dtype())?;
        let mut embedding = Tensor::from_raw_buffer(speaker_wavs.data(), candle_dtype, shape, device)?;

        // Expect [1, seq, input_dim] or [1, input_dim, seq]
        if shape.len() == 3 && shape[0] == 1 {
            embedding = embedding.squeeze(0)?;
        }

        let dims = embedding.dims();
        if dims.len() != 2 {
            return Err(candle_core::Error::Msg(format!("Unexpected speaker_wavs shape: {:?}", dims)));
        }

        let proj_dims = speaker_proj.dims();
        if proj_dims.len() != 2 {
            return Err(candle_core::Error::Msg(format!(
                "Unexpected speaker projection shape: {:?}",
                proj_dims
            )));
        }
        let input_dim = proj_dims[1];

        if dims[0] == input_dim && dims[1] != input_dim {
            embedding = embedding.transpose(0, 1)?;
        }
        if embedding.dims().get(1).copied() != Some(input_dim) {
            return Err(candle_core::Error::Msg(format!(
                "speaker_wavs shape {:?} does not match speaker projection input {}",
                embedding.dims(),
                input_dim
            )));
        }

        let proj_t = speaker_proj.transpose(0, 1)?;
        let embedding = embedding.matmul(&proj_t)?;
        let voice_dim = embedding.dims().last().copied().unwrap_or(1024);

        Ok(Self {
            embedding: Some(embedding),
            cached_kv: None,
            voice_dim,
        })
    }

    fn cached_transformer_state(
        tensors: &safetensors::SafeTensors,
        device: &Device,
    ) -> Result<Option<(Vec<(Tensor, Tensor)>, usize)>> {
        let mut cached_kv = Vec::new();
        let mut layer = 0;
        let mut voice_dim = 0;

        loop {
            let key = format!("transformer.layers.{layer}.self_attn/cache");
            let cache_data = match tensors.tensor(&key) {
                Ok(cache_data) => cache_data,
                Err(_) if layer == 0 => return Ok(None),
                Err(_) => break,
            };

            let shape = cache_data.shape();
            if shape.len() != 5 || shape[0] != 2 {
                return Err(candle_core::Error::Msg(format!(
                    "Unexpected cached voice state shape for {key}: {:?}",
                    shape
                )));
            }
            voice_dim = shape[3] * shape[4];

            let candle_dtype = convert_safetensors_dtype(cache_data.dtype())?;
            let cache = Tensor::from_raw_buffer(cache_data.data(), candle_dtype, shape, device)?;
            let k = cache.narrow(0, 0, 1)?.squeeze(0)?.transpose(1, 2)?;
            let v = cache.narrow(0, 1, 1)?.squeeze(0)?.transpose(1, 2)?;
            cached_kv.push((k, v));
            layer += 1;
        }

        Ok(Some((cached_kv, voice_dim)))
    }

    /// Create voice embedding from raw tensor
    /// Expects shape [seq, dim] or [dim]
    pub fn from_tensor(embedding: Tensor) -> Result<Self> {
        let voice_dim = embedding.dim(candle_core::D::Minus1)?;
        // Ensure embedding is at least 2D: [seq, dim]
        let embedding = if embedding.dims().len() == 1 {
            embedding.unsqueeze(0)? // [dim] -> [1, dim]
        } else {
            embedding
        };
        Ok(Self {
            embedding: Some(embedding),
            cached_kv: None,
            voice_dim,
        })
    }

    /// Get the embedding tensor
    pub fn embedding(&self) -> &Tensor {
        self.embedding
            .as_ref()
            .expect("cached voice state does not contain a prompt embedding")
    }

    /// Get cached transformer KV state for v2 voice exports.
    pub fn cached_kv(&self) -> Option<&[(Tensor, Tensor)]> {
        self.cached_kv.as_deref()
    }

    /// Get voice dimension
    pub fn voice_dim(&self) -> usize {
        self.voice_dim
    }

    /// Expand embedding to match batch size and text sequence length
    /// The voice embedding is [prompt_seq, dim], we mean-pool it and expand to [batch, text_seq, dim]
    /// This allows the voice embedding to condition all positions in the text sequence
    pub fn expand_to_seq(&self, batch_size: usize, seq_len: usize) -> Result<Tensor> {
        let embedding = self
            .embedding
            .as_ref()
            .ok_or_else(|| candle_core::Error::Msg("Cached voice state cannot expand as prompt embedding".into()))?;
        // Mean-pool across the prompt sequence dimension: [prompt_seq, dim] -> [dim]
        let pooled = embedding.mean(0)?;

        // Add batch and sequence dimensions: [dim] -> [1, 1, dim]
        let expanded = pooled.unsqueeze(0)?.unsqueeze(0)?;

        // Expand to [batch, seq_len, dim] to match text embeddings
        expanded.expand(&[batch_size, seq_len, self.voice_dim])
    }

    /// Get the prompt sequence length (number of audio prompt frames)
    pub fn prompt_seq_len(&self) -> Result<usize> {
        self.embedding
            .as_ref()
            .ok_or_else(|| candle_core::Error::Msg("Cached voice state does not have prompt length".into()))?
            .dim(0)
    }
}

/// Voice embedding bank (all built-in voices)
#[derive(Debug)]
pub struct VoiceBank {
    voices: Vec<VoiceEmbedding>,
    voice_dim: usize,
}

impl VoiceBank {
    pub fn new(voice_dim: usize) -> Self {
        Self {
            voices: Vec::with_capacity(VOICE_CATALOG.len()),
            voice_dim,
        }
    }

    /// Load all voices from a directory
    pub fn load_from_dir(dir: &std::path::Path, device: &Device, speaker_proj: Option<&Tensor>) -> Result<Self> {
        let mut voices = Vec::with_capacity(VOICE_CATALOG.len());
        let mut voice_dim = 512; // Default

        for spec in VOICE_CATALOG {
            let path = dir.join(spec.bundled_filename);
            if !path.exists() {
                return Err(candle_core::Error::Msg(format!(
                    "Missing bundled voice file for {}: {}",
                    spec.slug,
                    path.display()
                )));
            }

            let voice = VoiceEmbedding::from_file_with_projection(&path, device, speaker_proj)?;
            voice_dim = voice.voice_dim();
            voices.push(voice);
        }

        Ok(Self { voices, voice_dim })
    }

    /// Get voice by index
    pub fn get(&self, index: usize) -> Option<&VoiceEmbedding> {
        self.voices.get(index)
    }

    /// Number of loaded voices
    pub fn len(&self) -> usize {
        self.voices.len()
    }

    pub fn is_empty(&self) -> bool {
        self.voices.is_empty()
    }

    pub fn voice_dim(&self) -> usize {
        self.voice_dim
    }
}

/// Convert safetensors dtype to candle dtype
fn convert_safetensors_dtype(dtype: safetensors::Dtype) -> Result<DType> {
    match dtype {
        safetensors::Dtype::F32 => Ok(DType::F32),
        safetensors::Dtype::F16 => Ok(DType::F16),
        safetensors::Dtype::BF16 => Ok(DType::BF16),
        safetensors::Dtype::I64 => Ok(DType::I64),
        safetensors::Dtype::U32 => Ok(DType::U32),
        safetensors::Dtype::U8 => Ok(DType::U8),
        _ => Err(candle_core::Error::Msg(format!("Unsupported dtype: {:?}", dtype))),
    }
}
