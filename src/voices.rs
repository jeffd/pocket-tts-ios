//! Built-in PocketTTS voice catalog.
//!
//! This is the single source of truth for shipped voice metadata, bundled
//! filenames, and stable indices across Rust, Swift, tests, and downstream apps.

use crate::config::PocketVoiceInfo;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PocketVoiceSpec {
    pub index: u32,
    pub slug: &'static str,
    pub display_name: &'static str,
    pub gender: &'static str,
    pub style: &'static str,
    pub description: &'static str,
    pub bundled_filename: &'static str,
}

impl PocketVoiceSpec {
    pub fn public_info(self) -> PocketVoiceInfo {
        PocketVoiceInfo {
            index: self.index,
            slug: self.slug.into(),
            name: self.display_name.into(),
            gender: self.gender.into(),
            style: self.style.into(),
            description: self.description.into(),
        }
    }
}

pub const VOICE_CATALOG: [PocketVoiceSpec; 12] = [
    PocketVoiceSpec {
        index: 0,
        slug: "alba",
        display_name: "Alba",
        gender: "male",
        style: "reading",
        description: "Clear male reading voice",
        bundled_filename: "alba.safetensors",
    },
    PocketVoiceSpec {
        index: 1,
        slug: "marius",
        display_name: "Marius",
        gender: "male",
        style: "legacy",
        description: "Warm male legacy voice",
        bundled_filename: "marius.safetensors",
    },
    PocketVoiceSpec {
        index: 2,
        slug: "javert",
        display_name: "Javert",
        gender: "male",
        style: "legacy",
        description: "Authoritative male legacy voice",
        bundled_filename: "javert.safetensors",
    },
    PocketVoiceSpec {
        index: 3,
        slug: "jean",
        display_name: "Jean",
        gender: "male",
        style: "conversation",
        description: "Gentle male conversation voice",
        bundled_filename: "jean.safetensors",
    },
    PocketVoiceSpec {
        index: 4,
        slug: "fantine",
        display_name: "Fantine",
        gender: "female",
        style: "reading",
        description: "Soft female reading voice",
        bundled_filename: "fantine.safetensors",
    },
    PocketVoiceSpec {
        index: 5,
        slug: "cosette",
        display_name: "Cosette",
        gender: "female",
        style: "legacy",
        description: "Young female legacy voice",
        bundled_filename: "cosette.safetensors",
    },
    PocketVoiceSpec {
        index: 6,
        slug: "eponine",
        display_name: "Eponine",
        gender: "female",
        style: "reading",
        description: "Expressive female reading voice",
        bundled_filename: "eponine.safetensors",
    },
    PocketVoiceSpec {
        index: 7,
        slug: "azelma",
        display_name: "Azelma",
        gender: "female",
        style: "reading",
        description: "Bright female reading voice",
        bundled_filename: "azelma.safetensors",
    },
    PocketVoiceSpec {
        index: 8,
        slug: "bill_boerst",
        display_name: "Bill Boerst",
        gender: "male",
        style: "reading",
        description: "Measured male reading voice",
        bundled_filename: "bill_boerst.safetensors",
    },
    PocketVoiceSpec {
        index: 9,
        slug: "caro_davy",
        display_name: "Caro Davy",
        gender: "female",
        style: "reading",
        description: "Warm female reading voice",
        bundled_filename: "caro_davy.safetensors",
    },
    PocketVoiceSpec {
        index: 10,
        slug: "peter_yearsley",
        display_name: "Peter Yearsley",
        gender: "male",
        style: "reading",
        description: "Steady male reading voice",
        bundled_filename: "peter_yearsley.safetensors",
    },
    PocketVoiceSpec {
        index: 11,
        slug: "stuart_bell",
        display_name: "Stuart Bell",
        gender: "male",
        style: "reading",
        description: "Calm male reading voice",
        bundled_filename: "stuart_bell.safetensors",
    },
];

pub fn available_voice_infos() -> Vec<PocketVoiceInfo> {
    VOICE_CATALOG.iter().copied().map(PocketVoiceSpec::public_info).collect()
}

pub fn max_voice_index() -> u32 {
    VOICE_CATALOG.len() as u32 - 1
}
