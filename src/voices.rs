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

pub const VOICE_CATALOG: [PocketVoiceSpec; 21] = [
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
        slug: "anna",
        display_name: "Anna",
        gender: "female",
        style: "reading",
        description: "Clear female reading voice",
        bundled_filename: "anna.safetensors",
    },
    PocketVoiceSpec {
        index: 2,
        slug: "azelma",
        display_name: "Azelma",
        gender: "female",
        style: "reading",
        description: "Bright female reading voice",
        bundled_filename: "azelma.safetensors",
    },
    PocketVoiceSpec {
        index: 3,
        slug: "bill_boerst",
        display_name: "Bill Boerst",
        gender: "male",
        style: "reading",
        description: "Measured male reading voice",
        bundled_filename: "bill_boerst.safetensors",
    },
    PocketVoiceSpec {
        index: 4,
        slug: "caro_davy",
        display_name: "Caro Davy",
        gender: "female",
        style: "reading",
        description: "Warm female reading voice",
        bundled_filename: "caro_davy.safetensors",
    },
    PocketVoiceSpec {
        index: 5,
        slug: "charles",
        display_name: "Charles",
        gender: "male",
        style: "reading",
        description: "Balanced male reading voice",
        bundled_filename: "charles.safetensors",
    },
    PocketVoiceSpec {
        index: 6,
        slug: "cosette",
        display_name: "Cosette",
        gender: "female",
        style: "reading",
        description: "Young female reading voice",
        bundled_filename: "cosette.safetensors",
    },
    PocketVoiceSpec {
        index: 7,
        slug: "eponine",
        display_name: "Eponine",
        gender: "female",
        style: "reading",
        description: "Expressive female reading voice",
        bundled_filename: "eponine.safetensors",
    },
    PocketVoiceSpec {
        index: 8,
        slug: "eve",
        display_name: "Eve",
        gender: "female",
        style: "reading",
        description: "Light female reading voice",
        bundled_filename: "eve.safetensors",
    },
    PocketVoiceSpec {
        index: 9,
        slug: "fantine",
        display_name: "Fantine",
        gender: "female",
        style: "reading",
        description: "Soft female reading voice",
        bundled_filename: "fantine.safetensors",
    },
    PocketVoiceSpec {
        index: 10,
        slug: "george",
        display_name: "George",
        gender: "male",
        style: "reading",
        description: "Measured male reading voice",
        bundled_filename: "george.safetensors",
    },
    PocketVoiceSpec {
        index: 11,
        slug: "jane",
        display_name: "Jane",
        gender: "female",
        style: "reading",
        description: "Gentle female reading voice",
        bundled_filename: "jane.safetensors",
    },
    PocketVoiceSpec {
        index: 12,
        slug: "javert",
        display_name: "Javert",
        gender: "male",
        style: "reading",
        description: "Authoritative male reading voice",
        bundled_filename: "javert.safetensors",
    },
    PocketVoiceSpec {
        index: 13,
        slug: "jean",
        display_name: "Jean",
        gender: "male",
        style: "reading",
        description: "Gentle male reading voice",
        bundled_filename: "jean.safetensors",
    },
    PocketVoiceSpec {
        index: 14,
        slug: "marius",
        display_name: "Marius",
        gender: "male",
        style: "reading",
        description: "Warm male reading voice",
        bundled_filename: "marius.safetensors",
    },
    PocketVoiceSpec {
        index: 15,
        slug: "mary",
        display_name: "Mary",
        gender: "female",
        style: "reading",
        description: "Steady female reading voice",
        bundled_filename: "mary.safetensors",
    },
    PocketVoiceSpec {
        index: 16,
        slug: "michael",
        display_name: "Michael",
        gender: "male",
        style: "reading",
        description: "Grounded male reading voice",
        bundled_filename: "michael.safetensors",
    },
    PocketVoiceSpec {
        index: 17,
        slug: "paul",
        display_name: "Paul",
        gender: "male",
        style: "reading",
        description: "Smooth male reading voice",
        bundled_filename: "paul.safetensors",
    },
    PocketVoiceSpec {
        index: 18,
        slug: "peter_yearsley",
        display_name: "Peter Yearsley",
        gender: "male",
        style: "reading",
        description: "Steady male reading voice",
        bundled_filename: "peter_yearsley.safetensors",
    },
    PocketVoiceSpec {
        index: 19,
        slug: "stuart_bell",
        display_name: "Stuart Bell",
        gender: "male",
        style: "reading",
        description: "Calm male reading voice",
        bundled_filename: "stuart_bell.safetensors",
    },
    PocketVoiceSpec {
        index: 20,
        slug: "vera",
        display_name: "Vera",
        gender: "female",
        style: "reading",
        description: "Bright female reading voice",
        bundled_filename: "vera.safetensors",
    },
];

pub fn available_voice_infos() -> Vec<PocketVoiceInfo> {
    VOICE_CATALOG.iter().copied().map(PocketVoiceSpec::public_info).collect()
}

pub fn max_voice_index() -> u32 {
    VOICE_CATALOG.len() as u32 - 1
}
