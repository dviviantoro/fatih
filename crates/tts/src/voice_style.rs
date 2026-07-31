use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use ndarray::Array3;
use serde::Deserialize;

use crate::TtsError;

#[derive(Debug, Deserialize)]
struct VoiceStyleData {
    style_ttl: StyleComponent,
    style_dp: StyleComponent,
}

#[derive(Debug, Deserialize)]
struct StyleComponent {
    data: Vec<Vec<Vec<f32>>>,
    dims: Vec<usize>,
}

/// A loaded voice style's two style tensors, batch size 1.
pub struct Style {
    pub ttl: Array3<f32>,
    pub dp: Array3<f32>,
}

fn flatten_component(component: &StyleComponent) -> Vec<f32> {
    let mut flat = Vec::with_capacity(component.dims.iter().product());
    for batch in &component.data {
        for row in batch {
            flat.extend_from_slice(row);
        }
    }
    flat
}

pub fn load_voice_style(path: &Path) -> Result<Style, TtsError> {
    let file = File::open(path).map_err(|e| TtsError::VoiceStyleLoad(e.to_string()))?;
    let reader = BufReader::new(file);
    let data: VoiceStyleData =
        serde_json::from_reader(reader).map_err(|e| TtsError::VoiceStyleLoad(e.to_string()))?;

    let ttl_dims = &data.style_ttl.dims;
    let dp_dims = &data.style_dp.dims;

    let ttl_flat = flatten_component(&data.style_ttl);
    let dp_flat = flatten_component(&data.style_dp);

    let ttl = Array3::from_shape_vec((1, ttl_dims[1], ttl_dims[2]), ttl_flat)
        .map_err(|e| TtsError::VoiceStyleLoad(e.to_string()))?;
    let dp = Array3::from_shape_vec((1, dp_dims[1], dp_dims[2]), dp_flat)
        .map_err(|e| TtsError::VoiceStyleLoad(e.to_string()))?;

    Ok(Style { ttl, dp })
}
