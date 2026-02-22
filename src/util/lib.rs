pub mod inference;
pub mod quantize;

use ndarray::Array2;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantConfig {
    /// Number of bits for quantization (typically 8)
    pub bits: u8,
    /// Use symmetric quantization (centered at zero)
    pub symmetric: bool,
    /// Per-channel quantization (one scale per output channel)
    pub per_channel: bool,
}

impl Default for QuantConfig {
    fn default() -> Self {
        Self {
            bits: 8,
            symmetric: true,
            per_channel: false,
        }
    }
}

/// A quantized tensor with INT8 values and scaling information
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantizedTensor {
    /// Quantized weights as INT8
    pub data: Array2<i8>,
    /// Scale factors (one per tensor or per channel)
    pub scales: Vec<f32>,
    /// Zero points for asymmetric quantization (0 for symmetric)
    pub zero_points: Vec<i8>,
    /// Whether this uses per-channel quantization
    pub per_channel: bool,
}

impl QuantizedTensor {
    /// Get the number of output channels (rows)
    pub fn num_channels(&self) -> usize {
        self.data.nrows()
    }

    /// Get the shape of the quantized tensor
    pub fn shape(&self) -> (usize, usize) {
        (self.data.nrows(), self.data.ncols())
    }
}

/// Statistics about quantization results
#[derive(Debug)]
pub struct QuantizationStats {
    pub original_size_bytes: usize,
    pub quantized_size_bytes: usize,
    pub compression_ratio: f32,
    pub max_error: f32,
    pub mean_error: f32,
}

impl QuantizationStats {
    pub fn print(&self) {
        println!("Quantization Statistics:");
        println!("  Original size:     {} bytes", self.original_size_bytes);
        println!("  Quantized size:    {} bytes", self.quantized_size_bytes);
        println!("  Compression ratio: {:.2}x", self.compression_ratio);
        println!("  Max error:         {:.6}", self.max_error);
        println!("  Mean error:        {:.6}", self.mean_error);
    }
}
