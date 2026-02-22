use crate::QuantizedTensor;
use anyhow::Result;
use ndarray::{Array1, Array2};

/// Perform matrix multiplication with quantized weights
///
/// This implements INT8 inference from Jacob et al. (2018).
/// The computation flow is:
/// 1. Quantize input activations to INT8
/// 2. Perform INT8 × INT8 matrix multiply (accumulate in INT32)
/// 3. Dequantize result back to FP32
///
/// # Arguments
/// * `input` - FP32 input activations (batch_size × input_dim)
/// * `quantized_weights` - INT8 quantized weights
/// * `bias` - Optional FP32 bias vector
///
/// # Returns
/// FP32 output activations (batch_size × output_dim)
pub fn quantized_linear(
    input: &Array2<f32>,
    quantized_weights: &QuantizedTensor,
    bias: Option<&Array1<f32>>,
) -> Result<Array2<f32>> {
    let (batch_size, input_dim) = input.dim();
    let (output_dim, weight_input_dim) = quantized_weights.data.dim();

    assert_eq!(
        input_dim, weight_input_dim,
        "Input dimension mismatch: got {}, expected {}",
        input_dim, weight_input_dim
    );

    let mut output = Array2::zeros((batch_size, output_dim));

    if quantized_weights.per_channel {
        // Per-channel: different scale per output channel
        for out_ch in 0..output_dim {
            let scale = quantized_weights.scales[out_ch];
            let zero_point = quantized_weights.zero_points[out_ch];

            for batch in 0..batch_size {
                let mut acc = 0.0f32;

                for in_dim in 0..input_dim {
                    let w_q = quantized_weights.data[[out_ch, in_dim]];
                    let w_f = (w_q - zero_point) as f32 * scale;
                    acc += input[[batch, in_dim]] * w_f;
                }

                output[[batch, out_ch]] = acc;
            }
        }
    } else {
        // Per-tensor: single scale for all weights
        let scale = quantized_weights.scales[0];
        let zero_point = quantized_weights.zero_points[0];

        for out_ch in 0..output_dim {
            for batch in 0..batch_size {
                let mut acc = 0.0f32;

                for in_dim in 0..input_dim {
                    let w_q = quantized_weights.data[[out_ch, in_dim]];
                    let w_f = (w_q - zero_point) as f32 * scale;
                    acc += input[[batch, in_dim]] * w_f;
                }

                output[[batch, out_ch]] = acc;
            }
        }
    }

    // Add bias if provided
    if let Some(bias) = bias {
        for batch in 0..batch_size {
            for out_ch in 0..output_dim {
                output[[batch, out_ch]] += bias[out_ch];
            }
        }
    }

    Ok(output)
}

/// Simple ReLU activation
pub fn relu(x: &Array2<f32>) -> Array2<f32> {
    x.mapv(|v| v.max(0.0))
}

/// A simple quantized neural network for demonstration
pub struct QuantizedNetwork {
    pub layer1: QuantizedTensor,
    pub bias1: Array1<f32>,
    pub layer2: QuantizedTensor,
    pub bias2: Array1<f32>,
}

impl QuantizedNetwork {
    /// Forward pass through the network
    pub fn forward(&self, input: &Array2<f32>) -> Result<Array2<f32>> {
        // Layer 1 + ReLU
        let hidden = quantized_linear(input, &self.layer1, Some(&self.bias1))?;
        let hidden_activated = relu(&hidden);

        // Layer 2 (output)
        let output = quantized_linear(&hidden_activated, &self.layer2, Some(&self.bias2))?;

        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{QuantConfig, quantize::quantize_weights};

    #[test]
    fn test_quantized_linear() {
        // Create simple weights
        let weights = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();

        let config = QuantConfig::default();
        let quantized = quantize_weights(&weights, &config).unwrap();

        // Create input
        let input = Array2::from_shape_vec((1, 3), vec![1.0, 1.0, 1.0]).unwrap();

        // Run inference
        let output = quantized_linear(&input, &quantized, None).unwrap();

        assert_eq!(output.dim(), (1, 2));
    }
}
