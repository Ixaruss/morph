use crate::{QuantConfig, QuantizationStats, QuantizedTensor};
use anyhow::{Context, Result};
use ndarray::{Array1, Array2, Axis, s};

/// Post-Training Quantization: Quantize a weight tensor to INT8
///
/// This implements symmetric linear quantization from Jacob et al. (2018):
/// "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference"
///
/// # Arguments
/// * `weights` - FP32 weight matrix (output_channels × input_channels)
/// * `config` - Quantization configuration
///
/// # Returns
/// Quantized tensor with INT8 weights and scale factors
pub fn quantize_weights(weights: &Array2<f32>, config: &QuantConfig) -> Result<QuantizedTensor> {
    let (num_channels, input_dim) = weights.dim();

    // Calculate quantization range based on bits
    let qmin = -(2_i32.pow(config.bits as u32 - 1)) as f32;
    let qmax = (2_i32.pow(config.bits as u32 - 1) - 1) as f32;

    let (scales, zero_points, quantized_data) = if config.per_channel {
        quantize_per_channel(weights, qmin, qmax, config.symmetric)?
    } else {
        quantize_per_tensor(weights, qmin, qmax, config.symmetric)?
    };

    Ok(QuantizedTensor {
        data: quantized_data,
        scales,
        zero_points,
        per_channel: config.per_channel,
    })
}

/// Per-tensor quantization: One scale for entire tensor
fn quantize_per_tensor(
    weights: &Array2<f32>,
    qmin: f32,
    qmax: f32,
    symmetric: bool,
) -> Result<(Vec<f32>, Vec<i8>, Array2<i8>)> {
    let (rows, cols) = weights.dim();

    // Find min and max values
    let min_val = weights.iter().cloned().fold(f32::INFINITY, f32::min);
    let max_val = weights.iter().cloned().fold(f32::NEG_INFINITY, f32::max);

    // Compute scale and zero point
    let (scale, zero_point) = if symmetric {
        // Symmetric: scale based on max absolute value, zero_point = 0
        let abs_max = min_val.abs().max(max_val.abs());
        let scale = abs_max / qmax;
        (scale, 0i8)
    } else {
        // Asymmetric: scale to use full range
        let scale = (max_val - min_val) / (qmax - qmin);
        let zero_point = (qmin - min_val / scale).round() as i8;
        (scale, zero_point)
    };

    // Quantize all values
    let quantized = weights.mapv(|w| {
        let q = (w / scale).round() + zero_point as f32;
        q.clamp(qmin, qmax) as i8
    });

    Ok((vec![scale], vec![zero_point], quantized))
}

/// Per-channel quantization: One scale per output channel
fn quantize_per_channel(
    weights: &Array2<f32>,
    qmin: f32,
    qmax: f32,
    symmetric: bool,
) -> Result<(Vec<f32>, Vec<i8>, Array2<i8>)> {
    let (num_channels, input_dim) = weights.dim();

    let mut scales = Vec::with_capacity(num_channels);
    let mut zero_points = Vec::with_capacity(num_channels);
    let mut quantized = Array2::zeros((num_channels, input_dim));

    // Quantize each output channel independently
    for ch in 0..num_channels {
        let channel_weights = weights.slice(s![ch, ..]);

        let min_val = channel_weights
            .iter()
            .cloned()
            .fold(f32::INFINITY, f32::min);
        let max_val = channel_weights
            .iter()
            .cloned()
            .fold(f32::NEG_INFINITY, f32::max);

        let (scale, zero_point) = if symmetric {
            let abs_max = min_val.abs().max(max_val.abs());
            let scale = abs_max / qmax;
            (scale, 0i8)
        } else {
            let scale = (max_val - min_val) / (qmax - qmin);
            let zero_point = (qmin - min_val / scale).round() as i8;
            (scale, zero_point)
        };

        scales.push(scale);
        zero_points.push(zero_point);

        // Quantize this channel
        for (i, &w) in channel_weights.iter().enumerate() {
            let q = (w / scale).round() + zero_point as f32;
            quantized[[ch, i]] = q.clamp(qmin, qmax) as i8;
        }
    }

    Ok((scales, zero_points, quantized))
}

/// Dequantize a quantized tensor back to FP32
///
/// # Arguments
/// * `quantized` - Quantized tensor with INT8 values
///
/// # Returns
/// FP32 weight matrix
pub fn dequantize_weights(quantized: &QuantizedTensor) -> Array2<f32> {
    let (num_channels, input_dim) = quantized.data.dim();
    let mut dequantized = Array2::zeros((num_channels, input_dim));

    if quantized.per_channel {
        // Per-channel dequantization
        for ch in 0..num_channels {
            let scale = quantized.scales[ch];
            let zero_point = quantized.zero_points[ch];

            for i in 0..input_dim {
                let q = quantized.data[[ch, i]];
                dequantized[[ch, i]] = (q - zero_point) as f32 * scale;
            }
        }
    } else {
        // Per-tensor dequantization
        let scale = quantized.scales[0];
        let zero_point = quantized.zero_points[0];

        dequantized = quantized.data.mapv(|q| (q - zero_point) as f32 * scale);
    }

    dequantized
}

/// Compute statistics about quantization error
pub fn compute_quantization_stats(
    original: &Array2<f32>,
    quantized: &QuantizedTensor,
) -> QuantizationStats {
    let dequantized = dequantize_weights(quantized);

    // Compute errors
    let errors = (original - &dequantized).mapv(f32::abs);
    let max_error = errors.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mean_error = errors.mean().unwrap_or(0.0);

    // Size calculations
    let original_size_bytes = original.len() * std::mem::size_of::<f32>();
    let quantized_size_bytes = quantized.data.len() * std::mem::size_of::<i8>()
        + quantized.scales.len() * std::mem::size_of::<f32>()
        + quantized.zero_points.len() * std::mem::size_of::<i8>();

    let compression_ratio = original_size_bytes as f32 / quantized_size_bytes as f32;

    QuantizationStats {
        original_size_bytes,
        quantized_size_bytes,
        compression_ratio,
        max_error,
        mean_error,
    }
}

/// Calibrate scale factors using sample data
///
/// This computes better scale factors by analyzing the distribution of activations
/// on real data, rather than just using weight ranges.
///
/// # Arguments
/// * `weights` - Weight matrix
/// * `calibration_inputs` - Sample input data (batch_size × input_dim)
/// * `config` - Quantization configuration
///
/// # Returns
/// Quantized tensor with calibrated scales
pub fn calibrate_and_quantize(
    weights: &Array2<f32>,
    calibration_inputs: &Array2<f32>,
    config: &QuantConfig,
) -> Result<QuantizedTensor> {
    // For now, we'll use weight-based quantization
    // In a full implementation, you'd:
    // 1. Run forward pass with calibration data
    // 2. Collect activation statistics
    // 3. Compute scales based on activation ranges
    // 4. Quantize weights using those scales

    // This is a simplified version that just uses weight statistics
    quantize_weights(weights, config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn test_symmetric_quantization() {
        let weights =
            Array2::from_shape_vec((2, 3), vec![1.0, -2.0, 3.0, -4.0, 5.0, -6.0]).unwrap();

        let config = QuantConfig {
            bits: 8,
            symmetric: true,
            per_channel: false,
        };

        let quantized = quantize_weights(&weights, &config).unwrap();

        assert_eq!(quantized.data.dim(), (2, 3));
        assert_eq!(quantized.scales.len(), 1);
        assert_eq!(quantized.zero_points[0], 0); // Symmetric has zero_point = 0
    }

    #[test]
    fn test_per_channel_quantization() {
        let weights =
            Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, -10.0, -20.0, -30.0]).unwrap();

        let config = QuantConfig {
            bits: 8,
            symmetric: true,
            per_channel: true,
        };

        let quantized = quantize_weights(&weights, &config).unwrap();

        assert_eq!(quantized.scales.len(), 2); // One per channel
        assert!(quantized.per_channel);
    }

    #[test]
    fn test_dequantization_roundtrip() {
        let weights = Array2::from_shape_vec((2, 2), vec![1.5, -2.5, 3.5, -4.5]).unwrap();

        let config = QuantConfig::default();
        let quantized = quantize_weights(&weights, &config).unwrap();
        let dequantized = dequantize_weights(&quantized);

        // Should be close to original (within quantization error)
        for i in 0..2 {
            for j in 0..2 {
                assert_abs_diff_eq!(weights[[i, j]], dequantized[[i, j]], epsilon = 0.1);
            }
        }
    }
}
