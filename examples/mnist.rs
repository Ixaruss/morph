use anyhow::Result;
use ndarray::{Array1, Array2};
use ndarray_npy::WriteNpyExt;
use quantizer::{
    QuantConfig,
    quantize::{compute_quantization_stats, quantize_weights},
};
use std::fs::File;
use std::io::BufWriter;

/// This example demonstrates Post-Training Quantization on a simple MNIST-like network
fn main() -> Result<()> {
    println!("=== MNIST Quantization Example ===\n");

    // Simulate a 2-layer MNIST network: 784 -> 128 -> 10
    let layer1_weights = simulate_mnist_weights(128, 784);
    let layer1_bias = simulate_bias(128);
    let layer2_weights = simulate_mnist_weights(10, 128);
    let layer2_bias = simulate_bias(10);

    println!("Network architecture:");
    println!("  Layer 1: 784 × 128 ({} parameters)", layer1_weights.len());
    println!("  Layer 2: 128 × 10  ({} parameters)", layer2_weights.len());
    println!(
        "  Total:   {} parameters\n",
        layer1_weights.len() + layer2_weights.len()
    );

    // Save original weights for CLI testing
    save_weights(&layer1_weights, "layer1_fp32.npy")?;
    save_weights(&layer2_weights, "layer2_fp32.npy")?;

    // Test different quantization configurations
    test_quantization_config(
        &layer1_weights,
        "Per-tensor symmetric",
        QuantConfig {
            bits: 8,
            symmetric: true,
            per_channel: false,
        },
    )?;

    test_quantization_config(
        &layer1_weights,
        "Per-channel symmetric",
        QuantConfig {
            bits: 8,
            symmetric: true,
            per_channel: true,
        },
    )?;

    test_quantization_config(
        &layer1_weights,
        "Per-tensor asymmetric",
        QuantConfig {
            bits: 8,
            symmetric: false,
            per_channel: false,
        },
    )?;

    println!("\n=== Summary ===");
    println!("Per-channel quantization typically provides better accuracy");
    println!("by using different scales for each output channel.");
    println!("\nSaved example weights to:");
    println!("  - layer1_fp32.npy");
    println!("  - layer2_fp32.npy");
    println!("\nYou can quantize them with the CLI:");
    println!(
        "  cargo run --bin quantizer -- ptq -i layer1_fp32.npy -o layer1_int8.npy --per-channel"
    );

    Ok(())
}

fn test_quantization_config(
    weights: &Array2<f32>,
    description: &str,
    config: QuantConfig,
) -> Result<()> {
    println!("--- {} ---", description);

    let quantized = quantize_weights(weights, &config)?;
    let stats = compute_quantization_stats(weights, &quantized);

    println!("  Compression: {:.2}x", stats.compression_ratio);
    println!("  Max error:   {:.6}", stats.max_error);
    println!("  Mean error:  {:.6}", stats.mean_error);
    println!("  Scales used: {}", quantized.scales.len());
    println!();

    Ok(())
}

/// Simulate MNIST network weights with realistic distributions
fn simulate_mnist_weights(out_channels: usize, in_channels: usize) -> Array2<f32> {
    use std::f32::consts::PI;

    // Simulate Xavier/Glorot initialization
    let limit = (6.0 / (in_channels + out_channels) as f32).sqrt();

    let mut weights = Array2::zeros((out_channels, in_channels));

    // Simple pseudo-random using sine waves (deterministic for reproducibility)
    for i in 0..out_channels {
        for j in 0..in_channels {
            let seed = (i * 1000 + j) as f32;
            let value = (seed * PI / 1000.0).sin() * (seed * PI / 777.0).cos();
            weights[[i, j]] = value * limit;
        }
    }

    weights
}

fn simulate_bias(size: usize) -> Array1<f32> {
    use std::f32::consts::PI;

    let mut bias = Array1::zeros(size);
    for i in 0..size {
        let seed = i as f32;
        bias[i] = (seed * PI / 100.0).sin() * 0.1;
    }
    bias
}

fn save_weights(weights: &Array2<f32>, filename: &str) -> Result<()> {
    let writer = BufWriter::new(File::create(filename)?);
    weights.write_npy(writer)?;
    Ok(())
}
