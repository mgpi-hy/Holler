use std::path::PathBuf;

use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(
    name = "holler-validate",
    about = "Detection testing and parameter calibration"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run AI detection on a text file or JSON paragraph array.
    Detect {
        /// Input file: plain text (.txt) or JSON array of {"id", "text"}.
        input: PathBuf,

        /// Output report path.
        #[arg(long, default_value = "detection_report.json")]
        output: PathBuf,
    },

    /// Calibrate LoRA parameters for a register (requires HOLLER runtime).
    Calibrate {
        /// Register name.
        #[arg(long)]
        register: String,

        /// Together AI adapter model ID.
        #[arg(long)]
        adapter_id: String,

        /// Output calibration report path.
        #[arg(long, default_value = "calibration.json")]
        output: PathBuf,
    },

    /// Evaluate trained mirror adapters against the frozen held-out test split.
    Mirrors {
        /// HOOT run directory containing datasets/manifest.json and adapters.ron.
        #[arg(long)]
        run: PathBuf,

        /// Explicitly authorize live, potentially paid Together inference.
        #[arg(long)]
        live: bool,

        /// Maximum total held-out examples to evaluate (1-50).
        #[arg(long, default_value_t = 20)]
        sample_cap: usize,

        /// Per-request timeout in seconds (1-600).
        #[arg(long, default_value_t = 120)]
        timeout_seconds: u64,

        /// Maximum generated tokens per response (1-2048).
        #[arg(long, default_value_t = 512)]
        max_tokens: u32,

        /// Run the existing Python detectors as non-gating diagnostics.
        #[arg(long)]
        detectors: bool,
    },
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive(tracing::Level::INFO.into()),
        )
        .init();

    let cli = Cli::parse();

    match cli.command {
        Commands::Detect { input, output } => {
            // If input is .txt, convert to JSON format first
            let input_json = if input.extension().and_then(|e| e.to_str()) == Some("txt") {
                let text = std::fs::read_to_string(&input).unwrap_or_else(|e| {
                    eprintln!("Error reading {}: {e}", input.display());
                    std::process::exit(1);
                });

                // Split into paragraphs on double-newline
                let paragraphs: Vec<serde_json::Value> = text
                    .split("\n\n")
                    .enumerate()
                    .filter(|(_, p)| !p.trim().is_empty())
                    .map(|(i, p)| {
                        serde_json::json!({
                            "id": format!("p_{:04}", i),
                            "text": p.trim(),
                        })
                    })
                    .collect();

                let tmp_path = input.with_extension("detect_input.json");
                std::fs::write(
                    &tmp_path,
                    serde_json::to_string_pretty(&paragraphs).unwrap(),
                )
                .unwrap_or_else(|e| {
                    eprintln!("Error writing temp file: {e}");
                    std::process::exit(1);
                });
                tmp_path
            } else {
                input.clone()
            };

            let runner = holler_validate::runner::DetectionRunner::new();
            match runner.detect(&input_json, &output).await {
                Ok(report) => {
                    // Write full report
                    let report_json = serde_json::to_string_pretty(&report).unwrap();
                    std::fs::write(&output, &report_json).unwrap_or_else(|e| {
                        eprintln!("Error writing report: {e}");
                        std::process::exit(1);
                    });

                    println!(
                        "Detection complete. {} paragraphs analyzed.",
                        report.paragraphs.len()
                    );
                    for (name, stats) in &report.summary.detectors {
                        println!(
                            "  {name}: mean={:.3}, max={:.3}, ai_rate={:.1}%",
                            stats.mean_score,
                            stats.max_score,
                            stats.ai_detection_rate * 100.0,
                        );
                    }
                    println!("Report saved to {}", output.display());
                }
                Err(e) => {
                    eprintln!("Detection failed: {e}");
                    std::process::exit(1);
                }
            }
        }

        Commands::Calibrate {
            register,
            adapter_id,
            output,
        } => {
            eprintln!(
                "Calibration for register '{}' with adapter '{}'",
                register, adapter_id
            );
            eprintln!("NOTE: Full calibration requires the HOLLER runtime to generate");
            eprintln!("text with varying (temperature, repetition_penalty) parameters.");
            eprintln!("This will be available once the main pipeline is built.");
            eprintln!();
            eprintln!("Calibration sweep parameters:");
            eprintln!(
                "  Temperature: {:?}",
                holler_validate::calibrate::Calibrator::default_temperature_range()
            );
            eprintln!(
                "  Repetition penalty: {:?}",
                holler_validate::calibrate::Calibrator::default_repetition_penalty_range()
            );
            eprintln!();
            eprintln!("Output would be written to: {}", output.display());
        }

        Commands::Mirrors {
            run,
            live,
            sample_cap,
            timeout_seconds,
            max_tokens,
            detectors,
        } => {
            if !live {
                eprintln!(
                    "Mirror validation requires explicit --live authorization for Together inference"
                );
                std::process::exit(2);
            }

            let timeout = std::time::Duration::from_secs(timeout_seconds);
            let config = holler_validate::mirrors::MirrorValidationConfig {
                sample_cap,
                timeout,
                max_tokens,
                ..Default::default()
            };
            config.validate().unwrap_or_else(|error| {
                eprintln!("Mirror validation failed: {error}");
                std::process::exit(2);
            });
            let inference = holler_validate::mirrors::TogetherInference::from_env(timeout)
                .unwrap_or_else(|error| {
                    eprintln!("Mirror validation failed: {error}");
                    std::process::exit(1);
                });
            let detector = detectors.then(holler_validate::mirrors::PythonDetectorBackend::new);
            let report = holler_validate::mirrors::evaluate_mirrors(
                &run,
                &inference,
                detector
                    .as_ref()
                    .map(|backend| backend as &dyn holler_validate::mirrors::DetectorBackend),
                &config,
            )
            .await
            .unwrap_or_else(|error| {
                eprintln!("Mirror validation failed: {error}");
                std::process::exit(1);
            });

            let report_path = run.join("validation/report.json");
            println!(
                "Mirror validation {}: {} held-out samples; report saved to {}",
                if report.status.is_passed() {
                    "passed"
                } else {
                    "failed"
                },
                report.samples_evaluated,
                report_path.display(),
            );
            if !report.status.is_passed() {
                std::process::exit(1);
            }
        }
    }
}
