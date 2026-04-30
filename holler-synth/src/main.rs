use std::path::PathBuf;

use clap::{Parser, Subcommand};
use tracing::info;

#[derive(Parser)]
#[command(
    name = "holler-synth",
    about = "Training data synthesis via Claude rewriting"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Generate training pairs for a register by rewriting corpus paragraphs via Claude.
    Generate {
        /// Register name (must match a register in registers.json).
        #[arg(long)]
        register: String,

        /// Path to registers.json (output of clustering/labeling).
        #[arg(long)]
        registers: PathBuf,

        /// Path to corpus export JSON (output of holler-corpus export).
        #[arg(long)]
        corpus: PathBuf,

        /// Output directory for JSONL training data and progress files.
        #[arg(long, default_value = "./training_data")]
        output: PathBuf,

        /// Cosine similarity threshold for filtering near-identical rewrites.
        #[arg(long, default_value = "0.95")]
        similarity_threshold: f64,

        /// Use Anthropic API instead of Claude CLI (requires API key).
        #[arg(long)]
        api_key: Option<String>,

        /// Claude model (only used with --api-key).
        #[arg(long, default_value = "claude-sonnet-4-20250514")]
        model: String,

        /// Use Claude CLI for Max subscription billing (default).
        /// Disable with --api-key to use the API directly.
        #[arg(long, default_value = "claude")]
        claude_cmd: String,

        /// Claude CLI model for literary rewrites (default: opus).
        /// Only used with CLI backend (not --api-key).
        #[arg(long, default_value = "opus")]
        cli_model: String,

        /// Claude CLI effort level (low, medium, high, max). Only used with CLI backend.
        #[arg(long)]
        cli_effort: Option<String>,

        /// Number of concurrent Claude calls.
        #[arg(long, default_value_t = 8)]
        concurrency: usize,

        /// Maximum number of pending paragraphs to process in this invocation.
        #[arg(long)]
        max_items: Option<usize>,

        /// Stop this invocation after this many rewrite failures.
        #[arg(long)]
        max_failures: Option<usize>,

        /// Stop this invocation after this many consecutive rewrite failures.
        #[arg(long)]
        max_consecutive_failures: Option<usize>,

        /// Retry IDs currently listed in failed_ids instead of treating them as done.
        #[arg(long)]
        retry_failed: bool,

        /// Path to register_profiles.ron. If present, the register's stylometric
        /// targets are injected into the rewrite prompt.
        #[arg(long)]
        profiles: Option<PathBuf>,
    },

    /// Show synthesis progress for all registers in an output directory.
    Status {
        /// Output directory containing progress files.
        #[arg(long, default_value = "./training_data")]
        output: PathBuf,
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
        Commands::Generate {
            register,
            registers,
            corpus,
            output,
            similarity_threshold,
            api_key,
            model,
            claude_cmd,
            cli_model,
            cli_effort,
            concurrency,
            max_items,
            max_failures,
            max_consecutive_failures,
            retry_failed,
            profiles,
        } => {
            // Load registers
            let register_map =
                holler_synth::pipeline::load_registers(&registers).unwrap_or_else(|e| {
                    eprintln!("Error loading registers from {}: {e}", registers.display());
                    std::process::exit(1);
                });

            let reg = register_map
                .registers
                .iter()
                .find(|r| r.name == register)
                .unwrap_or_else(|| {
                    eprintln!("Register '{}' not found. Available:", register);
                    for r in &register_map.registers {
                        eprintln!("  - {} ({} paragraphs)", r.name, r.paragraph_ids.len());
                    }
                    std::process::exit(1);
                });

            // Load corpus
            let corpus_texts =
                holler_synth::pipeline::load_corpus_texts(&corpus).unwrap_or_else(|e| {
                    eprintln!("Error loading corpus from {}: {e}", corpus.display());
                    std::process::exit(1);
                });

            // Optional: load stylometric profile and build style-context prompt fragment.
            let style_context = profiles.as_ref().and_then(|path| {
                let loaded = holler_synth::profiles::RegisterProfiles::load(path)
                    .unwrap_or_else(|e| {
                        eprintln!("Error loading profiles from {}: {e}", path.display());
                        std::process::exit(1);
                    });
                let formatted = holler_synth::profiles::format_stylometric_guidance(
                    &loaded, &register,
                );
                if formatted.is_none() {
                    eprintln!(
                        "Warning: profiles file {} has no entry for register '{}'; \
                         proceeding without stylometric context",
                        path.display(),
                        register,
                    );
                }
                formatted
            });

            info!(
                register = %register,
                paragraphs = reg.paragraph_ids.len(),
                corpus_size = corpus_texts.len(),
                has_style_context = style_context.is_some(),
                "starting synthesis"
            );

            // Choose backend: CLI (default) or API (only with explicit --api-key flag)
            let progress = if let Some(key) = api_key {
                info!("using Anthropic API (direct billing)");
                let mut client = holler_synth::claude::RewriteClient::new(key).with_model(&model);
                if let Some(ref ctx) = style_context {
                    client = client.with_style_context(ctx);
                }
                holler_synth::pipeline::synthesize_register(
                    &client,
                    reg,
                    &corpus_texts,
                    &output,
                    similarity_threshold,
                    concurrency,
                    max_items,
                    max_failures,
                    max_consecutive_failures,
                    retry_failed,
                )
                .await
            } else {
                info!(cmd = %claude_cmd, model = %cli_model, effort = ?cli_effort, "using Claude CLI (Max billing)");
                let mut client = holler_synth::claude::CliRewriteClient::new()
                    .with_command(&claude_cmd)
                    .with_model(&cli_model);
                if let Some(ref eff) = cli_effort {
                    client = client.with_effort(eff);
                }
                if let Some(ref ctx) = style_context {
                    client = client.with_style_context(ctx);
                }
                holler_synth::pipeline::synthesize_register(
                    &client,
                    reg,
                    &corpus_texts,
                    &output,
                    similarity_threshold,
                    concurrency,
                    max_items,
                    max_failures,
                    max_consecutive_failures,
                    retry_failed,
                )
                .await
            }
            .unwrap_or_else(|e| {
                eprintln!("Synthesis failed: {e}");
                std::process::exit(1);
            });

            println!(
                "Register '{}': {} usable pairs, {} skipped, {} failed",
                register,
                progress.usable_count(),
                progress.skipped_ids.len(),
                progress.failed_ids.len()
            );
        }

        Commands::Status { output } => {
            if !output.exists() {
                println!("No output directory found at {}", output.display());
                return;
            }

            let mut found = false;
            for entry in std::fs::read_dir(&output).unwrap_or_else(|e| {
                eprintln!("Error reading {}: {e}", output.display());
                std::process::exit(1);
            }) {
                let path = match entry {
                    Ok(e) => e.path(),
                    Err(_) => continue,
                };
                if path.extension().and_then(|e| e.to_str()) != Some("ron") {
                    continue;
                }
                if !path
                    .file_name()
                    .unwrap_or_default()
                    .to_str()
                    .unwrap_or("")
                    .ends_with("_progress.ron")
                {
                    continue;
                }

                match holler_synth::progress::SynthProgress::load(&path) {
                    Ok(progress) => {
                        found = true;
                        let jsonl_path = output.join(format!("{}.jsonl", progress.register));
                        let jsonl_lines =
                            holler_synth::jsonl::count_lines(&jsonl_path).unwrap_or(0);

                        println!(
                            "  {} — {}/{} done, {} usable pairs, {} skipped, {} failed, {} remaining",
                            progress.register,
                            progress.completed_ids.len()
                                + progress.skipped_ids.len()
                                + progress.failed_ids.len(),
                            progress.total_paragraphs,
                            jsonl_lines,
                            progress.skipped_ids.len(),
                            progress.failed_ids.len(),
                            progress.remaining(),
                        );
                    }
                    Err(e) => {
                        eprintln!("  Error reading {}: {e}", path.display());
                    }
                }
            }

            if !found {
                println!("No progress files found in {}", output.display());
            }
        }
    }
}
