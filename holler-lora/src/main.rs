use std::path::PathBuf;

use clap::{Parser, Subcommand};
use holler_lora::client::LoraClient;
use holler_lora::store::{AdapterRegistry, TrainedAdapter};
use holler_lora::types::{CreateFineTuneRequest, TrainingType};

// --- CLI ---

#[derive(Parser)]
#[command(name = "holler-lora", about = "Together AI LoRA fine-tuning manager")]
struct Cli {
    /// Together AI API key. Falls back to TOGETHER_API_KEY env var.
    #[arg(long, global = true)]
    api_key: Option<String>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Upload a JSONL training file and submit a LoRA fine-tune job.
    Train {
        /// Register name (used as job suffix and for local tracking).
        #[arg(long)]
        register: String,

        /// Path to the JSONL training file.
        #[arg(long)]
        data: PathBuf,

        /// Base model to fine-tune (e.g. "Qwen/Qwen2.5-7B").
        #[arg(long)]
        model: String,

        /// LoRA rank.
        #[arg(long, default_value_t = 32)]
        rank: u32,

        /// LoRA alpha.
        #[arg(long, default_value_t = 64)]
        alpha: u32,

        /// LoRA dropout.
        #[arg(long, default_value_t = 0.0)]
        dropout: f64,

        /// Number of training epochs.
        #[arg(long, default_value_t = 3)]
        epochs: u32,

        /// Learning rate.
        #[arg(long, default_value_t = 1e-4)]
        lr: f64,

        /// Adapter registry file path.
        #[arg(long, default_value = "./adapters.ron")]
        registry: PathBuf,
    },

    /// Get the status of a fine-tune job. Optionally poll until done.
    Status {
        /// Fine-tune job ID (e.g. "ft-xxx").
        #[arg(long)]
        job_id: String,

        /// Poll every N seconds until the job reaches a terminal state.
        #[arg(long)]
        poll: Option<u64>,

        /// Adapter registry file to update when job completes.
        #[arg(long, default_value = "./adapters.ron")]
        registry: PathBuf,
    },

    /// List all fine-tune jobs from Together AI.
    List,

    /// List locally recorded adapters from the registry file.
    Adapters {
        /// Adapter registry file path.
        #[arg(long, default_value = "./adapters.ron")]
        registry: PathBuf,
    },
}

// --- Helpers ---

fn resolve_api_key(flag: Option<String>) -> Result<String, String> {
    if let Some(key) = flag {
        return Ok(key);
    }
    std::env::var("TOGETHER_API_KEY")
        .map_err(|_| "API key required: pass --api-key or set TOGETHER_API_KEY".to_string())
}

fn init_tracing() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive(tracing::Level::INFO.into()),
        )
        .init();
}

// --- Main ---

#[tokio::main]
async fn main() {
    init_tracing();

    let cli = Cli::parse();

    if let Err(e) = run(cli).await {
        eprintln!("Error: {}", e);
        std::process::exit(1);
    }
}

async fn run(cli: Cli) -> Result<(), Box<dyn std::error::Error>> {
    match cli.command {
        Commands::Train {
            register,
            data,
            model,
            rank,
            alpha,
            dropout,
            epochs,
            lr,
            registry,
        } => {
            let api_key = resolve_api_key(cli.api_key)?;
            let client = LoraClient::new(api_key);

            // Upload training file.
            println!("Uploading training file: {}", data.display());
            let upload = client.upload_file(&data).await?;
            println!("Uploaded: {} ({} bytes)", upload.id, upload.bytes);

            // Submit fine-tune job.
            let request = CreateFineTuneRequest {
                training_file: upload.id.clone(),
                model: model.clone(),
                n_epochs: epochs,
                learning_rate: lr,
                training_type: TrainingType::Lora {
                    lora_r: rank,
                    lora_alpha: alpha,
                    lora_dropout: dropout,
                    lora_trainable_modules: Some("all-linear".to_string()),
                },
                suffix: Some(register.clone()),
            };
            println!("Submitting fine-tune job...");
            let job = client.create_fine_tune(request).await?;
            println!("Job created: {} (status: {})", job.id, job.status);

            // Record in registry.
            let mut reg = AdapterRegistry::load(&registry)?;
            reg.add(TrainedAdapter {
                register_name: register.clone(),
                job_id: job.id.clone(),
                adapter_model_id: String::new(), // filled in when completed
                base_model: model,
                lora_rank: rank,
                lora_alpha: alpha,
                epochs,
                training_file_id: upload.id,
                status: job.status.clone(),
            });
            reg.save(&registry)?;
            println!("Saved to registry: {}", registry.display());

            println!("\nTraining job submitted.");
            println!("  Job ID:   {}", job.id);
            println!("  Register: {}", register);
            println!("  Status:   {}", job.status);
            println!(
                "\nRun `holler-lora status --job-id {} --poll 60` to wait for completion.",
                job.id
            );
        }

        Commands::Status {
            job_id,
            poll,
            registry,
        } => {
            let api_key = resolve_api_key(cli.api_key)?;
            let client = LoraClient::new(api_key);

            let job = match poll {
                Some(interval) => {
                    println!("Polling job {} every {}s...", job_id, interval);
                    client.poll_until_done(&job_id, interval, None).await?
                }
                None => client.get_status(&job_id).await?,
            };

            println!("Job:    {}", job.id);
            println!("Model:  {}", job.model);
            println!("Status: {}", job.status);
            if let Some(ref output) = job.output_name {
                println!("Output: {}", output);
            }

            // If completed, update the registry with the adapter model ID.
            if job.is_completed() {
                if let Some(ref output_name) = job.output_name {
                    let mut reg = AdapterRegistry::load(&registry)?;
                    let updated = reg.update_job_status(&job_id, &job.status, Some(output_name));
                    if updated {
                        reg.save(&registry)?;
                        println!("Registry updated: adapter_model_id = {}", output_name);
                    } else {
                        println!(
                            "Note: job {} not found in local registry ({})",
                            job_id,
                            registry.display()
                        );
                    }
                }
            }
        }

        Commands::List => {
            let api_key = resolve_api_key(cli.api_key)?;
            let client = LoraClient::new(api_key);

            let jobs = client.list_jobs().await?;
            if jobs.is_empty() {
                println!("No fine-tune jobs found.");
            } else {
                println!("{} jobs:", jobs.len());
                for job in &jobs {
                    let output = job.output_name.as_deref().unwrap_or("-");
                    println!(
                        "  [{}] model={} status={} output={}",
                        job.id, job.model, job.status, output
                    );
                }
            }
        }

        Commands::Adapters { registry } => {
            let reg = AdapterRegistry::load(&registry)?;
            if reg.adapters.is_empty() {
                println!("No adapters recorded in {}", registry.display());
            } else {
                println!("{} adapters in {}:", reg.adapters.len(), registry.display());
                for adapter in &reg.adapters {
                    let model_id = if adapter.adapter_model_id.is_empty() {
                        "(pending)".to_string()
                    } else {
                        adapter.adapter_model_id.clone()
                    };
                    println!(
                        "  [{}] job={} base={} rank={} alpha={} epochs={} status={} model_id={}",
                        adapter.register_name,
                        adapter.job_id,
                        adapter.base_model,
                        adapter.lora_rank,
                        adapter.lora_alpha,
                        adapter.epochs,
                        adapter.status,
                        model_id,
                    );
                }
            }
        }
    }

    Ok(())
}
