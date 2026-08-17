use std::path::PathBuf;
use std::time::Duration;

use clap::{Parser, Subcommand, ValueEnum};
use holler_lora::client::LoraClient;
use holler_lora::manifest::load_verified_datasets;
use holler_lora::runtime_export::export_runtime_bundle;
use holler_lora::store::{AdapterRegistry, SubmissionDecision, TrainedAdapter};
use holler_lora::types::{
    DEFAULT_BASE_MODEL, LearningRateScheduler, LearningRateSchedulerArgs, PROVIDER_API_VERSION,
    TrainingConfig, TrainingMethod, TrainingType,
};

#[derive(Parser)]
#[command(name = "holler-lora", about = "Together AI LoRA fine-tuning manager")]
struct Cli {
    /// Together API key. Prefer TOGETHER_API_KEY so it is absent from shell history.
    #[arg(long, global = true)]
    api_key: Option<String>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum SchedulerArg {
    Cosine,
    Linear,
}

#[derive(Subcommand)]
enum Commands {
    /// Verify a Task 15 dataset manifest and optionally submit paid training.
    #[command(visible_alias = "train-manifest")]
    Train {
        /// Per-register sidecar or the compiler's datasets/manifest.json catalog.
        #[arg(long)]
        manifest: PathBuf,

        /// Explicit authorization for uploads and paid provider submission.
        #[arg(long)]
        submit: bool,

        /// Allow the same dataset+config digest to be submitted again.
        #[arg(long, requires = "submit")]
        force_resubmit: bool,

        /// Skip exact dataset+config submissions already persisted in the registry.
        #[arg(long, requires = "submit", conflicts_with = "force_resubmit")]
        resume: bool,

        #[arg(long, default_value = DEFAULT_BASE_MODEL)]
        model: String,

        #[arg(long, default_value_t = 32)]
        rank: u32,

        #[arg(long, default_value_t = 64)]
        alpha: u32,

        #[arg(long, default_value_t = 0.0)]
        dropout: f64,

        #[arg(long, default_value = "all-linear")]
        trainable_modules: String,

        #[arg(long, default_value_t = 3)]
        epochs: u32,

        #[arg(long, default_value_t = 2e-4)]
        lr: f64,

        #[arg(long, value_enum, default_value_t = SchedulerArg::Cosine)]
        lr_scheduler: SchedulerArg,

        #[arg(long, default_value_t = 0.0)]
        min_lr_ratio: f64,

        #[arg(long, default_value_t = 0.0)]
        warmup_ratio: f64,

        #[arg(long, default_value_t = 1.0)]
        max_grad_norm: f64,

        #[arg(long, default_value_t = 0.0)]
        weight_decay: f64,

        #[arg(long, default_value_t = 1)]
        n_checkpoints: u32,

        #[arg(long, default_value_t = 3)]
        n_evals: u32,

        #[arg(long, default_value_t = 32_768)]
        max_seq_length: u32,

        #[arg(long, default_value_t = 1)]
        gradient_accumulation_steps: u32,

        #[arg(long, default_value_t = 42)]
        random_seed: u64,

        /// Disable provider sequence packing (packing is on by default).
        #[arg(long)]
        no_packing: bool,

        #[arg(long, default_value_t = 2)]
        file_poll_seconds: u64,

        #[arg(long, default_value_t = 300)]
        file_poll_attempts: u32,

        #[arg(long, default_value = "./adapters.ron")]
        registry: PathBuf,
    },

    /// Get status and persist every provider lifecycle transition locally.
    Status {
        #[arg(long)]
        job_id: String,

        #[arg(long)]
        poll: Option<u64>,

        #[arg(long, default_value = "./adapters.ron")]
        registry: PathBuf,
    },

    /// List all provider fine-tuning jobs.
    List,

    /// List locally recorded adapters.
    Adapters {
        #[arg(long, default_value = "./adapters.ron")]
        registry: PathBuf,
    },

    /// Export validated HOOT artifacts to a runtime-loadable local bundle.
    ExportRuntime {
        /// Completed HOOT run containing artifacts, adapters, and validation.
        #[arg(long)]
        run: PathBuf,

        /// Explicit destination; no active story project is changed implicitly.
        #[arg(long)]
        output: PathBuf,
    },
}

fn resolve_api_key(flag: Option<String>) -> Result<String, String> {
    if let Some(key) = flag {
        return Ok(key);
    }
    std::env::var("TOGETHER_API_KEY")
        .map_err(|_| "API key required: set TOGETHER_API_KEY or pass --api-key".to_string())
}

fn init_tracing() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive(tracing::Level::INFO.into()),
        )
        .init();
}

fn validate_config(config: &TrainingConfig) -> Result<(), String> {
    if config.model != DEFAULT_BASE_MODEL {
        return Err(format!(
            "model drift rejected: audited model is {DEFAULT_BASE_MODEL}, got {}",
            config.model
        ));
    }
    if !(1..=100).contains(&config.n_evals) {
        return Err(
            "n_evals must be between 1 and 100 when a validation file is supplied".to_string(),
        );
    }
    if config.suffix.len() > 40 {
        return Err("register id exceeds Together's 40-character suffix limit".to_string());
    }
    if !(1..=64).contains(&config.training_type.rank()) {
        return Err("LoRA rank must be between 1 and 64".to_string());
    }
    let TrainingType::Lora {
        lora_dropout,
        lora_trainable_modules,
        ..
    } = &config.training_type;
    if !(0.0..=1.0).contains(lora_dropout) || lora_trainable_modules.is_empty() {
        return Err(
            "LoRA dropout must be in [0, 1] and trainable modules must be non-empty".to_string(),
        );
    }
    if config.n_checkpoints > config.n_epochs {
        return Err("n_checkpoints cannot exceed n_epochs".to_string());
    }
    if config.max_seq_length == 0 || config.max_seq_length > 32_768 {
        return Err("max_seq_length must be between 1 and 32768 for the audited model".to_string());
    }
    if config.gradient_accumulation_steps == 0
        || config.max_grad_norm <= 0.0
        || !(0.0..=1.0).contains(&config.warmup_ratio)
        || config.weight_decay < 0.0
    {
        return Err("invalid optimizer or scheduler bounds".to_string());
    }
    if config.training_type.rank() != 32
        || config.training_type.alpha() != 64
        || config.n_epochs != 3
        || (config.learning_rate - 2e-4).abs() > f64::EPSILON
    {
        return Err(
            "training-config drift rejected: audited values are rank=32, alpha=64, epochs=3, learning_rate=2e-4"
                .to_string(),
        );
    }
    Ok(())
}

trait LoraParameters {
    fn rank(&self) -> u32;
    fn alpha(&self) -> u32;
}

impl LoraParameters for TrainingType {
    fn rank(&self) -> u32 {
        match self {
            Self::Lora { lora_r, .. } => *lora_r,
        }
    }

    fn alpha(&self) -> u32 {
        match self {
            Self::Lora { lora_alpha, .. } => *lora_alpha,
        }
    }
}

#[tokio::main]
async fn main() {
    init_tracing();
    let cli = Cli::parse();
    if let Err(error) = run(cli).await {
        eprintln!("Error: {error}");
        std::process::exit(1);
    }
}

async fn run(cli: Cli) -> Result<(), Box<dyn std::error::Error>> {
    match cli.command {
        Commands::Train {
            manifest,
            submit,
            force_resubmit,
            resume,
            model,
            rank,
            alpha,
            dropout,
            trainable_modules,
            epochs,
            lr,
            lr_scheduler,
            min_lr_ratio,
            warmup_ratio,
            max_grad_norm,
            weight_decay,
            n_checkpoints,
            n_evals,
            max_seq_length,
            gradient_accumulation_steps,
            random_seed,
            no_packing,
            file_poll_seconds,
            file_poll_attempts,
            registry,
        } => {
            let datasets = load_verified_datasets(&manifest)?;
            let mut plans = Vec::with_capacity(datasets.len());
            println!(
                "Verified {} dataset register(s) from {}",
                datasets.len(),
                manifest.display()
            );
            for dataset in datasets {
                let register_id = dataset.manifest.register.id.clone();
                let mut config = TrainingConfig::recommended(register_id.clone());
                config.model = model.clone();
                config.packing = !no_packing;
                config.n_epochs = epochs;
                config.learning_rate = lr;
                config.lr_scheduler = match lr_scheduler {
                    SchedulerArg::Cosine => LearningRateScheduler::Cosine {
                        lr_scheduler_args: LearningRateSchedulerArgs { min_lr_ratio },
                    },
                    SchedulerArg::Linear => LearningRateScheduler::Linear {
                        lr_scheduler_args: LearningRateSchedulerArgs { min_lr_ratio },
                    },
                };
                config.warmup_ratio = warmup_ratio;
                config.max_grad_norm = max_grad_norm;
                config.weight_decay = weight_decay;
                config.n_checkpoints = n_checkpoints;
                config.n_evals = n_evals;
                config.max_seq_length = max_seq_length;
                config.gradient_accumulation_steps = gradient_accumulation_steps;
                config.random_seed = random_seed;
                config.training_type = TrainingType::Lora {
                    lora_r: rank,
                    lora_alpha: alpha,
                    lora_dropout: dropout,
                    lora_trainable_modules: trainable_modules.clone(),
                };
                config.training_method = TrainingMethod::Sft {
                    train_on_inputs: false,
                };
                validate_config(&config)?;
                let config_sha256 = config.sha256()?;
                println!("  Register:        {register_id}");
                println!("    Sidecar:       {}", dataset.manifest_path.display());
                println!("    Dataset SHA:   {}", dataset.dataset_sha256);
                println!("    Config SHA:    {config_sha256}");
                plans.push((dataset, config, config_sha256));
            }

            if !submit {
                println!("\nDry run only; no files uploaded and no training submitted.");
                println!("Re-run with --submit to authorize provider-side work and charges.");
                return Ok(());
            }
            let mut local_registry = AdapterRegistry::load(&registry)?;
            let mut submissions = Vec::with_capacity(plans.len());
            for (dataset, config, config_sha256) in plans {
                let decision = local_registry
                    .submission_decision(
                        &dataset.dataset_sha256,
                        &config_sha256,
                        resume,
                        force_resubmit,
                    )
                    .map_err(|error| {
                        format!(
                            "{error}; use --resume to skip exact submissions or --force-resubmit to override"
                        )
                    })?;
                submissions.push((dataset, config, config_sha256, decision));
            }

            let api_key = resolve_api_key(cli.api_key)?;
            let client = LoraClient::new(api_key);
            let interval = Duration::from_secs(file_poll_seconds);

            for (dataset, config, config_sha256, decision) in submissions {
                let register_id = dataset.manifest.register.id.clone();
                if let SubmissionDecision::SkipExact { job_id, status } = decision {
                    println!("Skipping {register_id}: exact submission is job {job_id} ({status})");
                    continue;
                }

                println!(
                    "Uploading {register_id} training file: {}",
                    dataset.training_path.display()
                );
                let training_upload = client
                    .upload_file(
                        &dataset.training_path,
                        &dataset.manifest.splits.train.sha256,
                    )
                    .await?;
                client
                    .poll_file_until_ready(&training_upload.id, interval, file_poll_attempts)
                    .await?;

                println!(
                    "Uploading {register_id} validation file: {}",
                    dataset.validation_path.display()
                );
                let validation_upload = client
                    .upload_file(
                        &dataset.validation_path,
                        &dataset.manifest.splits.validation.sha256,
                    )
                    .await?;
                client
                    .poll_file_until_ready(&validation_upload.id, interval, file_poll_attempts)
                    .await?;

                let request = config.request(&training_upload.id, &validation_upload.id);
                println!("Submitting {register_id} fine-tune job...");
                let job = client.create_fine_tune(&request).await?;
                let submitted_at = job
                    .created_at
                    .clone()
                    .or_else(|| Some(chrono::Utc::now().to_rfc3339()));
                local_registry.add(TrainedAdapter {
                    register_name: register_id.clone(),
                    job_id: job.id.clone(),
                    adapter_model_id: job.adapter_id().unwrap_or_default().to_string(),
                    base_model: config.model.clone(),
                    lora_rank: config.training_type.rank(),
                    lora_alpha: config.training_type.alpha(),
                    epochs: config.n_epochs,
                    training_file_id: training_upload.id,
                    validation_file_id: validation_upload.id,
                    dataset_sha256: dataset.dataset_sha256,
                    dataset_manifest_path: dataset.manifest_path.display().to_string(),
                    config_sha256,
                    provider_api_version: PROVIDER_API_VERSION.to_string(),
                    training_config: Some(config),
                    status: job.lifecycle_status().to_string(),
                    provider_status: job.status.clone(),
                    provider_diagnostics: job.diagnostics(),
                    submitted_at,
                    updated_at: job.updated_at.clone(),
                });
                // Each provider-confirmed job is durable before the next paid submission.
                local_registry.save(&registry)?;
                println!(
                    "Job created for {register_id}: {} (status: {}); registry saved",
                    job.id,
                    job.lifecycle_status()
                );
            }
        }

        Commands::Status {
            job_id,
            poll,
            registry,
        } => {
            let client = LoraClient::new(resolve_api_key(cli.api_key)?);
            let job = match poll {
                Some(interval) => client.poll_until_done(&job_id, interval, None).await?,
                None => client.get_status(&job_id).await?,
            };
            println!("Job:      {}", job.id);
            println!("Model:    {}", job.model);
            println!("Provider: {}", job.status);
            println!("State:    {}", job.lifecycle_status());
            if let Some(output) = job.adapter_id() {
                println!("Output:   {output}");
            }
            for diagnostic in job.diagnostics() {
                println!("Diagnostic: {diagnostic}");
            }

            let mut local_registry = AdapterRegistry::load(&registry)?;
            if local_registry.update_from_job(&job) {
                local_registry.save(&registry)?;
                println!("Registry updated: {}", registry.display());
            } else {
                println!("Note: job {job_id} is absent from {}", registry.display());
            }
        }

        Commands::List => {
            let client = LoraClient::new(resolve_api_key(cli.api_key)?);
            let jobs = client.list_jobs().await?;
            for job in &jobs {
                println!(
                    "[{}] model={} provider={} state={} output={}",
                    job.id,
                    job.model,
                    job.status,
                    job.lifecycle_status(),
                    job.adapter_id().unwrap_or("-")
                );
            }
            if jobs.is_empty() {
                println!("No fine-tune jobs found.");
            }
        }

        Commands::Adapters { registry } => {
            let local_registry = AdapterRegistry::load(&registry)?;
            for adapter in &local_registry.adapters {
                println!(
                    "[{}] job={} state={} provider={} model={} dataset={} config={}",
                    adapter.register_name,
                    adapter.job_id,
                    adapter.status,
                    adapter.provider_status,
                    adapter.adapter_model_id,
                    adapter.dataset_sha256,
                    adapter.config_sha256,
                );
            }
            if local_registry.adapters.is_empty() {
                println!("No adapters recorded in {}", registry.display());
            }
        }

        Commands::ExportRuntime { run, output } => {
            let manifest = export_runtime_bundle(&run, &output)?;
            println!(
                "Exported {} validated registers to {}",
                manifest.registers.len(),
                output.display()
            );
            println!(
                "Bundle manifest: {}",
                output.join("bundle-manifest.json").display()
            );
        }
    }

    Ok(())
}
