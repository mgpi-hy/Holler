use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

use chrono::Utc;
use clap::{Parser, Subcommand, ValueEnum};
use holler_synth::claude::{CliRewriteClient, MirrorBackend, RewriteClient};
use holler_synth::manifest::{
    MIRROR_RUN_SCHEMA_VERSION, MirrorGenerationSettings, MirrorRunManifest,
};
use holler_synth::pair_store::{PairStore, sha256_hex};
use holler_synth::pipeline::{
    MirrorGenerationConfig, load_prepared_corpus, load_registers, synthesize_mirror_records,
};
use holler_synth::prompts;
use serde::Serialize;
use tracing::info;

const DEFAULT_MODEL: &str = "claude-opus-4-1-20250805";

#[derive(Parser)]
#[command(
    name = "holler-synth",
    about = "Crash-safe neutral mirror generation for HOOT training data"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum BackendKind {
    Cli,
    Api,
}

impl BackendKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Cli => "claude-cli",
            Self::Api => "anthropic-api",
        }
    }
}

#[derive(Subcommand)]
enum Commands {
    /// Snapshot the split corpus/register map and lock the generation contract.
    Prepare {
        /// HOOT run directory containing artifacts/split-manifest.jsonl.
        #[arg(long)]
        run: PathBuf,

        /// Override the prepared split manifest input.
        #[arg(long)]
        corpus: Option<PathBuf>,

        /// Override the clustering register map input.
        #[arg(long)]
        registers: Option<PathBuf>,

        /// Generation transport. The API backend reads ANTHROPIC_API_KEY only from env.
        #[arg(long, value_enum, default_value_t = BackendKind::Cli)]
        backend: BackendKind,

        /// Exact, immutable provider model identifier.
        #[arg(long, default_value = DEFAULT_MODEL)]
        model: String,

        /// Optional separately reported provider model revision.
        #[arg(long)]
        model_revision: Option<String>,

        /// Version of the selected backend/CLI, when known.
        #[arg(long)]
        backend_version: Option<String>,

        /// Claude CLI executable used to resolve the backend version.
        #[arg(long, default_value = "claude")]
        claude_cmd: String,

        /// Bounded variant number; the default produces one input per human target.
        #[arg(long, default_value_t = 0)]
        variant: u16,

        /// Cheap diagnostic ceiling; deeper calibrated validation happens later.
        #[arg(long, default_value_t = 0.95)]
        lexical_copy_ceiling: f64,

        #[arg(long, default_value_t = 0.5)]
        min_length_ratio: f64,

        #[arg(long, default_value_t = 2.0)]
        max_length_ratio: f64,

        #[arg(long, default_value_t = 8)]
        concurrency: usize,

        #[arg(long)]
        max_items: Option<usize>,

        #[arg(long)]
        max_failures: Option<usize>,
    },

    /// Generate canonical pair records; never writes provider JSONL.
    Generate {
        /// Prepared HOOT run directory.
        #[arg(long)]
        run: PathBuf,

        /// Resume from canonical records. Required when the pair store is nonempty.
        #[arg(long)]
        resume: bool,

        /// Limit this invocation to one register name or ID.
        #[arg(long)]
        register: Option<String>,

        /// Preserve successful records but allow a nonzero generation failure count.
        #[arg(long)]
        allow_partial: bool,

        /// Claude CLI executable. Used only by a run prepared for the CLI backend.
        #[arg(long, default_value = "claude")]
        claude_cmd: String,

        /// CLI effort level (low, medium, high, max).
        #[arg(long)]
        cli_effort: Option<String>,

        /// Hard deadline for each isolated extraction/render request.
        #[arg(long, default_value_t = 300)]
        cli_timeout_secs: u64,
    },

    /// Derive status from canonical pair records.
    Status {
        #[arg(long)]
        run: PathBuf,
    },
}

#[derive(Serialize)]
struct GenerationManifest<'a> {
    schema_version: u32,
    run_id: &'a str,
    run_manifest_sha256: String,
    generator_contract_sha256: &'a str,
    pair_set_sha256: String,
    pair_count: usize,
    pending_quality: usize,
    needs_review: usize,
    accepted: usize,
    rejected: usize,
    registers: BTreeMap<String, RegisterSummary>,
    pairs: Vec<PairArtifact>,
}

#[derive(Serialize)]
struct PairArtifact {
    pair_id: String,
    path: String,
    sha256: String,
}

#[derive(Serialize)]
struct RegisterSummary {
    requested: usize,
    created: usize,
    already_present: usize,
    rejected: usize,
    failed: usize,
}

fn fail(message: impl std::fmt::Display) -> ! {
    eprintln!("Error: {message}");
    std::process::exit(1);
}

fn pinned_claude_model(model: &str) -> bool {
    model.rsplit_once('-').is_some_and(|(_, revision)| {
        revision.len() == 8 && revision.bytes().all(|b| b.is_ascii_digit())
    })
}

fn command_version(command: &str) -> Result<String, String> {
    let output = std::process::Command::new(command)
        .arg("--version")
        .env("ANTHROPIC_API_KEY", "")
        .output()
        .map_err(|error| format!("cannot execute {command:?} --version: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "{command:?} --version exited with {}",
            output.status
        ));
    }
    let version = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if version.is_empty() {
        return Err(format!("{command:?} --version returned no version"));
    }
    Ok(version)
}

fn read(path: &Path) -> Vec<u8> {
    fs::read(path).unwrap_or_else(|error| fail(format!("cannot read {}: {error}", path.display())))
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let parent = path
        .parent()
        .ok_or_else(|| format!("output has no parent: {}", path.display()))?;
    fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    let name = path
        .file_name()
        .and_then(|value| value.to_str())
        .ok_or_else(|| format!("invalid output path: {}", path.display()))?;
    let temporary = parent.join(format!(".{name}.tmp-{}", std::process::id()));
    let result = (|| -> std::io::Result<()> {
        let mut file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&temporary)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        fs::rename(&temporary, path)?;
        Ok(())
    })();
    if let Err(error) = result {
        let _ = fs::remove_file(&temporary);
        return Err(error.to_string());
    }
    Ok(())
}

fn snapshot(input: &Path, output: &Path) -> Result<Vec<u8>, String> {
    let bytes =
        fs::read(input).map_err(|error| format!("cannot read {}: {error}", input.display()))?;
    if output.exists() {
        let existing = fs::read(output)
            .map_err(|error| format!("cannot read {}: {error}", output.display()))?;
        if existing != bytes {
            return Err(format!(
                "{} already exists with different bytes; use a new run directory",
                output.display()
            ));
        }
    } else {
        atomic_write(output, &bytes)?;
    }
    Ok(bytes)
}

fn combined_prompt_hash() -> String {
    sha256_hex(
        format!(
            "{}\0{}",
            prompts::CONTENT_MIRROR_SYSTEM,
            prompts::DRAFTER_RENDER_SYSTEM
        )
        .as_bytes(),
    )
}

fn verify_snapshot(path: &Path, expected: &str, label: &str) {
    let actual = sha256_hex(&read(path));
    if actual != expected {
        fail(format!(
            "{label} drift at {}: expected {expected}, found {actual}",
            path.display()
        ));
    }
}

fn verify_embedded(bytes: &[u8], expected: &str, label: &str) {
    let actual = sha256_hex(bytes);
    if actual != expected {
        fail(format!(
            "{label} drift in the compiled binary: expected {expected}, found {actual}"
        ));
    }
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive(tracing::Level::INFO.into()),
        )
        .init();

    match Cli::parse().command {
        Commands::Prepare {
            run,
            corpus,
            registers,
            backend,
            model,
            model_revision,
            backend_version,
            claude_cmd,
            variant,
            lexical_copy_ceiling,
            min_length_ratio,
            max_length_ratio,
            concurrency,
            max_items,
            max_failures,
        } => {
            if !pinned_claude_model(&model) {
                fail("--model must be an exact Claude identifier ending in YYYYMMDD");
            }
            if concurrency == 0
                || !(0.0..=1.0).contains(&lexical_copy_ceiling)
                || min_length_ratio <= 0.0
                || max_length_ratio < min_length_ratio
            {
                fail("invalid generation limits");
            }

            let corpus = corpus.unwrap_or_else(|| run.join("artifacts/split-manifest.jsonl"));
            let registers =
                registers.unwrap_or_else(|| run.join("artifacts/clustering/registers.json"));
            let mirrors = run.join("mirrors");
            fs::create_dir_all(&mirrors).unwrap_or_else(|error| {
                fail(format!("cannot create {}: {error}", mirrors.display()))
            });
            let corpus_bytes = snapshot(&corpus, &mirrors.join("source-manifest.jsonl"))
                .unwrap_or_else(|error| fail(error));
            let register_bytes = snapshot(&registers, &mirrors.join("registers.json"))
                .unwrap_or_else(|error| fail(error));

            let prepared = load_prepared_corpus(&mirrors.join("source-manifest.jsonl"))
                .unwrap_or_else(|error| fail(error));
            let register_map =
                load_registers(&mirrors.join("registers.json")).unwrap_or_else(|error| fail(error));
            if register_map.registers.is_empty() {
                fail("register map is empty");
            }
            for register in &register_map.registers {
                if register.paragraph_ids.is_empty() {
                    fail(format!("register {} has no paragraphs", register.name));
                }
                for paragraph_id in &register.paragraph_ids {
                    if !prepared.contains_key(&paragraph_id.0) {
                        fail(format!(
                            "register {} references missing paragraph {}",
                            register.name, paragraph_id
                        ));
                    }
                }
            }

            let generation = MirrorGenerationSettings {
                variant,
                lexical_copy_ceiling,
                min_length_ratio,
                max_length_ratio,
                concurrency,
                max_items,
                max_failures,
            };
            let generator_config =
                serde_json::to_vec(&generation).unwrap_or_else(|error| fail(error));
            let corpus_sha256 = sha256_hex(&corpus_bytes);
            let register_map_sha256 = sha256_hex(&register_bytes);
            let split_manifest_sha256 = corpus_sha256.clone();
            let extraction_prompt_sha256 = sha256_hex(prompts::CONTENT_MIRROR_SYSTEM.as_bytes());
            let drafter_prompt_sha256 = sha256_hex(prompts::DRAFTER_RENDER_SYSTEM.as_bytes());
            let generator_config_sha256 = sha256_hex(&generator_config);
            let backend_version = backend_version.or_else(|| match backend {
                BackendKind::Cli => {
                    Some(command_version(&claude_cmd).unwrap_or_else(|error| fail(error)))
                }
                BackendKind::Api => Some("anthropic-version:2023-06-01".to_string()),
            });
            let generator_contract_material = format!(
                "{}\0{extraction_prompt_sha256}\0{}\0{drafter_prompt_sha256}\0{generator_config_sha256}\0{}\0{model}\0{}",
                prompts::CONTENT_MIRROR_PROMPT_ID,
                prompts::DRAFTER_RENDER_PROMPT_ID,
                backend.as_str(),
                model_revision.as_deref().unwrap_or("")
            );
            let generator_contract_sha256 = sha256_hex(generator_contract_material.as_bytes());
            let run_material =
                format!("{corpus_sha256}\0{register_map_sha256}\0{generator_contract_sha256}");
            let run_id = format!("mirror_{}", &sha256_hex(run_material.as_bytes())[..24]);
            let manifest = MirrorRunManifest {
                schema_version: MIRROR_RUN_SCHEMA_VERSION,
                run_id,
                corpus_sha256,
                register_map_sha256,
                split_manifest_sha256,
                extraction_prompt_sha256,
                extraction_prompt_id: prompts::CONTENT_MIRROR_PROMPT_ID.to_string(),
                drafter_prompt_sha256,
                drafter_prompt_id: prompts::DRAFTER_RENDER_PROMPT_ID.to_string(),
                generator_config_sha256,
                generator_contract_sha256,
                backend: backend.as_str().to_string(),
                backend_version,
                model,
                model_revision,
                generation,
                created_at: Utc::now(),
            };
            let store = PairStore::open(&mirrors, manifest).unwrap_or_else(|error| fail(error));
            println!(
                "Prepared {} source rows and {} registers in {} (run {})",
                prepared.len(),
                register_map.registers.len(),
                mirrors.display(),
                store.manifest().run_id
            );
        }

        Commands::Generate {
            run,
            resume,
            register,
            allow_partial,
            claude_cmd,
            cli_effort,
            cli_timeout_secs,
        } => {
            let mirrors = run.join("mirrors");
            let store = PairStore::load_existing(&mirrors).unwrap_or_else(|error| fail(error));
            let status = store.status().unwrap_or_else(|error| fail(error));
            if status.total > 0 && !resume {
                fail("pair records already exist; pass --resume or choose a new run directory");
            }
            let manifest = store.manifest().clone();
            let source_path = mirrors.join("source-manifest.jsonl");
            let registers_path = mirrors.join("registers.json");
            verify_snapshot(
                &source_path,
                &manifest.split_manifest_sha256,
                "source manifest",
            );
            verify_snapshot(
                &registers_path,
                &manifest.register_map_sha256,
                "register map",
            );
            verify_embedded(
                prompts::CONTENT_MIRROR_SYSTEM.as_bytes(),
                &manifest.extraction_prompt_sha256,
                "content-mirror prompt",
            );
            verify_embedded(
                prompts::DRAFTER_RENDER_SYSTEM.as_bytes(),
                &manifest.drafter_prompt_sha256,
                "drafter-render prompt",
            );

            let corpus = load_prepared_corpus(&source_path).unwrap_or_else(|error| fail(error));
            let register_map = load_registers(&registers_path).unwrap_or_else(|error| fail(error));
            let selected = register_map
                .registers
                .iter()
                .filter(|candidate| {
                    register.as_ref().is_none_or(|requested| {
                        requested == &candidate.name || requested == &candidate.id.0
                    })
                })
                .collect::<Vec<_>>();
            if selected.is_empty() {
                fail(format!("requested register {register:?} was not found"));
            }

            let backend: Box<dyn MirrorBackend> = match manifest.backend.as_str() {
                "claude-cli" => {
                    let current_version =
                        command_version(&claude_cmd).unwrap_or_else(|error| fail(error));
                    if manifest.backend_version.as_deref() != Some(current_version.as_str()) {
                        fail(format!(
                            "Claude CLI version drift: run locked {:?}, current {:?}",
                            manifest.backend_version, current_version
                        ));
                    }
                    let mut client = CliRewriteClient::new()
                        .with_command(&claude_cmd)
                        .with_model(&manifest.model)
                        .with_timeout(Duration::from_secs(cli_timeout_secs));
                    if let Some(effort) = &cli_effort {
                        client = client.with_effort(effort);
                    }
                    Box::new(client)
                }
                "anthropic-api" => {
                    let key = std::env::var("ANTHROPIC_API_KEY")
                        .unwrap_or_else(|_| fail("ANTHROPIC_API_KEY is required for API runs"));
                    Box::new(RewriteClient::new(key).with_model(&manifest.model))
                }
                other => fail(format!("unsupported mirror backend {other:?}")),
            };

            let prompt_sha256 = combined_prompt_hash();
            let config = MirrorGenerationConfig {
                backend: manifest.backend.clone(),
                backend_version: manifest.backend_version.clone(),
                model: manifest.model.clone(),
                model_revision: manifest.model_revision.clone(),
                prompt_id: format!(
                    "{}+{}",
                    manifest.extraction_prompt_id, manifest.drafter_prompt_id
                ),
                prompt_sha256,
                generator_contract_sha256: manifest.generator_contract_sha256.clone(),
                run_config_sha256: manifest.generator_config_sha256.clone(),
                temperature: None,
                seed: None,
                variant: manifest.generation.variant,
                lexical_copy_ceiling: manifest.generation.lexical_copy_ceiling,
                min_length_ratio: manifest.generation.min_length_ratio,
                max_length_ratio: manifest.generation.max_length_ratio,
                concurrency: manifest.generation.concurrency,
                max_items: manifest.generation.max_items,
                max_failures: manifest.generation.max_failures,
                allow_partial,
            };

            let mut summaries = BTreeMap::new();
            for discovered in selected {
                info!(register = %discovered.name, "generating canonical mirror records");
                let summary = synthesize_mirror_records(
                    backend.as_ref(),
                    discovered,
                    &corpus,
                    &store,
                    &config,
                )
                .await
                .unwrap_or_else(|error| fail(error));
                summaries.insert(
                    discovered.id.0.clone(),
                    RegisterSummary {
                        requested: summary.requested,
                        created: summary.created,
                        already_present: summary.already_present,
                        rejected: summary.rejected,
                        failed: summary.failed,
                    },
                );
            }

            let status = store.status().unwrap_or_else(|error| fail(error));
            let pairs = store.list_pairs().unwrap_or_else(|error| fail(error));
            let mut pair_artifacts = Vec::with_capacity(pairs.len());
            for pair in &pairs {
                let relative_path = format!("pairs/{}.json", pair.pair_id);
                let pair_bytes = read(&mirrors.join(&relative_path));
                pair_artifacts.push(PairArtifact {
                    pair_id: pair.pair_id.clone(),
                    path: relative_path,
                    sha256: sha256_hex(&pair_bytes),
                });
            }
            let mut pair_material = Vec::new();
            for artifact in &pair_artifacts {
                pair_material.extend_from_slice(artifact.pair_id.as_bytes());
                pair_material.push(0);
                pair_material.extend_from_slice(artifact.path.as_bytes());
                pair_material.push(0);
                pair_material.extend_from_slice(artifact.sha256.as_bytes());
                pair_material.push(b'\n');
            }
            let run_manifest_bytes = read(&mirrors.join("run-manifest.json"));
            let generation_manifest = GenerationManifest {
                schema_version: 1,
                run_id: &manifest.run_id,
                run_manifest_sha256: sha256_hex(&run_manifest_bytes),
                generator_contract_sha256: &manifest.generator_contract_sha256,
                pair_set_sha256: sha256_hex(&pair_material),
                pair_count: status.total,
                pending_quality: status.pending_quality,
                needs_review: status.needs_review,
                accepted: status.accepted,
                rejected: status.rejected,
                registers: summaries,
                pairs: pair_artifacts,
            };
            let output =
                serde_json::to_vec_pretty(&generation_manifest).unwrap_or_else(|error| fail(error));
            atomic_write(&mirrors.join("generation-manifest.json"), &output)
                .unwrap_or_else(|error| fail(error));
            println!(
                "Generated {} canonical pairs ({} pending quality, {} rejected)",
                status.total, status.pending_quality, status.rejected
            );
        }

        Commands::Status { run } => {
            let store =
                PairStore::load_existing(run.join("mirrors")).unwrap_or_else(|error| fail(error));
            let status = store.status().unwrap_or_else(|error| fail(error));
            println!(
                "{}: {} pairs — {} pending quality, {} review, {} accepted, {} rejected",
                store.manifest().run_id,
                status.total,
                status.pending_quality,
                status.needs_review,
                status.accepted,
                status.rejected
            );
        }
    }
}
