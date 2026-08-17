use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use clap::{Parser, Subcommand};

use holler_core::harness::backend_config::{BackendConfig, ClientType};
use holler_core::harness::{
    ClaudeCliClient, ClaudeClient, CommandCliClient, Harness, HollerError, Logger, ModelClient,
    OpenAiCompatibleClient, RetryClient, RoutingClient, TogetherClient,
};
use holler_core::integration::runner::{PipelineRunner, RunConfig};
use holler_core::ledger::Ledger;
use holler_core::loom::OpusSelector;
use holler_core::orchestrator::{Orchestrator, load_config};
use holler_core::types::{PipelineStage, RegisterMap};

#[derive(Parser)]
#[command(name = "holler", about = "AI fiction production pipeline")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Initialize a new story project
    New {
        /// Project directory path
        #[arg(short, long)]
        project: PathBuf,

        /// Path to config.ron file
        #[arg(short, long)]
        config: PathBuf,

        /// Remove an existing non-empty project directory before initialization.
        #[arg(long)]
        force: bool,
    },

    /// Run the full pipeline from current stage to completion
    Run {
        /// Project directory path
        #[arg(short, long)]
        project: PathBuf,

        /// Path to backends.ron configuration
        #[arg(short, long)]
        backends: Option<PathBuf>,

        /// Story premise prompt (required for new runs, loaded from
        /// saved state on resume)
        #[arg(long)]
        premise: Option<String>,

        /// Single-sentence Twilight-Zone-style pitch the genre classifier will
        /// route to a frame. When set, this is the canonical input for GHPC
        /// frame dispatch. If omitted, --premise is used as the pitch for
        /// backward compatibility.
        #[arg(long)]
        pitch: Option<String>,

        /// Optional frame override (action_procedural, chiang_hard_sf). When set,
        /// classifier is skipped; useful for manual control on judge-day.
        #[arg(long)]
        frame: Option<String>,

        /// Target story length in words (default: 5000 for new runs)
        #[arg(long)]
        target_length: Option<u32>,

        /// Use Claude CLI for all calls (Max subscription billing).
        /// Overrides --backends.
        #[arg(long)]
        claude_cli: bool,

        /// Skip the Revision (LoRA) stage, paragraphs stay in Drafted state.
        #[arg(long)]
        skip_revision: bool,

        /// Skip the TargetedRevision stage.
        #[arg(long)]
        skip_targeted_revision: bool,

        /// Comma-separated register names the outliner can assign to scenes.
        /// Defaults to the corpus-derived marked register palette: 16 base
        /// registers with non-empty stylometric signatures in
        /// `register_profiles.ron` (plus `dialogue` for HOLLER's special-cased
        /// dialogue path). The drafter's `append_stylometric_targets` consumes
        /// each register's feature ranges as hard targets. Pass the flag
        /// explicitly with a different list to override; pass `--registers
        /// default` to disable register-specific prompting (every scene gets
        /// "default"). The full set of 85 marked registers (including `-2`,
        /// `-3` variants and `neutral-N` variants with marked features) is
        /// available in register_profiles.ron and can be selected by name.
        #[arg(long, value_delimiter = ',',
              default_values_t = vec![
                  "dialogue".to_string(),
                  "fragmented".to_string(),
                  "parenthetical".to_string(),
                  "content-heavy".to_string(),
                  "extended".to_string(),
                  "polysyllabic".to_string(),
                  "lexically-rich".to_string(),
                  "cataloguing".to_string(),
                  "monosyllabic-functional".to_string(),
                  "monosyllabic-repetitive".to_string(),
                  "exclamatory".to_string(),
                  "academic".to_string(),
                  "flat".to_string(),
                  "nominal".to_string(),
                  "interrogative-functional".to_string(),
                  "dense-extended".to_string(),
              ])]
        registers: Vec<String>,

        /// Path to a beat template JSON (from holler_ml/beats/templates.py).
        /// Outliner plans scenes to hit the template's beat positions.
        #[arg(long)]
        beat_template_path: Option<PathBuf>,

        /// Path to a pacing profile JSON (PacingProfile shape). Outliner
        /// constrains scene planning to match this pacing shape.
        #[arg(long)]
        pacing_profile_path: Option<PathBuf>,
    },

    /// Run a specific pipeline stage
    RunStage {
        /// Project directory path
        #[arg(short, long)]
        project: PathBuf,

        /// Stage name (outlining, story-map, drafting, revision,
        /// test-reader, targeted-revision, blind-review)
        #[arg(short, long)]
        stage: String,

        /// Path to backends.ron configuration
        #[arg(short, long)]
        backends: Option<PathBuf>,

        /// Story premise (required if stage is outlining)
        #[arg(long)]
        premise: Option<String>,

        /// Target story length in words (default: 5000 for new runs)
        #[arg(long)]
        target_length: Option<u32>,

        /// Use Claude CLI for all calls (Max subscription billing)
        #[arg(long)]
        claude_cli: bool,
    },

    /// Resume an existing project from saved state
    Resume {
        /// Project directory path
        #[arg(short, long)]
        project: PathBuf,
    },

    /// Emit a schema-versioned JSON project view for the local UI.
    ProjectJson {
        /// Project directory path
        #[arg(short, long)]
        project: PathBuf,
    },

    /// Update scene registers through the typed Rust StoryMap schema.
    SetSceneRegisters {
        /// Project directory path
        #[arg(short, long)]
        project: PathBuf,
        /// JSON object mapping scene IDs to register names.
        #[arg(long)]
        updates_json: String,
    },

    /// Reconstruct pipeline state from paragraph records after missing/corrupt state.
    Recover {
        /// Project directory path
        #[arg(short, long)]
        project: PathBuf,
    },

    /// Show current pipeline status
    Status {
        /// Project directory path
        #[arg(short, long)]
        project: PathBuf,
    },

    /// Export the current story as plain text to stdout
    Export {
        /// Project directory path
        #[arg(short, long)]
        project: PathBuf,

        /// Append the editor report (aggregated issues from TestReader,
        /// artifact check, lexical audit, and ending reviewer) after
        /// the story text.
        #[arg(long)]
        with_issues: bool,
    },

    /// Build (or rebuild) the submission packet for a finished project:
    /// story.txt, system_card.md, submission.md. Idempotent — overwrites
    /// existing files.
    Packet {
        /// Project directory path
        #[arg(short, long)]
        project: PathBuf,
    },
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive("holler=info".parse().unwrap()),
        )
        .init();

    let cli = Cli::parse();

    if let Err(e) = run(cli).await {
        eprintln!("error: {}", e);
        std::process::exit(1);
    }
}

struct ProjectLock {
    _file: std::fs::File,
}

fn acquire_project_lock(project: &Path) -> Result<ProjectLock, HollerError> {
    std::fs::create_dir_all(project)?;
    let lock_path = project.join(".holler.lock");
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&lock_path)?;
    file.try_lock().map_err(|error| {
        HollerError::Pipeline(format!(
            "project '{}' is locked by another HOLLER writer: {error}",
            project.display()
        ))
    })?;
    Ok(ProjectLock { _file: file })
}

fn prepare_project_dir(project: &Path, force: bool) -> Result<(), HollerError> {
    if !project.exists() {
        return Ok(());
    }

    let metadata = std::fs::metadata(project)?;
    let nonempty = if metadata.is_dir() {
        std::fs::read_dir(project)?.next().transpose()?.is_some()
    } else {
        true
    };
    if !nonempty {
        return Ok(());
    }
    if !force {
        return Err(HollerError::Pipeline(format!(
            "project directory '{}' is not empty; choose a new path or pass --force to replace it",
            project.display()
        )));
    }

    if metadata.is_dir() {
        std::fs::remove_dir_all(project)?;
    } else {
        std::fs::remove_file(project)?;
    }
    Ok(())
}

async fn run(cli: Cli) -> Result<(), HollerError> {
    match cli.command {
        Command::New {
            project,
            config,
            force,
        } => {
            prepare_project_dir(&project, force)?;
            let _project_lock = acquire_project_lock(&project)?;
            let config = load_config(&config)?;
            let mut orch = Orchestrator::new(&project, config);
            orch.init_project().await?;
            println!("initialized project at {}", project.display());
            Ok(())
        }

        Command::Run {
            project,
            backends,
            premise,
            pitch,
            frame,
            target_length,
            claude_cli,
            skip_revision,
            skip_targeted_revision,
            registers,
            beat_template_path,
            pacing_profile_path,
        } => {
            let _project_lock = acquire_project_lock(&project)?;
            let cli_premise = premise.clone();
            let cli_pitch = pitch.clone();
            let mut orch = Orchestrator::resume(&project)?;

            // Parse --frame into FrameId, warn on unknown values.
            let frame_override = frame.map(|s| {
                let parsed = holler_core::frames::FrameId::parse(&s);
                if parsed.is_none() {
                    eprintln!(
                        "warning: unknown --frame value '{}', falling back to classifier",
                        s
                    );
                }
                parsed
            });

            // Load or build RunConfig
            let mut run_config =
                resolve_run_config(&project, premise, pitch, target_length, &orch)?;
            apply_run_cli_overrides(&mut run_config, cli_premise, cli_pitch, frame_override);
            if skip_revision {
                run_config.skip_revision = true;
            }
            if skip_targeted_revision {
                run_config.skip_targeted_revision = true;
            }
            if !registers.is_empty() {
                run_config.registers = registers;
            }
            if let Some(path) = beat_template_path {
                run_config.beat_template_path = Some(path.to_string_lossy().into_owned());
            }
            if let Some(path) = pacing_profile_path {
                run_config.pacing_profile_path = Some(path.to_string_lossy().into_owned());
            }
            run_config.save(&project)?;

            // Build pipeline infrastructure
            let backend_config = resolve_backend_config(backends.as_deref(), claude_cli)?;
            let runner = build_pipeline_runner(&project, &orch, &backend_config)?;

            println!("running pipeline from stage {:?}", orch.stage());
            runner.run(&mut orch, &run_config).await?;
            println!("pipeline complete");
            Ok(())
        }

        Command::RunStage {
            project,
            stage,
            backends,
            premise,
            target_length,
            claude_cli,
        } => {
            let _project_lock = acquire_project_lock(&project)?;
            let target = parse_stage(&stage)?;
            let mut orch = Orchestrator::resume(&project)?;

            let run_config = resolve_run_config(&project, premise, None, target_length, &orch)?;
            run_config.save(&project)?;

            let backend_config = resolve_backend_config(backends.as_deref(), claude_cli)?;
            let runner = build_pipeline_runner(&project, &orch, &backend_config)?;

            println!("running stage {:?}", target);
            runner
                .run_single_stage(&mut orch, &run_config, &target)
                .await?;
            println!("stage {:?} complete", target);
            Ok(())
        }

        Command::Resume { project } => {
            let orch = Orchestrator::resume(&project)?;
            let status = orch.status_summary();
            println!("resumed project at {}", project.display());
            print_status(&status);
            Ok(())
        }

        Command::ProjectJson { project } => {
            let display_path = project.to_string_lossy().replace('\\', "/");
            let view =
                holler_core::project_view::load_project_view(&project, &display_path).await?;
            serde_json::to_writer(std::io::stdout().lock(), &view)?;
            println!();
            Ok(())
        }

        Command::SetSceneRegisters {
            project,
            updates_json,
        } => {
            let _project_lock = acquire_project_lock(&project)?;
            let updates: HashMap<String, String> = serde_json::from_str(&updates_json)?;
            let ledger = Ledger::new(&project);
            let mut story_map = ledger
                .load_story_map()
                .await?
                .ok_or_else(|| HollerError::Pipeline("story_map.ron not found".to_string()))?;
            for (scene_id, register) in updates {
                if register.is_empty()
                    || register.len() > 128
                    || !register.bytes().all(|byte| {
                        byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.' | b':')
                    })
                {
                    return Err(HollerError::Pipeline(format!(
                        "invalid register name for scene {scene_id}: {register:?}"
                    )));
                }
                let scene = story_map
                    .scenes
                    .iter_mut()
                    .find(|scene| scene.id.to_string() == scene_id)
                    .ok_or_else(|| {
                        HollerError::Pipeline(format!("unknown scene ID: {scene_id}"))
                    })?;
                scene.register = register;
            }
            ledger.save_story_map(&story_map).await?;
            let display_path = project.to_string_lossy().replace('\\', "/");
            let view =
                holler_core::project_view::load_project_view(&project, &display_path).await?;
            serde_json::to_writer(std::io::stdout().lock(), &view)?;
            println!();
            Ok(())
        }

        Command::Recover { project } => {
            let _project_lock = acquire_project_lock(&project)?;
            let orch = Orchestrator::resume_from_ledger(&project).await?;
            orch.save_state().await?;
            println!(
                "recovered project state from ledger at {}",
                project.display()
            );
            print_status(&orch.status_summary());
            Ok(())
        }

        Command::Status { project } => {
            let orch = Orchestrator::resume(&project)?;
            let status = orch.status_summary();
            print_status(&status);
            Ok(())
        }

        Command::Export {
            project,
            with_issues,
        } => {
            let orch = Orchestrator::resume(&project)?;
            let text = orch.ledger().export_plain_text().await?;
            print!("{}", text);
            if with_issues {
                let issues = orch.load_aggregated_issues()?;
                let paragraph_ids = orch.ledger().paragraph_ids_in_order().await?;
                let report =
                    holler_core::editor::report::render_report(&issues, Some(&paragraph_ids));
                print!("\n\n---\n\n{}", report);
            }
            Ok(())
        }

        Command::Packet { project } => {
            let _project_lock = acquire_project_lock(&project)?;
            let orch = Orchestrator::resume(&project)?;
            let packet =
                holler_core::integration::submission::SubmissionPacket::build(&orch).await?;
            packet.write_all(orch.project_dir()).await?;
            println!(
                "wrote submission packet ({} words) to {}",
                packet.word_count,
                orch.project_dir().display()
            );
            Ok(())
        }
    }
}

// --- Infrastructure builders ---

/// Resolve RunConfig from CLI args or saved state.
/// On resume past outlining, the saved config is loaded.
/// For fresh runs, premise is required.
/// GHPC contest hard cap. Stories over 10K words are disqualified.
const MAX_TARGET_LENGTH: u32 = 10_000;

fn clamp_target_length(requested: u32) -> u32 {
    if requested > MAX_TARGET_LENGTH {
        tracing::warn!(
            requested,
            cap = MAX_TARGET_LENGTH,
            "target_length exceeds GHPC 10K cap; clamping"
        );
        MAX_TARGET_LENGTH
    } else {
        requested
    }
}

fn resolve_run_config(
    project_dir: &std::path::Path,
    premise: Option<String>,
    pitch: Option<String>,
    target_length: Option<u32>,
    orch: &Orchestrator,
) -> Result<RunConfig, HollerError> {
    let target_length = target_length.map(clamp_target_length);

    // Try loading saved config first (resume case)
    if let Ok(saved) = RunConfig::load(project_dir) {
        // CLI args override saved values if provided
        return Ok(RunConfig {
            premise_prompt: pitch.clone().or(premise).unwrap_or(saved.premise_prompt),
            target_length: target_length
                .unwrap_or_else(|| clamp_target_length(saved.target_length)),
            registers: saved.registers,
            pacing_profile_path: saved.pacing_profile_path,
            beat_template_path: saved.beat_template_path,
            skip_revision: saved.skip_revision,
            skip_targeted_revision: saved.skip_targeted_revision,
            pitch: saved.pitch,
            frame_override: saved.frame_override,
            frame: saved.frame,
        });
    }

    // Fresh run: either --pitch (canonical, GHPC submission input) or
    // --premise (backward-compat seed) must be provided. --pitch wins
    // when both set, since it's the new canonical input.
    let seed = pitch.clone().or(premise).ok_or_else(|| {
        if orch.stage() == &PipelineStage::Outlining {
            HollerError::Pipeline(
                "--pitch (or --premise) is required for new pipeline runs".to_string(),
            )
        } else {
            HollerError::Pipeline(
                "no saved run config found; provide --pitch (or --premise)".to_string(),
            )
        }
    })?;
    let premise = seed;

    Ok(RunConfig {
        premise_prompt: premise,
        target_length: target_length.unwrap_or(5000),
        registers: Vec::new(),
        pacing_profile_path: None,
        beat_template_path: None,
        skip_revision: false,
        skip_targeted_revision: false,
        pitch: String::new(),
        frame_override: None,
        frame: holler_core::frames::FrameId::default(),
    })
}

fn apply_run_cli_overrides(
    run_config: &mut RunConfig,
    premise: Option<String>,
    pitch: Option<String>,
    frame_override: Option<Option<holler_core::frames::FrameId>>,
) {
    // Canonical pitch: --pitch wins; --premise is backward-compat fallback.
    if let Some(resolved_pitch) = pitch.or(premise) {
        run_config.pitch = resolved_pitch;
    }
    if let Some(frame_override) = frame_override {
        run_config.frame_override = frame_override;
    }
}

/// Resolve BackendConfig from file, --claude-cli flag, or defaults.
fn resolve_backend_config(
    path: Option<&std::path::Path>,
    claude_cli: bool,
) -> Result<BackendConfig, HollerError> {
    if claude_cli {
        return Ok(BackendConfig::claude_cli_only());
    }

    if let Some(path) = path {
        return BackendConfig::load(path);
    }

    // Default: Claude CLI if no config specified
    Ok(BackendConfig::claude_cli_only())
}

/// Build the full PipelineRunner from config.
fn build_pipeline_runner(
    project_dir: &std::path::Path,
    orch: &Orchestrator,
    backend_config: &BackendConfig,
) -> Result<PipelineRunner, HollerError> {
    // Build routing client from backend config
    let mut router = RoutingClient::new(&backend_config.default_backend);

    for (name, entry) in &backend_config.backends {
        let client: Arc<dyn ModelClient> = match &entry.client_type {
            ClientType::ClaudeApi { api_key_env } => {
                let key = std::env::var(api_key_env).map_err(|_| {
                    HollerError::Pipeline(format!(
                        "environment variable '{}' not set \
                         (needed for backend '{}')",
                        api_key_env, name
                    ))
                })?;
                Arc::new(RetryClient::new(ClaudeClient::new(key)))
            }
            ClientType::ClaudeCli { command } => {
                let client = match command {
                    Some(cmd) => ClaudeCliClient::with_command(cmd.clone()),
                    None => ClaudeCliClient::new(),
                };
                Arc::new(RetryClient::new(client))
            }
            ClientType::CommandCli { command, args } => Arc::new(RetryClient::new(
                CommandCliClient::new(command.clone(), args.clone()),
            )),
            ClientType::TogetherApi { api_key_env } => {
                let key = std::env::var(api_key_env).map_err(|_| {
                    HollerError::Pipeline(format!(
                        "environment variable '{}' not set \
                         (needed for backend '{}')",
                        api_key_env, name
                    ))
                })?;
                Arc::new(RetryClient::new(TogetherClient::new(key)))
            }
            ClientType::OpenAiCompatibleApi {
                base_url,
                api_key_env,
            } => {
                let key = api_key_env
                    .as_ref()
                    .map(|env| {
                        std::env::var(env).map_err(|_| {
                            HollerError::Pipeline(format!(
                                "environment variable '{}' not set \
                                 (needed for backend '{}')",
                                env, name
                            ))
                        })
                    })
                    .transpose()?;
                Arc::new(RetryClient::new(OpenAiCompatibleClient::new(
                    base_url.clone(),
                    key,
                )))
            }
        };
        router.register_backend(name.clone(), client);
    }

    for rule in &backend_config.routes {
        router.add_route(rule.model_prefix.clone(), rule.backend.clone());
    }

    // Create logger in project's logs/ directory
    let log_dir = project_dir.join("logs");
    std::fs::create_dir_all(&log_dir)?;
    let logger = Logger::new(log_dir.join("api_calls.jsonl"));

    // Create harness wrapping the routing client
    let harness = Arc::new(Harness::new(Arc::new(router), logger, 10));

    // Create Opus selector using the author model from pipeline config
    let config = orch.config().clone();
    let selector: Arc<dyn holler_core::loom::Selector> = Arc::new(OpusSelector::new(
        Arc::clone(&harness),
        config.models.author.clone(),
    ));

    // Load register map (empty for claude-only testing)
    let register_map = load_register_map(project_dir);

    Ok(PipelineRunner::new(harness, selector, register_map))
}

/// Load RegisterMap from project directory, or return empty map
/// if no registers.ron exists (claude-only testing mode).
fn load_register_map(project_dir: &std::path::Path) -> RegisterMap {
    let path = project_dir.join("registers.ron");
    if path.exists() {
        match std::fs::read_to_string(&path) {
            Ok(raw) => match ron::from_str(&raw) {
                Ok(map) => return map,
                Err(e) => {
                    eprintln!("warning: failed to parse {}: {}", path.display(), e);
                }
            },
            Err(e) => {
                eprintln!("warning: failed to read {}: {}", path.display(), e);
            }
        }
    }

    // No registers = claude-only mode (Revisor keeps originals)
    RegisterMap {
        registers: HashMap::new(),
    }
}

fn print_status(status: &holler_core::orchestrator::PipelineStatus) {
    println!("stage:    {:?}", status.stage);
    println!("chunks:   {} total", status.total_chunks);
    println!("pending:  {}", status.pending_chunks);
    println!("skipped:  {}", status.skipped_chunks);
    println!("complete: {}", if status.complete { "yes" } else { "no" });
}

fn parse_stage(s: &str) -> Result<PipelineStage, HollerError> {
    match s.to_lowercase().as_str() {
        "outlining" => Ok(PipelineStage::Outlining),
        "story-map" | "storymap" => Ok(PipelineStage::StoryMapConstruction),
        "drafting" => Ok(PipelineStage::Drafting),
        "revision" => Ok(PipelineStage::Revision),
        "test-reader" | "testreader" => Ok(PipelineStage::TestReader),
        "targeted-revision" | "targetedrevision" => Ok(PipelineStage::TargetedRevision),
        "blind-review" | "blindreview" => Ok(PipelineStage::BlindReview),
        _ => Err(HollerError::Pipeline(format!("unknown stage: {}", s))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use holler_core::frames::FrameId;

    fn run_config() -> RunConfig {
        RunConfig {
            premise_prompt: "saved premise".to_string(),
            target_length: 5000,
            registers: vec!["dialogue".to_string()],
            pacing_profile_path: None,
            beat_template_path: None,
            skip_revision: false,
            skip_targeted_revision: false,
            pitch: "saved pitch".to_string(),
            frame_override: Some(FrameId::SciFi),
            frame: FrameId::SciFi,
        }
    }

    #[test]
    fn run_cli_overrides_preserve_saved_pitch_and_frame_when_absent() {
        let mut config = run_config();

        apply_run_cli_overrides(&mut config, None, None, None);

        assert_eq!(config.pitch, "saved pitch");
        assert_eq!(config.frame_override, Some(FrameId::SciFi));
    }

    #[test]
    fn run_cli_overrides_use_pitch_before_premise_and_frame_when_present() {
        let mut config = run_config();

        apply_run_cli_overrides(
            &mut config,
            Some("premise fallback".to_string()),
            Some("explicit pitch".to_string()),
            Some(Some(FrameId::HeistCaper)),
        );

        assert_eq!(config.pitch, "explicit pitch");
        assert_eq!(config.frame_override, Some(FrameId::HeistCaper));
    }

    #[test]
    fn new_refuses_a_nonempty_project_without_force() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("story_map.ron"), "stale").unwrap();

        let result = prepare_project_dir(dir.path(), false);

        assert!(
            matches!(result, Err(HollerError::Pipeline(message)) if message.contains("not empty"))
        );
        assert!(dir.path().join("story_map.ron").exists());
    }

    #[test]
    fn forced_new_clears_the_existing_project_before_initialization() {
        let parent = tempfile::tempdir().unwrap();
        let project = parent.path().join("story");
        std::fs::create_dir_all(project.join("paragraphs")).unwrap();
        std::fs::write(project.join("paragraphs/stale.ron"), "stale").unwrap();

        prepare_project_dir(&project, true).unwrap();

        assert!(!project.exists());
    }

    #[test]
    fn project_lock_rejects_a_second_writer() {
        let project = tempfile::tempdir().unwrap();
        let first = acquire_project_lock(project.path()).unwrap();

        let second = acquire_project_lock(project.path());

        assert!(
            matches!(second, Err(HollerError::Pipeline(message)) if message.contains("locked"))
        );
        drop(first);
        acquire_project_lock(project.path()).unwrap();
    }

    #[test]
    fn recover_command_is_explicitly_available() {
        let cli = Cli::try_parse_from(["holler", "recover", "--project", "story"]).unwrap();
        assert!(
            matches!(cli.command, Command::Recover { project } if project.as_path() == Path::new("story"))
        );
    }

    #[test]
    fn project_json_command_is_available_for_schema_aware_ui_reads() {
        let cli = Cli::try_parse_from(["holler", "project-json", "--project", "story"]).unwrap();
        assert!(
            matches!(cli.command, Command::ProjectJson { project } if project.as_path() == Path::new("story"))
        );
    }

    #[test]
    fn scene_register_updates_are_a_typed_rust_command() {
        let cli = Cli::try_parse_from([
            "holler",
            "set-scene-registers",
            "--project",
            "story",
            "--updates-json",
            r#"{"scene-1":"dialogue"}"#,
        ])
        .unwrap();
        assert!(matches!(cli.command, Command::SetSceneRegisters { .. }));
    }
}
