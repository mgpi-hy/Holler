use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::editor::aggregator::AggregatedIssue;
use crate::harness::HollerError;
use crate::integration::runner::RunConfig;
use crate::ledger::{Ledger, ParagraphIndex};
use crate::orchestrator::state_machine::PipelineState;
use crate::types::{ParagraphRecord, Severity, StoryMap, VersionSource};

pub const PROJECT_VIEW_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ProjectView {
    pub schema_version: u32,
    pub id: String,
    pub path: String,
    pub title: String,
    pub premise: String,
    pub target_length: u32,
    pub stage: String,
    pub story_text: String,
    pub word_count: usize,
    pub submission: String,
    pub editor_report: String,
    pub blind_review: String,
    pub launch_log: String,
    pub run_config_raw: String,
    pub story_map_raw: String,
    pub frame_decision: String,
    pub frame: String,
    pub frame_override: String,
    pub scenes: Vec<ProjectSceneView>,
    pub characters: Vec<ProjectCharacterView>,
    pub paragraphs: Vec<ProjectParagraphView>,
    pub editor_issues: Vec<ProjectIssueView>,
    pub logs: Vec<ProjectLogView>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ProjectSceneView {
    pub id: String,
    pub summary: String,
    pub register: String,
    pub emotional_target: String,
    pub paragraph_ids: Vec<String>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ProjectCharacterView {
    pub id: String,
    pub name: String,
    pub personality: String,
    pub voice: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ProjectParagraphView {
    pub id: String,
    pub scene: String,
    pub register: String,
    pub current_version: u32,
    pub version_count: usize,
    pub is_dialogue: bool,
    pub is_disposable: bool,
    pub state: String,
    pub words: usize,
    pub text: String,
    pub versions: Vec<ProjectVersionView>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ProjectVersionView {
    pub number: u32,
    pub text: String,
    pub source: String,
    pub timestamp: DateTime<Utc>,
    pub words: usize,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ProjectIssueView {
    pub id: String,
    pub severity: ProjectSeverityView,
    pub paragraphs: Vec<String>,
    pub description: String,
    pub agreement_count: usize,
    pub is_structural: bool,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ProjectSeverityView {
    Critical,
    Major,
    Minor,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ProjectLogView {
    pub time: String,
    pub channel: String,
    pub message: String,
}

pub async fn load_project_view(
    project_dir: &Path,
    display_path: &str,
) -> Result<ProjectView, HollerError> {
    let ledger = Ledger::new(project_dir);
    let story_map_path = project_dir.join("story_map.ron");
    let run_config_path = project_dir.join("run_config.ron");
    let (story_map_raw, story_map) = read_optional_ron::<StoryMap>(&story_map_path)?
        .map(|(raw, value)| (raw, Some(value)))
        .unwrap_or_default();
    let (run_config_raw, run_config) = read_optional_ron::<RunConfig>(&run_config_path)?
        .map(|(raw, value)| (raw, Some(value)))
        .unwrap_or_default();
    let index = ledger.load_paragraph_index().await?;
    validate_index(&index)?;
    let records = load_paragraph_records(project_dir, &index).await?;
    let paragraphs = records
        .iter()
        .map(paragraph_view)
        .collect::<Result<Vec<_>, _>>()?;

    let assembled = paragraphs
        .iter()
        .filter(|paragraph| !paragraph.is_disposable)
        .map(|paragraph| paragraph.text.as_str())
        .collect::<Vec<_>>()
        .join("\n\n");
    let persisted_story = read_optional_text(&project_dir.join("story.txt"))?;
    let story_text = if persisted_story.is_empty() {
        assembled
    } else {
        persisted_story
    };

    let paragraph_ids_by_scene: HashMap<String, Vec<String>> = index
        .scenes
        .iter()
        .map(|entry| {
            (
                entry.scene_id.to_string(),
                entry.paragraphs.iter().map(ToString::to_string).collect(),
            )
        })
        .collect();
    let scenes = story_map
        .as_ref()
        .map(|map| {
            map.scenes
                .iter()
                .map(|scene| ProjectSceneView {
                    id: scene.id.to_string(),
                    summary: scene.summary.clone(),
                    register: scene.register.clone(),
                    emotional_target: scene.emotional_target.clone(),
                    paragraph_ids: paragraph_ids_by_scene
                        .get(&scene.id.to_string())
                        .cloned()
                        .unwrap_or_default(),
                })
                .collect()
        })
        .unwrap_or_default();
    let characters = story_map
        .as_ref()
        .map(|map| {
            map.characters
                .iter()
                .map(|character| ProjectCharacterView {
                    id: character.id.to_string(),
                    name: character.name.clone(),
                    personality: character.personality.clone(),
                    voice: character.speech_patterns.clone(),
                })
                .collect()
        })
        .unwrap_or_default();

    let editor_issues =
        read_optional_ron::<Vec<AggregatedIssue>>(&project_dir.join("editor_issues.ron"))?
            .map(|(_, issues)| issues.into_iter().map(issue_view).collect())
            .unwrap_or_default();
    let logs = load_logs(&project_dir.join("logs/api_calls.jsonl"))?;
    let stage = read_optional_ron::<PipelineState>(&project_dir.join("pipeline_state.ron"))?
        .map(|(_, state)| format!("{:?}", state.stage))
        .unwrap_or_else(|| "Unknown".to_string());

    let title = story_map
        .as_ref()
        .map(|map| map.metadata.title.clone())
        .filter(|title| !title.is_empty())
        .unwrap_or_else(|| {
            project_dir
                .file_name()
                .and_then(|value| value.to_str())
                .unwrap_or(display_path)
                .to_string()
        });
    let premise = run_config
        .as_ref()
        .map(|config| config.premise_prompt.clone())
        .filter(|value| !value.is_empty())
        .or_else(|| story_map.as_ref().map(|map| map.metadata.premise.clone()))
        .unwrap_or_default();
    let target_length = run_config
        .as_ref()
        .map(|config| config.target_length)
        .or_else(|| story_map.as_ref().map(|map| map.metadata.target_length))
        .unwrap_or_default();
    let frame = run_config
        .as_ref()
        .map(|config| config.frame.as_str().to_string())
        .unwrap_or_default();
    let frame_override = run_config
        .as_ref()
        .and_then(|config| config.frame_override.as_ref())
        .map(|frame| frame.as_str().to_string())
        .unwrap_or_default();

    Ok(ProjectView {
        schema_version: PROJECT_VIEW_SCHEMA_VERSION,
        id: display_path.to_string(),
        path: display_path.to_string(),
        title,
        premise,
        target_length,
        stage,
        word_count: story_text.split_whitespace().count(),
        story_text,
        submission: read_optional_text(&project_dir.join("submission.md"))?,
        editor_report: read_optional_text(&project_dir.join("editor_report.md"))?,
        blind_review: read_optional_text(&project_dir.join("blind_review.json"))?,
        launch_log: read_optional_text(&project_dir.join("launch.log"))?,
        run_config_raw,
        story_map_raw,
        frame_decision: read_optional_text(&project_dir.join("frame_decision.json"))?,
        frame,
        frame_override,
        scenes,
        characters,
        paragraphs,
        editor_issues,
        logs,
    })
}

fn read_optional_ron<T: DeserializeOwned>(path: &Path) -> Result<Option<(String, T)>, HollerError> {
    if !path.exists() {
        return Ok(None);
    }
    let raw = std::fs::read_to_string(path)
        .map_err(|error| HollerError::Pipeline(format!("reading {}: {error}", path.display())))?;
    let value = ron::from_str(&raw)
        .map_err(|error| HollerError::Pipeline(format!("parsing {}: {error}", path.display())))?;
    Ok(Some((raw, value)))
}

fn read_optional_text(path: &Path) -> Result<String, HollerError> {
    if !path.exists() {
        return Ok(String::new());
    }
    std::fs::read_to_string(path)
        .map_err(|error| HollerError::Pipeline(format!("reading {}: {error}", path.display())))
}

fn validate_index(index: &ParagraphIndex) -> Result<(), HollerError> {
    let mut seen = HashSet::new();
    for id in index.scenes.iter().flat_map(|scene| &scene.paragraphs) {
        if !seen.insert(id.clone()) {
            return Err(HollerError::Pipeline(format!(
                "duplicate paragraph ID in paragraph index: {id}"
            )));
        }
    }
    Ok(())
}

async fn load_paragraph_records(
    project_dir: &Path,
    index: &ParagraphIndex,
) -> Result<Vec<ParagraphRecord>, HollerError> {
    let paragraphs_dir = project_dir.join("paragraphs");
    let mut by_id = HashMap::new();
    if paragraphs_dir.exists() {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(&paragraphs_dir)?
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| path.extension().and_then(|value| value.to_str()) == Some("ron"))
            .collect();
        paths.sort();
        for path in paths {
            let raw = std::fs::read_to_string(&path)?;
            let record: ParagraphRecord = ron::from_str(&raw).map_err(|error| {
                HollerError::Pipeline(format!("parsing {}: {error}", path.display()))
            })?;
            if by_id.insert(record.id.clone(), record).is_some() {
                return Err(HollerError::Pipeline(format!(
                    "duplicate paragraph record ID while reading {}",
                    path.display()
                )));
            }
        }
    }

    let mut ordered = Vec::new();
    for id in index.scenes.iter().flat_map(|scene| &scene.paragraphs) {
        let record = by_id.remove(id).ok_or_else(|| {
            HollerError::Pipeline(format!("paragraph index references missing record: {id}"))
        })?;
        ordered.push(record);
    }
    let mut orphans: Vec<_> = by_id.into_values().collect();
    orphans.sort_by_key(|record| record.id.to_string());
    ordered.extend(orphans);
    Ok(ordered)
}

fn paragraph_view(record: &ParagraphRecord) -> Result<ProjectParagraphView, HollerError> {
    let current = record
        .versions
        .iter()
        .find(|version| version.number == record.current_version)
        .ok_or_else(|| {
            HollerError::Pipeline(format!(
                "paragraph {} references missing current version {}",
                record.id, record.current_version
            ))
        })?;
    let versions = record
        .versions
        .iter()
        .map(|version| ProjectVersionView {
            number: version.number,
            text: version.text.clone(),
            source: version_source_label(&version.source),
            timestamp: version.timestamp,
            words: version.text.split_whitespace().count(),
        })
        .collect();
    Ok(ProjectParagraphView {
        id: record.id.to_string(),
        scene: record.scene_id.to_string(),
        register: record.register.clone(),
        current_version: record.current_version,
        version_count: record.versions.len(),
        is_dialogue: record.is_dialogue,
        is_disposable: record.is_disposable,
        state: version_source_label(&current.source),
        words: current.text.split_whitespace().count(),
        text: current.text.clone(),
        versions,
    })
}

fn version_source_label(source: &VersionSource) -> String {
    match source {
        VersionSource::Drafted => "Drafted".to_string(),
        VersionSource::Revised { lora, model } => {
            format!("Revised ({lora}, {model})")
        }
        VersionSource::EditorRewrite => "EditorRewrite".to_string(),
        VersionSource::Rollback { from_version } => format!("Rollback ({from_version})"),
    }
}

fn issue_view(issue: AggregatedIssue) -> ProjectIssueView {
    ProjectIssueView {
        id: issue.id.to_string(),
        severity: match issue.severity {
            Severity::Critical => ProjectSeverityView::Critical,
            Severity::Major => ProjectSeverityView::Major,
            Severity::Minor => ProjectSeverityView::Minor,
        },
        paragraphs: issue.paragraphs.iter().map(ToString::to_string).collect(),
        description: issue.description,
        agreement_count: issue.agreement_count,
        is_structural: issue.is_structural,
    }
}

fn load_logs(path: &Path) -> Result<Vec<ProjectLogView>, HollerError> {
    let raw = read_optional_text(path)?;
    let lines: Vec<&str> = raw.lines().filter(|line| !line.trim().is_empty()).collect();
    let start = lines.len().saturating_sub(80);
    Ok(lines[start..]
        .iter()
        .map(|line| {
            serde_json::from_str::<serde_json::Value>(line)
                .map(|value| ProjectLogView {
                    time: value
                        .get("timestamp")
                        .and_then(|value| value.as_str())
                        .and_then(|value| value.get(11..19))
                        .unwrap_or("")
                        .to_string(),
                    channel: value
                        .pointer("/context/module")
                        .or_else(|| value.pointer("/context/stage"))
                        .and_then(|value| value.as_str())
                        .unwrap_or("api")
                        .to_string(),
                    message: format!(
                        "{} -> {} tokens",
                        value
                            .pointer("/request/model")
                            .and_then(|value| value.as_str())
                            .unwrap_or("model"),
                        value
                            .pointer("/response/token_count/output")
                            .and_then(|value| value.as_u64())
                            .unwrap_or_default()
                    ),
                })
                .unwrap_or_else(|_| ProjectLogView {
                    time: String::new(),
                    channel: "log".to_string(),
                    message: line.chars().take(220).collect(),
                })
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ledger::{ParagraphIndex, SceneEntry};
    use crate::types::{
        Annotations, LoraId, ModelId, ParagraphId, Scene, SceneId, StoryMap, Version, VersionSource,
    };

    fn record(id: &str, scene: &str, text: &str, source: VersionSource) -> ParagraphRecord {
        ParagraphRecord {
            id: ParagraphId::from(id),
            scene_id: SceneId::from(scene),
            register: "default".to_string(),
            is_dialogue: false,
            is_disposable: false,
            annotations: Annotations {
                foreshadowing: vec![],
                motifs: vec![],
                purpose: "test".to_string(),
            },
            versions: vec![Version {
                number: 1,
                text: text.to_string(),
                source,
                timestamp: Utc::now(),
            }],
            current_version: 1,
        }
    }

    #[tokio::test]
    async fn typed_view_preserves_index_order_and_structured_versions() {
        let dir = tempfile::tempdir().unwrap();
        let ledger = Ledger::new(dir.path());
        ledger.init().await.unwrap();
        let mut story_map = StoryMap::default();
        story_map.metadata.title = "Typed view".to_string();
        story_map.scenes = vec![Scene {
            id: SceneId::from("scene"),
            summary: "summary with ) and Scene(fake)".to_string(),
            ..Scene::default()
        }];
        ledger.save_story_map(&story_map).await.unwrap();
        ledger
            .save_paragraph(&record("a", "scene", "second", VersionSource::Drafted))
            .await
            .unwrap();
        ledger
            .save_paragraph(&record(
                "z",
                "scene",
                "first",
                VersionSource::Revised {
                    lora: LoraId::from("adapter"),
                    model: ModelId::from("model"),
                },
            ))
            .await
            .unwrap();
        ledger
            .save_paragraph_index(&ParagraphIndex {
                scenes: vec![SceneEntry {
                    scene_id: SceneId::from("scene"),
                    paragraphs: vec![ParagraphId::from("z"), ParagraphId::from("a")],
                }],
            })
            .await
            .unwrap();

        let view = load_project_view(dir.path(), "runs/test").await.unwrap();

        assert_eq!(view.schema_version, 1);
        assert_eq!(view.story_text, "first\n\nsecond");
        assert_eq!(view.paragraphs[0].id, "z");
        assert_eq!(view.paragraphs[0].state, "Revised (adapter, model)");
        assert_eq!(view.scenes[0].summary, "summary with ) and Scene(fake)");
    }

    #[tokio::test]
    async fn missing_current_version_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let ledger = Ledger::new(dir.path());
        ledger.init().await.unwrap();
        let mut broken = record("broken", "scene", "text", VersionSource::Drafted);
        broken.current_version = 2;
        ledger.save_paragraph(&broken).await.unwrap();

        let error = load_project_view(dir.path(), "runs/test")
            .await
            .unwrap_err();
        assert!(error.to_string().contains("missing current version 2"));
    }
}
