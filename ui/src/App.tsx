import { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  BookOpenText,
  Boxes,
  Check,
  ChevronRight,
  Circle,
  ClipboardList,
  Clock3,
  Download,
  FileText,
  Gauge,
  Loader2,
  Map,
  MessageSquareText,
  Moon,
  PackageCheck,
  Play,
  Search,
  Sun,
  Terminal,
} from 'lucide-react';
import {
  fetchProject,
  fetchProjects,
  fetchRuns,
  saveSceneRegisters,
  startRun,
  type ProjectDetail,
  type ProjectSummary,
  type ReviewIssue,
  type RunProcess,
  type StoryCharacter,
  type StoryParagraph,
  type StoryScene,
  type StoryVersion,
} from './data/api.ts';
import {
  characters,
  issues,
  logs,
  paragraphs,
  registers,
  scenes,
  stages,
  type Paragraph,
  type PanelView,
  type Scene,
  type Stage,
  type StageStatus,
} from './data/demo.ts';

const viewLabels: Record<PanelView, string> = {
  run: 'Run',
  map: 'Map',
  draft: 'Draft',
  review: 'Review',
  packet: 'Packet',
};

const stageToView: Record<Stage['id'], PanelView> = {
  outlining: 'run',
  'story-map': 'map',
  drafting: 'draft',
  revision: 'draft',
  'test-reader': 'review',
  'targeted-revision': 'draft',
  'blind-review': 'review',
  complete: 'packet',
};

const frameOptions = [
  'auto',
  'action_procedural',
  'sci_fi',
  'cosmic_horror_weird',
  'detective_procedural',
  'speculative_literary',
  'heist_caper',
  'time_loop_puzzle',
  'first_contact',
  'folk_horror',
  'espionage_thriller',
  'legal_thriller',
  'gothic_romance',
  'survival_adventure',
  'social_satire',
];

const NEW_PROJECT_ID = '__new_story__';

type BackendMode = 'claude-cli' | 'backend-config';

const frameLabels: Record<string, string> = {
  auto: 'auto classify',
  action_procedural: 'action procedural',
  sci_fi: 'hard sf',
  cosmic_horror_weird: 'cosmic weird',
  detective_procedural: 'detective procedural',
  speculative_literary: 'speculative literary',
  heist_caper: 'heist caper',
  time_loop_puzzle: 'time-loop puzzle',
  first_contact: 'first contact',
  folk_horror: 'folk horror',
  espionage_thriller: 'espionage thriller',
  legal_thriller: 'legal thriller',
  gothic_romance: 'gothic romance',
  survival_adventure: 'survival adventure',
  social_satire: 'social satire',
};

const backendPresets = [
  {
    id: 'claude_cli',
    label: 'Claude CLI',
    path: '',
    snippet: `BackendConfig(
    backends: {"claude-cli": BackendEntry(client_type: ClaudeCli(command: None))},
    routes: [],
    default_backend: "claude-cli",
)`,
  },
  {
    id: 'claude_api',
    label: 'Claude API',
    path: 'backends/claude-api.ron',
    snippet: `BackendConfig(
    backends: {"claude-api": BackendEntry(client_type: ClaudeApi(api_key_env: "ANTHROPIC_API_KEY"))},
    routes: [],
    default_backend: "claude-api",
)`,
  },
  {
    id: 'openai_compatible',
    label: 'OpenAI compatible',
    path: 'backends/openai-compatible.ron',
    snippet: `BackendConfig(
    backends: {"openai": BackendEntry(client_type: OpenAiCompatibleApi(base_url: "https://api.openai.com/v1", api_key_env: Some("OPENAI_API_KEY")))},
    routes: [],
    default_backend: "openai",
)`,
  },
  {
    id: 'gpt55',
    label: 'GPT-5.5',
    path: 'backends/openai-gpt55.ron',
    snippet: `BackendConfig(
    backends: {"openai": BackendEntry(client_type: OpenAiCompatibleApi(base_url: "https://api.openai.com/v1", api_key_env: Some("OPENAI_API_KEY")))},
    routes: [RouteRule(model_prefix: "gpt-5.5", backend: "openai")],
    default_backend: "openai",
)`,
  },
  {
    id: 'gemini_compatible',
    label: 'Gemini compatible',
    path: 'backends/gemini-compatible.ron',
    snippet: `BackendConfig(
    backends: {"gemini": BackendEntry(client_type: OpenAiCompatibleApi(base_url: "https://generativelanguage.googleapis.com/v1beta/openai", api_key_env: Some("GEMINI_API_KEY")))},
    routes: [],
    default_backend: "gemini",
)`,
  },
  {
    id: 'hermes_together',
    label: 'Hermes via Together',
    path: 'backends/hermes-together.ron',
    snippet: `BackendConfig(
    backends: {"together": BackendEntry(client_type: TogetherApi(api_key_env: "TOGETHER_API_KEY"))},
    routes: [RouteRule(model_prefix: "hermes", backend: "together")],
    default_backend: "together",
)`,
  },
  {
    id: 'generic_cli',
    label: 'Generic CLI',
    path: 'backends/generic-cli.ron',
    snippet: `BackendConfig(
    backends: {"custom-cli": BackendEntry(client_type: CommandCli(command: "gemini", args: ["--prompt-from-stdin"]))},
    routes: [],
    default_backend: "custom-cli",
)`,
  },
];

const stageTone: Record<StageStatus, string> = {
  complete: 'var(--color-green-semantic)',
  running: 'var(--color-blue-accent)',
  blocked: 'var(--color-red-semantic)',
  queued: 'var(--color-text-secondary)',
};

const stageIcons: Record<StageStatus, typeof Circle> = {
  complete: Check,
  running: Loader2,
  blocked: AlertTriangle,
  queued: Circle,
};

function hasStoryVersions(paragraph: StoryParagraph | Paragraph): paragraph is StoryParagraph {
  return 'versions' in paragraph && Array.isArray(paragraph.versions);
}

function makeNewProjectPath() {
  const stamp = new Date().toISOString().slice(0, 16).replace(/[-:T]/g, '');
  return `runs/ui-story-${stamp}`;
}

function projectStageStatus(stage: Stage, project: ProjectSummary | undefined): StageStatus {
  if (!project) return stage.status;
  if (project.stage.toLowerCase() === 'complete') return 'complete';
  if (stage.id === 'outlining' && project.premise) return 'complete';
  if (stage.id === 'story-map' && project.paragraphCount > 0) return 'complete';
  if (stage.id === 'drafting' && project.paragraphCount > 0) return 'complete';
  if (stage.id === 'complete' && project.hasSubmission) return 'complete';
  if (stage.id === 'blind-review' && project.hasBlindReview) return 'complete';
  return 'queued';
}

function App() {
  const [activeView, setActiveView] = useState<PanelView>('run');
  const [activeStageId, setActiveStageId] = useState(stages[2].id);
  const [selectedIssueId, setSelectedIssueId] = useState('');
  const [targetLength, setTargetLength] = useState(5000);
  const [backendMode, setBackendMode] = useState<BackendMode>('claude-cli');
  const [backendConfigPath, setBackendConfigPath] = useState('backends/claude-api.ron');
  const [frame, setFrame] = useState('auto');
  const [skipRevision, setSkipRevision] = useState(false);
  const [skipTargetedRevision, setSkipTargetedRevision] = useState(false);
  const [darkMode, setDarkMode] = useState(false);
  const [query, setQuery] = useState('');
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [selectedProjectId, setSelectedProjectId] = useState<string>('');
  const [project, setProject] = useState<ProjectDetail | null>(null);
  const [projectError, setProjectError] = useState<string | null>(null);
  const [runProcesses, setRunProcesses] = useState<RunProcess[]>([]);
  const [newProjectPath, setNewProjectPath] = useState('runs/ui-new-story');
  const [premise, setPremise] = useState('A cartographer discovers their maps are being edited at night.');
  const [versionSelections, setVersionSelections] = useState<Record<string, number>>({});
  const [sceneRegisterOverrides, setSceneRegisterOverrides] = useState<Record<string, string>>({});

  const activeStage = stages.find((stage) => stage.id === activeStageId) ?? stages[0];
  const loadedScenes = project?.scenes ?? scenes;
  const loadedCharacters = project?.characters ?? characters;
  const loadedParagraphs = project?.paragraphs ?? paragraphs;
  const reviewIssues = useMemo<ReviewIssue[]>(() => {
    if (project) return project.editorIssues;
    return issues.map((issue) => ({
      id: issue.id,
      severity: issue.severity,
      paragraphs: [issue.paragraph],
      description: issue.description,
      agreementCount: 0,
      isStructural: issue.source.toLowerCase().includes('structural'),
    }));
  }, [project]);
  const selectedIssue = reviewIssues.find((issue) => issue.id === selectedIssueId) ?? reviewIssues[0] ?? null;
  const completeCount = stages.filter((stage) => stage.status === 'complete').length;
  const totalParagraphs = project?.paragraphs.length ?? scenes.reduce((sum, scene) => sum + scene.paragraphs, 0);
  const draftedWords = project?.wordCount ?? paragraphs.reduce((sum, paragraph) => sum + paragraph.words, 0);
  const selectedPacketText = useMemo(() => {
    if (!project?.paragraphs.length) return project?.submission || project?.storyText || '';
    return project.paragraphs
      .filter((paragraph) => !paragraph.isDisposable)
      .map((paragraph) => {
        const selectedNumber = versionSelections[paragraph.id] ?? paragraph.currentVersion;
        return paragraph.versions.find((version) => version.number === selectedNumber)?.text ?? paragraph.text;
      })
      .join('\n\n');
  }, [project, versionSelections]);

  useEffect(() => {
    fetchProjects()
      .then((items) => {
        setProjects(items);
        const preferred = items.find((item) => item.hasStory) ?? items[0];
        if (preferred) setSelectedProjectId(preferred.id);
      })
      .catch((error: Error) => setProjectError(error.message));
  }, []);

  useEffect(() => {
    if (!selectedProjectId || selectedProjectId === NEW_PROJECT_ID) return;
    setProjectError(null);
    const controller = new AbortController();
    fetchProject(selectedProjectId, controller.signal)
      .then((nextProject) => {
        setProject(nextProject);
        setFrame(nextProject.frameOverride || nextProject.frame || 'auto');
        setVersionSelections({});
        setSceneRegisterOverrides(Object.fromEntries(nextProject.scenes.map((scene) => [scene.id, scene.register])));
        setSelectedIssueId(nextProject.editorIssues[0]?.id ?? '');
      })
      .catch((error: Error) => {
        if (error.name !== 'AbortError') setProjectError(error.message);
      });
    return () => controller.abort();
  }, [selectedProjectId]);

  useEffect(() => {
    fetchRuns().then(setRunProcesses).catch(() => undefined);
    const interval = window.setInterval(() => {
      fetchRuns().then(setRunProcesses).catch(() => undefined);
    }, 2500);
    return () => window.clearInterval(interval);
  }, []);

  const filteredParagraphs = useMemo(() => {
    const normalized = query.trim().toLowerCase();
    if (!normalized) return loadedParagraphs;
    return loadedParagraphs.filter((paragraph) =>
      [paragraph.id, paragraph.scene, paragraph.register, paragraph.state, paragraph.text]
        .join(' ')
        .toLowerCase()
        .includes(normalized),
    );
  }, [loadedParagraphs, query]);

  const command = useMemo(() => {
    const flags = [
      'cargo run --quiet -- run',
      `--project ${newProjectPath}`,
      `--premise ${JSON.stringify(premise)}`,
      `--target-length ${targetLength}`,
      frame !== 'auto' ? `--frame ${frame}` : '',
      backendMode === 'claude-cli' ? '--claude-cli' : `--backends ${backendConfigPath}`,
      skipRevision ? '--skip-revision' : '',
      skipTargetedRevision ? '--skip-targeted-revision' : '',
      `--registers ${registers.slice(0, 6).join(',')}`,
    ].filter(Boolean);
    return flags.join(' \\\n  ');
  }, [backendConfigPath, backendMode, frame, newProjectPath, premise, skipRevision, skipTargetedRevision, targetLength]);

  const handleStartRun = async () => {
    const run = await startRun({
      project: newProjectPath,
      premise,
      frame,
      targetLength,
      backendMode,
      backendConfigPath,
      skipRevision,
      skipTargetedRevision,
      registers: Array.from(new Set([...registers.slice(0, 6), ...Object.values(sceneRegisterOverrides)])).join(','),
    });
    setRunProcesses((current) => [run, ...current]);
  };

  const handleSelectProject = (id: string) => {
    if (id === NEW_PROJECT_ID) {
      setSelectedProjectId(NEW_PROJECT_ID);
      setProject(null);
      setProjectError(null);
      setActiveStageId('outlining');
      setActiveView('run');
      setFrame('auto');
      setVersionSelections({});
      setSceneRegisterOverrides({});
      setSelectedIssueId('');
      setQuery('');
      setNewProjectPath(makeNewProjectPath());
      setPremise('');
      return;
    }
    setSelectedProjectId(id);
  };

  const handleSelectStage = (id: Stage['id']) => {
    setActiveStageId(id);
    setActiveView(stageToView[id]);
  };

  const handleSaveSceneRegisters = async () => {
    if (!project) return;
    const updated = await saveSceneRegisters(project.id, sceneRegisterOverrides);
    setProject(updated);
  };

  return (
    <div className={darkMode ? 'dark' : ''}>
      <div className="flex h-screen flex-col bg-[var(--color-bg)] text-[var(--color-text-primary)]">
      <TopBar activeView={activeView} onViewChange={setActiveView} darkMode={darkMode} setDarkMode={setDarkMode} />

      <main className="grid min-h-0 flex-1 grid-cols-1 grid-rows-[180px_minmax(0,1fr)_230px] overflow-hidden xl:grid-cols-[260px_minmax(0,1fr)_340px] xl:grid-rows-1">
        <StageRail
          stages={stages}
          activeStageId={activeStage.id}
          onSelectStage={handleSelectStage}
          completeCount={completeCount}
          projects={projects}
          selectedProjectId={selectedProjectId}
          onSelectProject={handleSelectProject}
        />

        <section className="min-w-0 overflow-hidden border-r border-[var(--color-border)]">
          {activeView === 'run' && (
            <RunDesk
              activeStage={activeStage}
              command={command}
              project={project}
              projectError={projectError}
              premise={premise}
              setPremise={setPremise}
              newProjectPath={newProjectPath}
              setNewProjectPath={setNewProjectPath}
              targetLength={targetLength}
              setTargetLength={setTargetLength}
              backendMode={backendMode}
              setBackendMode={setBackendMode}
              backendConfigPath={backendConfigPath}
              setBackendConfigPath={setBackendConfigPath}
              frame={frame}
              setFrame={setFrame}
              skipRevision={skipRevision}
              setSkipRevision={setSkipRevision}
              skipTargetedRevision={skipTargetedRevision}
              setSkipTargetedRevision={setSkipTargetedRevision}
              onStartRun={handleStartRun}
              runProcesses={runProcesses}
            />
          )}
          {activeView === 'map' && (
            <StoryMapView
              characters={loadedCharacters}
              project={project}
              sceneRegisterOverrides={sceneRegisterOverrides}
              scenes={loadedScenes}
              setSceneRegisterOverrides={setSceneRegisterOverrides}
              onSaveSceneRegisters={handleSaveSceneRegisters}
            />
          )}
          {activeView === 'draft' && (
            <DraftView
              query={query}
              setQuery={setQuery}
              filteredParagraphs={filteredParagraphs}
              project={project}
              versionSelections={versionSelections}
              setVersionSelections={setVersionSelections}
            />
          )}
          {activeView === 'review' && (
            <ReviewView
              project={project}
              issues={reviewIssues}
              selectedIssue={selectedIssue}
              selectedIssueId={selectedIssueId}
              setSelectedIssueId={setSelectedIssueId}
            />
          )}
          {activeView === 'packet' && <PacketView project={project} selectedPacketText={selectedPacketText} />}
        </section>

        <Inspector
          activeStage={activeStage}
          draftedWords={draftedWords}
          targetLength={targetLength}
          totalParagraphs={totalParagraphs}
          selectedIssue={selectedIssue}
          issueCount={reviewIssues.length}
          project={project}
        />
      </main>
      </div>
    </div>
  );
}

function TopBar({
  activeView,
  onViewChange,
  darkMode,
  setDarkMode,
}: {
  activeView: PanelView;
  onViewChange: (view: PanelView) => void;
  darkMode: boolean;
  setDarkMode: (value: boolean) => void;
}) {
  const nav: Array<{ id: PanelView; icon: typeof Circle }> = [
    { id: 'run', icon: Terminal },
    { id: 'map', icon: Map },
    { id: 'draft', icon: BookOpenText },
    { id: 'review', icon: ClipboardList },
    { id: 'packet', icon: PackageCheck },
  ];

  return (
    <header className="flex h-[50px] shrink-0 items-center justify-between border-b border-[var(--color-border)] px-5">
      <div className="flex items-center gap-3">
        <div className="flex size-6 items-center justify-center border border-[var(--color-border-strong)] bg-[var(--color-ink)] text-[10px] font-semibold text-white">
          H
        </div>
        <div>
          <h1 className="text-[15px] font-semibold leading-tight tracking-tight">HOLLER</h1>
          <div className="fine-print text-[var(--color-text-secondary)]">fiction pipeline control</div>
        </div>
      </div>

      <nav className="flex items-center border border-[var(--color-border)] bg-[var(--color-surface)]">
        {nav.map(({ id, icon: Icon }) => (
          <button
            key={id}
            onClick={() => onViewChange(id)}
            className={`flex h-8 items-center gap-2 border-r border-[var(--color-border)] px-3 text-[12px] last:border-r-0 ${
              activeView === id
                ? 'bg-[var(--color-bg)] text-[var(--color-text-primary)]'
                : 'text-[var(--color-text-secondary)] hover:bg-[var(--color-bg)]'
            }`}
            title={viewLabels[id]}
            type="button"
          >
            <Icon size={14} strokeWidth={1.8} />
            {viewLabels[id]}
          </button>
        ))}
      </nav>

      <div className="flex items-center gap-4">
        <div className="fine-print text-[var(--color-text-secondary)]">local artifacts</div>
        <button
          className="control flex h-8 items-center gap-2 px-3 text-[12px]"
          onClick={() => setDarkMode(!darkMode)}
          title="Toggle dark mode"
          type="button"
        >
          {darkMode ? <Sun size={14} /> : <Moon size={14} />}
          {darkMode ? 'Light' : 'Dark'}
        </button>
      </div>
    </header>
  );
}

function StageRail({
  stages: pipelineStages,
  activeStageId,
  onSelectStage,
  completeCount,
  projects,
  selectedProjectId,
  onSelectProject,
}: {
  stages: Stage[];
  activeStageId: string;
  onSelectStage: (id: Stage['id']) => void;
  completeCount: number;
  projects: ProjectSummary[];
  selectedProjectId: string;
  onSelectProject: (id: string) => void;
}) {
  const selectedProject = projects.find((item) => item.id === selectedProjectId);
  const projectCompleteCount = pipelineStages.filter((stage) => projectStageStatus(stage, selectedProject) === 'complete').length;

  return (
    <aside className="flex min-h-0 flex-col border-r border-[var(--color-border)] bg-[var(--color-surface)]">
      <div className="border-b border-[var(--color-border)] p-4">
        <div className="fine-print mb-2 text-[var(--color-text-secondary)]">project</div>
        <select
          className="control mb-2 h-8 w-full px-2 text-[12px]"
          onChange={(event) => onSelectProject(event.target.value)}
          value={selectedProjectId}
        >
          <option value={NEW_PROJECT_ID}>+ New story</option>
          {!projects.length && <option value="">No local projects found</option>}
          {projects.map((item) => (
            <option key={item.id} value={item.id}>
              {item.path}
            </option>
          ))}
        </select>
        <div className="truncate text-[13px] font-semibold">
          {selectedProjectId === NEW_PROJECT_ID ? 'New story draft' : selectedProject?.title ?? 'Demo project'}
        </div>
        <div className="mt-1 text-[12px] text-[var(--color-text-secondary)]">
          {selectedProjectId === NEW_PROJECT_ID
            ? 'ready to run'
            : `${projectCompleteCount} of ${pipelineStages.length} stages complete`}
        </div>
        {selectedProject && (
          <div className="mt-1 flex items-center gap-2 fine-print text-[var(--color-text-secondary)]">
            <span>{selectedProject.stage}</span>
            <span>{selectedProject.paragraphCount} paragraphs</span>
          </div>
        )}
        <div className="mt-3 h-1.5 bg-[rgba(26,26,26,0.1)]">
          <div
            className="h-full bg-[var(--color-blue-accent)]"
            style={{
              width: `${
                selectedProjectId === NEW_PROJECT_ID
                  ? 0
                  : ((selectedProject ? projectCompleteCount : completeCount) / stages.length) * 100
              }%`,
            }}
          />
        </div>
      </div>

      <div className="stage-grid flex-1 overflow-y-auto">
        {pipelineStages.map((stage, index) => {
          const status = projectStageStatus(stage, selectedProject);
          const Icon = stageIcons[status];
          const active = stage.id === activeStageId;
          return (
            <button
              key={stage.id}
              onClick={() => onSelectStage(stage.id)}
              className={`grid w-full grid-cols-[28px_1fr] gap-2 border-b border-[var(--color-border)] px-4 py-3 text-left ${
                active ? 'bg-[var(--color-bg)]' : 'hover:bg-[rgba(255,255,255,0.35)]'
              }`}
              type="button"
            >
              <div className="pt-0.5">
                <Icon
                  className={status === 'running' ? 'animate-spin' : ''}
                  color={stageTone[status]}
                  size={15}
                  strokeWidth={2}
                />
              </div>
              <div className="min-w-0">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[12px] font-semibold">{stage.label}</span>
                  <span className="font-mono text-[10px] text-[var(--color-text-secondary)]">
                    {String(index + 1).padStart(2, '0')}
                  </span>
                </div>
                <p className="mt-1 line-clamp-2 text-[11px] leading-snug text-[var(--color-text-secondary)]">
                  {stage.purpose}
                </p>
              </div>
            </button>
          );
        })}
      </div>
    </aside>
  );
}

function RunDesk({
  activeStage,
  command,
  project,
  projectError,
  premise,
  setPremise,
  newProjectPath,
  setNewProjectPath,
  targetLength,
  setTargetLength,
  backendMode,
  setBackendMode,
  backendConfigPath,
  setBackendConfigPath,
  frame,
  setFrame,
  skipRevision,
  setSkipRevision,
  skipTargetedRevision,
  setSkipTargetedRevision,
  onStartRun,
  runProcesses,
}: {
  activeStage: Stage;
  command: string;
  project: ProjectDetail | null;
  projectError: string | null;
  premise: string;
  setPremise: (value: string) => void;
  newProjectPath: string;
  setNewProjectPath: (value: string) => void;
  targetLength: number;
  setTargetLength: (value: number) => void;
  backendMode: BackendMode;
  setBackendMode: (value: BackendMode) => void;
  backendConfigPath: string;
  setBackendConfigPath: (value: string) => void;
  frame: string;
  setFrame: (value: string) => void;
  skipRevision: boolean;
  setSkipRevision: (value: boolean) => void;
  skipTargetedRevision: boolean;
  setSkipTargetedRevision: (value: boolean) => void;
  onStartRun: () => void;
  runProcesses: RunProcess[];
}) {
  const [activePresetId, setActivePresetId] = useState('claude_cli');
  const activePreset = backendPresets.find((preset) => preset.id === activePresetId) ?? backendPresets[0];
  const applyBackendPreset = (presetId: string) => {
    const preset = backendPresets.find((item) => item.id === presetId) ?? backendPresets[0];
    setActivePresetId(preset.id);
    if (preset.path) {
      setBackendMode('backend-config');
      setBackendConfigPath(preset.path);
    } else {
      setBackendMode('claude-cli');
    }
  };

  return (
    <div className="flex h-full flex-col overflow-hidden">
      <Toolbar title="Run Desk" icon={Terminal}>
        <IconButton icon={Play} label="Run" tone="green" onClick={onStartRun} />
      </Toolbar>

      <div className="grid min-h-0 flex-1 grid-cols-1 xl:grid-cols-[minmax(0,1fr)_320px]">
        <div className="overflow-y-auto p-5">
          <section className="mb-5 border border-[var(--color-border)] bg-[var(--color-bg)]">
            <SectionHeader label="Premise" meta="run_config.ron" />
            <div className="p-4">
              <textarea
                className="control min-h-[108px] w-full resize-none p-3 text-[13px] leading-relaxed"
                onChange={(event) => setPremise(event.target.value)}
                placeholder="Write the story seed or pitch here."
                value={premise}
              />
              <div className="mt-3 grid grid-cols-1 gap-3 lg:grid-cols-3">
                <Field label="Project">
                  <input
                    className="control h-8 w-full px-2 text-[12px]"
                    onChange={(event) => setNewProjectPath(event.target.value)}
                    value={newProjectPath}
                  />
                </Field>
                <Field label="Target words">
                  <input
                    className="control h-8 w-full px-2 text-[12px]"
                    max={10000}
                    min={1000}
                    onChange={(event) => setTargetLength(Number(event.target.value))}
                    type="number"
                    value={targetLength}
                  />
                </Field>
                <Field label="Frame">
                  <select
                    className="control h-8 w-full px-2 text-[12px]"
                    onChange={(event) => setFrame(event.target.value)}
                    value={frame}
                  >
                    {frameOptions.map((option) => (
                      <option key={option} value={option}>
                        {frameLabels[option] ?? option}
                      </option>
                    ))}
                  </select>
                </Field>
              </div>
            </div>
          </section>

          <section className="mb-5 border border-[var(--color-border)] bg-[var(--color-bg)]">
            <SectionHeader label="Command" meta={activeStage.label} />
            <pre className="m-0 overflow-x-auto border-b border-[var(--color-border)] bg-[var(--color-surface)] p-4 font-mono text-[12px] leading-relaxed text-[var(--color-text-primary)]">
              {command}
            </pre>
          <div className="grid grid-cols-1 divide-y divide-[var(--color-border)] lg:grid-cols-3 lg:divide-x lg:divide-y-0">
              <Field label="Backend">
                <select
                  className="control h-full min-h-[44px] w-full px-3 text-[12px]"
                  onChange={(event) => applyBackendPreset(event.target.value)}
                  value={activePresetId}
                >
                  {backendPresets.map((preset) => (
                    <option key={preset.id} value={preset.id}>
                      {preset.label}
                    </option>
                  ))}
                </select>
              </Field>
              <Toggle label="Skip revision" value={skipRevision} onChange={setSkipRevision} />
              <Toggle
                label="Skip targeted"
                value={skipTargetedRevision}
                onChange={setSkipTargetedRevision}
              />
            </div>
            {backendMode === 'backend-config' && (
              <div className="border-t border-[var(--color-border)] p-3">
                <div className="grid grid-cols-1 gap-3 lg:grid-cols-[minmax(0,1fr)_auto]">
                  <Field label="Backends file">
                    <input
                      className="control h-8 w-full px-2 text-[12px]"
                      onChange={(event) => setBackendConfigPath(event.target.value)}
                      value={backendConfigPath}
                    />
                  </Field>
                  <button
                    className="control mt-4 h-8 px-3 text-[12px] lg:mt-5"
                    onClick={() => navigator.clipboard?.writeText(activePreset.snippet)}
                    type="button"
                  >
                    Copy config
                  </button>
                </div>
                <pre className="mt-3 max-h-[160px] overflow-auto whitespace-pre-wrap bg-[var(--color-surface)] p-3 font-mono text-[11px] leading-5 text-[var(--color-text-secondary)]">
                  {activePreset.snippet}
                </pre>
              </div>
            )}
          </section>

          {activeStage.id === 'outlining' && project && (
            <section className="mb-5 border border-[var(--color-border)] bg-[var(--color-bg)]">
              <SectionHeader label="Outlining Artifacts" meta={project.path} />
              <div className="grid grid-cols-1 gap-4 p-4 lg:grid-cols-2">
                <ArtifactBlock title="run_config.ron" body={project.runConfigRaw} />
                <ArtifactBlock title="frame_decision.json" body={project.frameDecision || 'No frame decision artifact.'} />
                <ArtifactBlock title="story_map.ron" body={project.storyMapRaw} wide />
              </div>
            </section>
          )}

          <section className="border border-[var(--color-border)] bg-[var(--color-bg)]">
            <SectionHeader label="Event Stream" meta={project?.path ?? 'logs/api_calls.jsonl'} />
            <div className="divide-y divide-[var(--color-border)]">
              {(project?.logs.length ? project.logs : logs).map((entry) => (
                <div key={`${entry.time}-${entry.message}`} className="grid grid-cols-[72px_96px_1fr] px-4 py-2">
                  <span className="font-mono text-[11px] text-[var(--color-text-secondary)]">{entry.time}</span>
                  <span className="fine-print text-[var(--color-blue-accent)]">{entry.channel}</span>
                  <span className="text-[12px]">{entry.message}</span>
                </div>
              ))}
              {projectError && (
                <div className="px-4 py-3 text-[12px] text-[var(--color-red-semantic)]">{projectError}</div>
              )}
            </div>
          </section>
        </div>

        <aside className="border-t border-[var(--color-border)] bg-[var(--color-surface)] p-4 xl:border-l xl:border-t-0">
          <div className="fine-print mb-3 text-[var(--color-text-secondary)]">active local story</div>
          <div className="mb-5 border border-[var(--color-border)] bg-[var(--color-bg)] p-3">
            <div className="text-[13px] font-semibold">{project?.title ?? 'No project loaded'}</div>
            <p className="mt-2 line-clamp-4 text-[12px] text-[var(--color-text-secondary)]">
              {project?.premise ?? 'Select a project from the left rail to inspect local artifacts.'}
            </p>
            {project && (
              <div className="mt-3 grid grid-cols-2 gap-2 text-[11px]">
                <span className="font-mono">{project.wordCount} words</span>
                <span className="font-mono">{project.paragraphs.length} paragraphs</span>
              </div>
            )}
          </div>
          <div className="fine-print mb-3 text-[var(--color-text-secondary)]">spawned runs</div>
          <div className="mb-5 max-h-[150px] overflow-y-auto border border-[var(--color-border)] bg-[var(--color-bg)]">
            {runProcesses.length ? (
              runProcesses.map((run) => (
                <div key={run.id} className="border-b border-[var(--color-border)] p-2 last:border-b-0">
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate text-[11px] font-semibold">{run.project}</span>
                    <span className="fine-print text-[var(--color-blue-accent)]">{run.status}</span>
                  </div>
                  <pre className="mt-2 max-h-16 overflow-hidden whitespace-pre-wrap font-mono text-[10px] text-[var(--color-text-secondary)]">
                    {run.output || run.command}
                  </pre>
                </div>
              ))
            ) : (
              <div className="p-3 text-[12px] text-[var(--color-text-secondary)]">No UI-started runs yet.</div>
            )}
          </div>
          <div className="fine-print mb-3 text-[var(--color-text-secondary)]">register palette</div>
          <div className="flex flex-wrap gap-2">
            {registers.map((register) => (
              <span
                key={register}
                className="border border-[color-mix(in_srgb,var(--color-violet-register)_35%,var(--color-border))] bg-[color-mix(in_srgb,var(--color-violet-register)_7%,transparent)] px-2 py-1 font-mono text-[11px]"
              >
                {register}
              </span>
            ))}
          </div>
        </aside>
      </div>
    </div>
  );
}

function StoryMapView({
  characters: storyCharacters,
  project,
  sceneRegisterOverrides,
  scenes: storyScenes,
  setSceneRegisterOverrides,
  onSaveSceneRegisters,
}: {
  characters: Array<StoryCharacter | typeof characters[number]>;
  project: ProjectDetail | null;
  sceneRegisterOverrides: Record<string, string>;
  scenes: Array<StoryScene | Scene>;
  setSceneRegisterOverrides: (value: Record<string, string>) => void;
  onSaveSceneRegisters: () => void;
}) {
  return (
    <div className="flex h-full flex-col overflow-hidden">
      <Toolbar title="Story Map" icon={Map}>
        <IconButton icon={Check} label="Save Registers" onClick={onSaveSceneRegisters} />
      </Toolbar>

      <div className="grid min-h-0 flex-1 grid-cols-1 xl:grid-cols-[300px_minmax(0,1fr)]">
        <aside className="overflow-y-auto border-b border-[var(--color-border)] bg-[var(--color-surface)] p-4 xl:border-b-0 xl:border-r">
          <div className="fine-print mb-3 text-[var(--color-text-secondary)]">characters</div>
          <div className="space-y-3">
            {storyCharacters.map((character) => (
              <article key={character.name} className="border border-[var(--color-border)] bg-[var(--color-bg)] p-3">
                <div className="flex items-start justify-between gap-2">
                  <h2 className="text-[13px] font-semibold">{character.name}</h2>
                  <span className="fine-print text-[var(--color-text-secondary)]">
                    {'role' in character ? character.role : character.id}
                  </span>
                </div>
                <p className="mt-2 text-[12px] text-[var(--color-text-secondary)]">
                  {'want' in character ? character.want : character.personality}
                </p>
                <p className="mt-2 border-t border-[var(--color-border)] pt-2 font-mono text-[11px]">
                  {character.voice}
                </p>
              </article>
            ))}
          </div>
        </aside>

        <div className="overflow-y-auto p-6">
          <div className="story-map-lane">
            {storyScenes.map((scene, index) => {
              const sceneState = 'state' in scene ? scene.state : 'complete';
              const StatusIcon = stageIcons[sceneState];
              const role = 'role' in scene ? scene.role : scene.emotionalTarget || 'mapped';
              const beats = 'beats' in scene ? scene.beats : [scene.emotionalTarget].filter(Boolean);
              const paragraphCount = 'paragraphs' in scene ? scene.paragraphs : scene.paragraphIds.length;
              const selectedRegister = sceneRegisterOverrides[scene.id] ?? scene.register;
              return (
                <article
                  key={scene.id}
                  className="story-node grid grid-cols-1 border border-[var(--color-border)] bg-[var(--color-bg)] lg:grid-cols-[92px_1fr_190px]"
                >
                  <div className="border-b border-[var(--color-border)] p-4 lg:border-b-0 lg:border-r">
                    <div className="font-mono text-[12px] font-semibold">{scene.id}</div>
                    <div className="mt-1 text-[11px] text-[var(--color-text-secondary)]">
                      scene {index + 1}
                    </div>
                  </div>
                  <div className="p-4">
                    <div className="mb-2 flex items-center gap-2">
                      <StatusIcon color={stageTone[sceneState]} size={14} />
                      <span className="fine-print text-[var(--color-blue-accent)]">{role}</span>
                    </div>
                    <p className="text-[13px]">{scene.summary}</p>
                    <div className="mt-3 flex flex-wrap gap-2">
                      {beats.map((beat) => (
                        <span key={beat} className="bg-[var(--color-surface)] px-2 py-1 text-[11px]">
                          {beat}
                        </span>
                      ))}
                    </div>
                  </div>
                  <div className="border-t border-[var(--color-border)] p-4 lg:border-l lg:border-t-0">
                    <Field label="Register">
                      <select
                        className="control h-8 w-full px-2 text-[12px]"
                        onChange={(event) =>
                          setSceneRegisterOverrides({
                            ...sceneRegisterOverrides,
                            [scene.id]: event.target.value,
                          })
                        }
                        value={selectedRegister}
                      >
                        {registers.map((register) => (
                          <option key={register} value={register}>
                            {register}
                          </option>
                        ))}
                      </select>
                    </Field>
                    <Metric label="Paragraphs" value={paragraphCount ? String(paragraphCount) : 'mapped'} />
                    {'paragraphIds' in scene && scene.paragraphIds.length > 0 && (
                      <Metric label="Ids" value={scene.paragraphIds.slice(0, 3).join(', ')} />
                    )}
                  </div>
                </article>
              );
            })}
          </div>
          {!project && (
            <p className="mt-4 text-[12px] text-[var(--color-text-secondary)]">
              Select a local story to inspect and save real scene register assignments.
            </p>
          )}
        </div>
      </div>
    </div>
  );
}

function DraftView({
  query,
  setQuery,
  filteredParagraphs,
  project,
  versionSelections,
  setVersionSelections,
}: {
  query: string;
  setQuery: (value: string) => void;
  filteredParagraphs: Array<StoryParagraph | Paragraph>;
  project: ProjectDetail | null;
  versionSelections: Record<string, number>;
  setVersionSelections: (value: Record<string, number>) => void;
}) {
  const [selectedParagraphId, setSelectedParagraphId] = useState('');
  const [selectedVersionNumber, setSelectedVersionNumber] = useState<number | null>(null);
  const selectedParagraph =
    filteredParagraphs.find((paragraph) => paragraph.id === selectedParagraphId) ?? filteredParagraphs[0];
  const selectedVersions: StoryVersion[] =
    selectedParagraph && hasStoryVersions(selectedParagraph) && selectedParagraph.versions.length
      ? selectedParagraph.versions
      : selectedParagraph
        ? [
            {
              number: 1,
              text: selectedParagraph.text,
              source: selectedParagraph.state,
              timestamp: '',
              words: selectedParagraph.words,
            },
          ]
        : [];
  const selectedVersion =
    selectedVersions.find((version) => version.number === selectedVersionNumber) ?? selectedVersions.at(-1);
  const chosenVersionNumber = selectedParagraph
    ? versionSelections[selectedParagraph.id] ??
      (hasStoryVersions(selectedParagraph) ? selectedParagraph.currentVersion : 1)
    : null;

  useEffect(() => {
    if (!filteredParagraphs.length) {
      setSelectedParagraphId('');
      setSelectedVersionNumber(null);
      return;
    }
    if (!filteredParagraphs.some((paragraph) => paragraph.id === selectedParagraphId)) {
      const first = filteredParagraphs[0];
      setSelectedParagraphId(first.id);
      setSelectedVersionNumber('currentVersion' in first ? first.currentVersion : 1);
    }
  }, [filteredParagraphs, selectedParagraphId]);

  return (
    <div className="flex h-full flex-col overflow-hidden">
      <Toolbar title="Draft Ledger" icon={BookOpenText}>
        <div className="control flex h-8 w-[260px] items-center gap-2 px-2">
          <Search size={14} className="text-[var(--color-text-secondary)]" />
          <input
            className="min-w-0 flex-1 bg-transparent text-[12px] outline-none"
            onChange={(event) => setQuery(event.target.value)}
            placeholder="filter paragraphs"
            value={query}
          />
        </div>
      </Toolbar>

      <div className="grid min-h-0 flex-1 grid-cols-1 xl:grid-cols-[300px_minmax(0,1fr)_280px]">
        <div className="overflow-y-auto border-b border-[var(--color-border)] bg-[var(--color-surface)] p-4 xl:border-b-0 xl:border-r">
          <div className="fine-print mb-3 text-[var(--color-text-secondary)]">paragraphs</div>
          <div className="space-y-3">
            {filteredParagraphs.map((paragraph) => (
              <button
                key={paragraph.id}
                className={`block w-full border p-3 text-left ${
                  paragraph.id === selectedParagraph?.id
                    ? 'border-[var(--color-blue-accent)] bg-[var(--color-bg)]'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] hover:border-[var(--color-border-strong)]'
                }`}
                onClick={() => {
                  setSelectedParagraphId(paragraph.id);
                  setSelectedVersionNumber('currentVersion' in paragraph ? paragraph.currentVersion : 1);
                }}
                type="button"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-[12px] font-semibold">{paragraph.id}</span>
                  <span className="fine-print text-[var(--color-violet-register)]">{paragraph.register}</span>
                </div>
                <div className="mt-2 flex items-center justify-between gap-2 text-[11px] text-[var(--color-text-secondary)]">
                  <span>{paragraph.scene || 'unscened'}</span>
                  <span>{paragraph.words} words</span>
                </div>
                <div className="mt-2 flex items-center justify-between gap-2 text-[11px]">
                  <span className="text-[var(--color-text-secondary)]">
                    {'versionCount' in paragraph ? `${paragraph.versionCount} versions` : '1 version'}
                  </span>
                  {'currentVersion' in paragraph && versionSelections[paragraph.id] && (
                    <span className="text-[var(--color-green-semantic)]">chosen v{versionSelections[paragraph.id]}</span>
                  )}
                </div>
                <p className="mt-2 line-clamp-3 text-[12px] leading-relaxed text-[var(--color-text-secondary)]">
                  {paragraph.text}
                </p>
              </button>
            ))}
          </div>
        </div>

        <div className="min-w-0 overflow-y-auto p-6">
          <article className="mx-auto min-h-full max-w-[860px] border border-[var(--color-border)] bg-[var(--color-bg)]">
            <SectionHeader
              label={selectedParagraph?.id ?? 'No paragraph'}
              meta={selectedVersion ? `v${selectedVersion.number} ${selectedVersion.source}` : 'paragraphs/*.ron'}
            />
            <div className="p-5">
              {selectedParagraph ? (
                <>
                  <div className="mb-4 flex flex-wrap gap-2">
                    <span className="bg-[var(--color-surface)] px-2 py-1 font-mono text-[11px]">
                      {selectedParagraph.scene || 'unscened'}
                    </span>
                    <span className="bg-[var(--color-surface)] px-2 py-1 font-mono text-[11px]">
                      {selectedParagraph.register}
                    </span>
                    <span className="bg-[var(--color-surface)] px-2 py-1 font-mono text-[11px]">
                      {selectedVersion?.words ?? selectedParagraph.words} words
                    </span>
                    {hasStoryVersions(selectedParagraph) && (
                      <>
                        <span className="bg-[var(--color-surface)] px-2 py-1 font-mono text-[11px]">
                          current v{selectedParagraph.currentVersion}
                        </span>
                        <span className="bg-[var(--color-surface)] px-2 py-1 font-mono text-[11px]">
                          dialogue {selectedParagraph.isDialogue ? 'yes' : 'no'}
                        </span>
                        <span className="bg-[var(--color-surface)] px-2 py-1 font-mono text-[11px]">
                          disposable {selectedParagraph.isDisposable ? 'yes' : 'no'}
                        </span>
                      </>
                    )}
                  </div>
                  <p className="reader-text whitespace-pre-wrap">{selectedVersion?.text}</p>
                </>
              ) : (
                <p className="text-[13px] text-[var(--color-text-secondary)]">No paragraph artifacts found.</p>
              )}
            </div>
          </article>
        </div>

        <aside className="border-t border-[var(--color-border)] bg-[var(--color-surface)] xl:border-l xl:border-t-0">
          <SectionHeader label="Versions" meta={project?.path ?? 'paragraphs/*.ron'} />
          <div className="max-h-[45%] overflow-y-auto divide-y divide-[var(--color-border)]">
            {selectedVersions.map((version) => (
              <button
                key={version.number}
                className={`flex w-full items-center justify-between gap-3 px-4 py-3 text-left ${
                  selectedVersion?.number === version.number ? 'bg-[var(--color-bg)]' : 'hover:bg-[rgba(255,255,255,0.35)]'
                }`}
                onClick={() => setSelectedVersionNumber(version.number)}
                type="button"
              >
                <span className="min-w-0">
                  <span className="block truncate text-[12px]">{version.source}</span>
                  <span className="fine-print text-[var(--color-text-secondary)]">
                    {version.timestamp || `${version.words} words`}
                  </span>
                </span>
                <span className="font-mono text-[11px] text-[var(--color-text-secondary)]">v{version.number}</span>
              </button>
            ))}
          </div>
          {selectedParagraph && selectedVersion && (
            <div className="border-t border-[var(--color-border)] p-4">
              <button
                className="control flex h-8 w-full items-center justify-center gap-2 px-3 text-[12px] text-[var(--color-green-semantic)]"
                onClick={() =>
                  setVersionSelections({
                    ...versionSelections,
                    [selectedParagraph.id]: selectedVersion.number,
                  })
                }
                type="button"
              >
                <Check size={14} />
                Use v{selectedVersion.number} in packet
              </button>
              <div className="mt-3 text-[11px] text-[var(--color-text-secondary)]">
                Packet choice: {chosenVersionNumber ? `v${chosenVersionNumber}` : 'current version'}
              </div>
            </div>
          )}
        </aside>
      </div>
    </div>
  );
}

function ReviewView({
  project,
  issues: reviewIssues,
  selectedIssue,
  selectedIssueId,
  setSelectedIssueId,
}: {
  project: ProjectDetail | null;
  issues: ReviewIssue[];
  selectedIssue: ReviewIssue | null;
  selectedIssueId: string;
  setSelectedIssueId: (id: string) => void;
}) {
  return (
    <div className="flex h-full flex-col overflow-hidden">
      <Toolbar title="Review Triage" icon={ClipboardList} />

      <div className="grid min-h-0 flex-1 grid-cols-1 xl:grid-cols-[340px_minmax(0,1fr)]">
        <aside className="overflow-y-auto border-b border-[var(--color-border)] bg-[var(--color-surface)] xl:border-b-0 xl:border-r">
          {reviewIssues.map((issue) => (
            <button
              key={issue.id}
              onClick={() => setSelectedIssueId(issue.id)}
              className={`block w-full border-b border-[var(--color-border)] p-4 text-left ${
                selectedIssueId === issue.id ? 'bg-[var(--color-bg)]' : 'hover:bg-[rgba(255,255,255,0.35)]'
              }`}
              type="button"
            >
              <div className="flex items-center justify-between">
                <Severity severity={issue.severity} />
                <span className="font-mono text-[11px] text-[var(--color-text-secondary)]">
                  {issue.paragraphs.length ? `${issue.paragraphs.length} para` : 'global'}
                </span>
              </div>
              <p className="mt-2 line-clamp-4 text-[12px] leading-relaxed">{issue.description}</p>
              <div className="fine-print mt-2 text-[var(--color-text-secondary)]">
                {issue.isStructural ? 'structural' : 'prose'} · {issue.agreementCount || 1} reader
              </div>
            </button>
          ))}
          {!reviewIssues.length && (
            <div className="p-4 text-[12px] leading-relaxed text-[var(--color-text-secondary)]">
              No editor issues found for {project?.path ?? 'this project'}.
            </div>
          )}
        </aside>

        <div className="overflow-y-auto p-5">
          {selectedIssue ? (
            <article className="border border-[var(--color-border)] bg-[var(--color-bg)]">
              <SectionHeader
                label={selectedIssue.isStructural ? 'Structural issue' : 'Prose issue'}
                meta={selectedIssue.paragraphs.length ? selectedIssue.paragraphs.join(', ') : 'global'}
              />
              <div className="p-5">
                <div className="mb-4 flex flex-wrap items-center gap-2">
                  <Severity severity={selectedIssue.severity} />
                  <span className="bg-[var(--color-surface)] px-2 py-1 font-mono text-[11px]">
                    {selectedIssue.agreementCount || 1} reader agreement
                  </span>
                </div>
                <p className="max-w-[820px] text-[15px] leading-8">{selectedIssue.description}</p>
              </div>
            </article>
          ) : (
            <article className="border border-[var(--color-border)] bg-[var(--color-bg)] p-5 text-[13px] text-[var(--color-text-secondary)]">
              This story has no parsed editor issues. Open Packet for the raw review artifacts.
            </article>
          )}
        </div>
      </div>
    </div>
  );
}

function PacketView({
  project,
  selectedPacketText,
}: {
  project: ProjectDetail | null;
  selectedPacketText: string;
}) {
  const packetFiles = [
    { file: 'story.txt', meta: project ? `${project.wordCount} words` : 'demo preview', Icon: FileText },
    { file: 'blind_review.json', meta: project?.blindReview ? 'available' : 'not found', Icon: Gauge },
    { file: 'submission.md', meta: project?.submission ? 'available' : 'not found', Icon: PackageCheck },
  ];
  const packetText =
    selectedPacketText || project?.submission || project?.storyText || 'Select a completed project with story artifacts.';
  const exportPacket = () => {
    const blob = new Blob([packetText], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = `${project?.path.replaceAll('/', '-') ?? 'holler-packet'}.md`;
    anchor.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="flex h-full flex-col overflow-hidden">
      <Toolbar title="Submission Packet" icon={PackageCheck}>
        <IconButton icon={Download} label="Export" onClick={exportPacket} />
      </Toolbar>

      <div className="grid min-h-0 flex-1 grid-cols-1 xl:grid-cols-[290px_minmax(0,1fr)]">
        <aside className="border-b border-[var(--color-border)] bg-[var(--color-surface)] p-4 xl:border-b-0 xl:border-r">
          {packetFiles.map(({ file, meta, Icon }) => (
            <div key={file} className="mb-3 border border-[var(--color-border)] bg-[var(--color-bg)] p-3">
              <div className="flex items-center gap-2">
                <Icon size={14} />
                <span className="text-[12px] font-semibold">{file}</span>
              </div>
              <div className="fine-print mt-2 text-[var(--color-text-secondary)]">{meta}</div>
            </div>
          ))}
        </aside>

        <div className="overflow-y-auto p-6">
          <article className="mx-auto max-w-[860px] border border-[var(--color-border)] bg-[var(--color-bg)]">
            <div className="border-b border-[var(--color-border)] p-5">
              <div className="fine-print mb-2 text-[var(--color-text-secondary)]">story.txt</div>
              <h2 className="text-[22px] font-semibold tracking-tight">{project?.title ?? 'Demo story'}</h2>
              {project?.paragraphs.length ? (
                <div className="fine-print mt-2 text-[var(--color-green-semantic)]">
                  assembled from selected paragraph versions
                </div>
              ) : null}
            </div>
            <div className="reader-text whitespace-pre-wrap p-6">
              {packetText}
            </div>
          </article>
          {project?.blindReview && (
            <article className="mx-auto mt-5 max-w-[860px] border border-[var(--color-border)] bg-[var(--color-bg)]">
              <SectionHeader label="blind_review.json" meta="final reader output" />
              <pre className="m-0 max-h-[360px] overflow-auto whitespace-pre-wrap p-4 font-mono text-[11px] leading-5">
                {project.blindReview}
              </pre>
            </article>
          )}
        </div>
      </div>
    </div>
  );
}

function Inspector({
  activeStage,
  draftedWords,
  targetLength,
  totalParagraphs,
  selectedIssue,
  issueCount,
  project,
}: {
  activeStage: Stage;
  draftedWords: number;
  targetLength: number;
  totalParagraphs: number;
  selectedIssue: ReviewIssue | null;
  issueCount: number;
  project: ProjectDetail | null;
}) {
  return (
    <aside className="flex min-h-0 flex-col bg-[var(--color-bg)]">
      <div className="border-b border-[var(--color-border)] p-4">
        <div className="fine-print mb-2 text-[var(--color-text-secondary)]">inspector</div>
        <h2 className="text-[15px] font-semibold">{project?.title ?? activeStage.label}</h2>
        <p className="mt-1 text-[12px] text-[var(--color-text-secondary)]">
          {project?.premise || activeStage.purpose}
        </p>
      </div>

      <div className="grid grid-cols-2 border-b border-[var(--color-border)]">
        <MetricBlock icon={BookOpenText} label="Words" value={`${draftedWords}/${targetLength}`} />
        <MetricBlock icon={Boxes} label="Paragraphs" value={String(totalParagraphs)} />
        <MetricBlock icon={MessageSquareText} label="Issues" value={String(issueCount)} />
        <MetricBlock icon={Clock3} label="Stage" value={project?.stage ?? activeStage.status} />
      </div>

      <section className="border-b border-[var(--color-border)] p-4">
        <div className="fine-print mb-3 text-[var(--color-text-secondary)]">artifacts</div>
        <div className="space-y-2">
          {activeStage.artifacts.map((artifact) => (
            <div key={artifact} className="flex items-center justify-between text-[12px]">
              <span className="font-mono">{artifact}</span>
              <ChevronRight size={13} className="text-[var(--color-text-secondary)]" />
            </div>
          ))}
        </div>
      </section>

      <section className="min-h-0 flex-1 overflow-y-auto p-4">
        <div className="fine-print mb-3 text-[var(--color-text-secondary)]">current issue</div>
        {selectedIssue ? (
          <div className="border border-[var(--color-border)] bg-[var(--color-surface)] p-3">
            <Severity severity={selectedIssue.severity} />
            <p className="mt-3 line-clamp-6 text-[12px] leading-relaxed">{selectedIssue.description}</p>
          </div>
        ) : (
          <div className="border border-[var(--color-border)] bg-[var(--color-surface)] p-3 text-[12px] text-[var(--color-text-secondary)]">
            No issues for this story.
          </div>
        )}
      </section>
    </aside>
  );
}

function Toolbar({
  title,
  icon: Icon,
  children,
}: {
  title: string;
  icon: typeof Circle;
  children?: React.ReactNode;
}) {
  return (
    <div className="flex h-[49px] items-center justify-between border-b border-[var(--color-border)] px-4">
      <div className="flex items-center gap-2">
        <Icon size={16} />
        <h2 className="text-[14px] font-semibold">{title}</h2>
      </div>
      <div className="flex items-center gap-2">{children}</div>
    </div>
  );
}

function IconButton({
  icon: Icon,
  label,
  tone,
  onClick,
}: {
  icon: typeof Circle;
  label: string;
  tone?: 'green';
  onClick?: () => void;
}) {
  return (
    <button
      className={`control flex h-8 items-center gap-2 px-3 text-[12px] ${
        tone === 'green' ? 'text-[var(--color-green-semantic)]' : ''
      }`}
      onClick={onClick}
      title={label}
      type="button"
    >
      <Icon size={14} />
      {label}
    </button>
  );
}

function SectionHeader({ label, meta }: { label: string; meta: string }) {
  return (
    <div className="flex items-center justify-between border-b border-[var(--color-border)] px-4 py-2">
      <h3 className="text-[12px] font-semibold">{label}</h3>
      <span className="fine-print text-[var(--color-text-secondary)]">{meta}</span>
    </div>
  );
}

function ArtifactBlock({ title, body, wide }: { title: string; body: string; wide?: boolean }) {
  return (
    <article className={`border border-[var(--color-border)] bg-[var(--color-surface)] ${wide ? 'lg:col-span-2' : ''}`}>
      <SectionHeader label={title} meta={`${body.length.toLocaleString()} chars`} />
      <pre className="m-0 max-h-[340px] overflow-auto whitespace-pre-wrap p-3 font-mono text-[11px] leading-5 text-[var(--color-text-secondary)]">
        {body || 'Artifact not found.'}
      </pre>
    </article>
  );
}

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <label className="block">
      <span className="fine-print mb-1 block text-[var(--color-text-secondary)]">{label}</span>
      {children}
    </label>
  );
}

function Toggle({
  label,
  value,
  onChange,
}: {
  label: string;
  value: boolean;
  onChange: (value: boolean) => void;
}) {
  return (
    <button
      className="flex items-center justify-between px-4 py-3 text-left text-[12px] hover:bg-[var(--color-surface)]"
      onClick={() => onChange(!value)}
      type="button"
    >
      <span>{label}</span>
      <span
        className={`h-4 w-7 border ${
          value
            ? 'border-[var(--color-green-semantic)] bg-[color-mix(in_srgb,var(--color-green-semantic)_18%,transparent)]'
            : 'border-[var(--color-border-strong)]'
        }`}
      >
        <span
          className={`block size-3 bg-[var(--color-text-secondary)] transition-transform ${
            value ? 'translate-x-3 bg-[var(--color-green-semantic)]' : 'translate-x-0'
          }`}
        />
      </span>
    </button>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div className="mb-3 last:mb-0">
      <div className="fine-print text-[var(--color-text-secondary)]">{label}</div>
      <div className="mt-1 truncate text-[12px]">{value}</div>
    </div>
  );
}

function MetricBlock({ icon: Icon, label, value }: { icon: typeof Circle; label: string; value: string }) {
  return (
    <div className="border-r border-b border-[var(--color-border)] p-4 odd:border-r">
      <div className="mb-2 flex items-center gap-2 text-[var(--color-text-secondary)]">
        <Icon size={14} />
        <span className="fine-print">{label}</span>
      </div>
      <div className="font-mono text-[13px]">{value}</div>
    </div>
  );
}

function Severity({ severity }: { severity: ReviewIssue['severity'] }) {
  const color =
    severity === 'critical'
      ? 'var(--color-red-semantic)'
      : severity === 'major'
        ? 'var(--color-amber-semantic)'
        : 'var(--color-blue-accent)';
  return (
    <span
      className="inline-flex items-center border px-2 py-1 fine-print"
      style={{
        borderColor: `color-mix(in srgb, ${color} 35%, transparent)`,
        background: `color-mix(in srgb, ${color} 8%, transparent)`,
        color,
      }}
    >
      {severity}
    </span>
  );
}

export default App;
