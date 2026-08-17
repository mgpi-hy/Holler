export type ProjectSummary = {
  id: string;
  name: string;
  root: string;
  path: string;
  title: string;
  premise: string;
  stage: string;
  paragraphCount: number;
  hasStory: boolean;
  hasSubmission: boolean;
  hasBlindReview: boolean;
};

export type StoryVersion = {
  number: number;
  text: string;
  source: string;
  timestamp: string;
  words: number;
};

export type StoryParagraph = {
  id: string;
  scene: string;
  register: string;
  currentVersion: number;
  versionCount: number;
  isDialogue: boolean;
  isDisposable: boolean;
  state: string;
  words: number;
  text: string;
  versions: StoryVersion[];
};

export type StoryScene = {
  id: string;
  summary: string;
  register: string;
  emotionalTarget: string;
  paragraphIds: string[];
};

export type StoryCharacter = {
  id: string;
  name: string;
  personality: string;
  voice: string;
};

export type StoryLog = {
  time: string;
  channel: string;
  message: string;
};

export type ReviewIssue = {
  id: string;
  severity: 'critical' | 'major' | 'minor';
  paragraphs: string[];
  description: string;
  agreementCount: number;
  isStructural: boolean;
};

export type ProjectDetail = {
  id: string;
  path: string;
  title: string;
  premise: string;
  targetLength: number;
  stage: string;
  storyText: string;
  wordCount: number;
  submission: string;
  editorReport: string;
  blindReview: string;
  launchLog: string;
  runConfigRaw: string;
  storyMapRaw: string;
  frameDecision: string;
  frame: string;
  frameOverride: string;
  scenes: StoryScene[];
  characters: StoryCharacter[];
  paragraphs: StoryParagraph[];
  editorIssues: ReviewIssue[];
  logs: StoryLog[];
};

export type RunRequest = {
  project: string;
  premise: string;
  frame: string;
  targetLength: number;
  backendMode: string;
  backendConfigPath: string;
  skipRevision: boolean;
  skipTargetedRevision: boolean;
  registers: string;
};

export type RunProcess = {
  id: string;
  project: string;
  command: string;
  status: string;
  output: string;
  startedAt: string;
  finishedAt?: string;
  exitCode?: number;
};

async function json<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.error ?? `${response.status} ${response.statusText}`);
  }
  return response.json() as Promise<T>;
}

export function fetchProjects() {
  return json<ProjectSummary[]>('/api/projects');
}

export function fetchProject(id: string, signal?: AbortSignal) {
  return json<ProjectDetail>(`/api/projects/${encodeURIComponent(id)}`, { signal });
}

export function startRun(request: RunRequest) {
  return json<RunProcess>('/api/runs', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(request),
  });
}

export function fetchRuns() {
  return json<RunProcess[]>('/api/runs');
}

export function saveSceneRegisters(projectId: string, sceneRegisters: Record<string, string>) {
  return json<ProjectDetail>(`/api/projects/${encodeURIComponent(projectId)}/scene-registers`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ sceneRegisters }),
  });
}
