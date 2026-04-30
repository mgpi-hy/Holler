export type StageId =
  | 'outlining'
  | 'story-map'
  | 'drafting'
  | 'revision'
  | 'test-reader'
  | 'targeted-revision'
  | 'blind-review'
  | 'complete';

export type StageStatus = 'complete' | 'running' | 'blocked' | 'queued';
export type IssueSeverity = 'major' | 'moderate' | 'minor';
export type PanelView = 'run' | 'map' | 'draft' | 'review' | 'packet';

export type Stage = {
  id: StageId;
  label: string;
  purpose: string;
  status: StageStatus;
  model: string;
  artifacts: string[];
};

export type Character = {
  name: string;
  role: string;
  want: string;
  voice: string;
};

export type Scene = {
  id: string;
  role: string;
  summary: string;
  register: string;
  paragraphs: number;
  state: StageStatus;
  beats: string[];
};

export type Paragraph = {
  id: string;
  scene: string;
  register: string;
  state: string;
  words: number;
  text: string;
};

export type Issue = {
  id: string;
  severity: IssueSeverity;
  source: string;
  paragraph: string;
  description: string;
  disposition: 'accept' | 'watch' | 'reject';
};

export type LogEntry = {
  time: string;
  channel: string;
  message: string;
};

export const stages: Stage[] = [
  {
    id: 'outlining',
    label: 'Outlining',
    purpose: 'Premise expansion, frame dispatch, story map seed',
    status: 'complete',
    model: 'claude-sonnet-4-6',
    artifacts: ['run_config.ron', 'frame_decision.json', 'story_map.ron'],
  },
  {
    id: 'story-map',
    label: 'Story Map',
    purpose: 'Validate spine, threads, motifs, scene payloads',
    status: 'complete',
    model: 'orchestrator',
    artifacts: ['story_map.ron'],
  },
  {
    id: 'drafting',
    label: 'Drafting',
    purpose: 'Scene-by-scene prose generation and dialogue integration',
    status: 'running',
    model: 'claude-sonnet-4-6',
    artifacts: ['paragraph_index.ron', 'paragraphs/*.ron'],
  },
  {
    id: 'revision',
    label: 'Revision',
    purpose: 'Register routing and voice pass',
    status: 'queued',
    model: 'qwen-lora-router',
    artifacts: ['registers.ron', 'api_calls.jsonl'],
  },
  {
    id: 'test-reader',
    label: 'Test Reader',
    purpose: 'Reader feedback aggregation',
    status: 'queued',
    model: 'reader ensemble',
    artifacts: ['editor_report.ron'],
  },
  {
    id: 'targeted-revision',
    label: 'Targeted Revision',
    purpose: 'Rewrite only flagged paragraphs',
    status: 'queued',
    model: 'claude-sonnet-4-6',
    artifacts: ['paragraph versions'],
  },
  {
    id: 'blind-review',
    label: 'Blind Review',
    purpose: 'Final coherence, ending, lexical audit',
    status: 'queued',
    model: 'blind reviewer ensemble',
    artifacts: ['blind_review.json'],
  },
  {
    id: 'complete',
    label: 'Complete',
    purpose: 'Export packet and submission card',
    status: 'queued',
    model: 'packet builder',
    artifacts: ['story.txt', 'system_card.md', 'submission.md'],
  },
];

export const characters: Character[] = [
  {
    name: 'Maren Voss',
    role: 'Protagonist',
    want: 'Prove the revised coastal maps are deliberate, not clerical drift.',
    voice: 'Controlled, technical, increasingly clipped under stress.',
  },
  {
    name: 'Elias Rook',
    role: 'Foil',
    want: 'Keep the harbor authority solvent by treating anomalies as policy.',
    voice: 'Warm, evasive, bureaucratic when cornered.',
  },
  {
    name: 'The Bay',
    role: 'Antagonist force',
    want: 'Make the shoreline legible only to people willing to pay its cost.',
    voice: 'Nonverbal recurrence: marks, tide sounds, wrong distances.',
  },
];

export const scenes: Scene[] = [
  {
    id: 's_001',
    role: 'Inciting',
    summary: 'Maren finds last night\'s shoreline edits in a locked atlas room.',
    register: 'content-heavy',
    paragraphs: 4,
    state: 'complete',
    beats: ['locked room', 'fresh ink', 'missing pier'],
  },
  {
    id: 's_002',
    role: 'Progressive complication',
    summary: 'The ferry follows the new map and arrives at a town that denies existing.',
    register: 'dense-extended',
    paragraphs: 6,
    state: 'running',
    beats: ['impossible arrival', 'official denial', 'first toll'],
  },
  {
    id: 's_003',
    role: 'Midpoint',
    summary: 'Elias admits the maps are updated by people who survived prior crossings.',
    register: 'dialogue',
    paragraphs: 5,
    state: 'queued',
    beats: ['confession', 'ledger reveal', 'reversal'],
  },
  {
    id: 's_004',
    role: 'Crisis',
    summary: 'Maren must decide whether to erase a neighborhood to save the harbor.',
    register: 'fragmented',
    paragraphs: 4,
    state: 'queued',
    beats: ['moral cost', 'storm surge', 'choice'],
  },
  {
    id: 's_005',
    role: 'Climax',
    summary: 'She redraws herself out of the official shoreline and makes the bay remember.',
    register: 'polysyllabic',
    paragraphs: 5,
    state: 'queued',
    beats: ['sacrifice', 'mechanism convergence', 'new coastline'],
  },
];

export const paragraphs: Paragraph[] = [
  {
    id: 'p_001',
    scene: 's_001',
    register: 'content-heavy',
    state: 'Drafted v1',
    words: 142,
    text: 'The atlas room had three locks and no windows, which was why Maren noticed the ink first: fresh iron-blue strokes still drying where yesterday the municipal pier had been.',
  },
  {
    id: 'p_002',
    scene: 's_001',
    register: 'content-heavy',
    state: 'Drafted v1',
    words: 118,
    text: 'She checked the checksum ledger, then the paper grain, then the tide table pinned above the cabinet. All three disagreed in different directions.',
  },
  {
    id: 'p_003',
    scene: 's_002',
    register: 'dense-extended',
    state: 'Drafting',
    words: 169,
    text: 'By noon the ferry had obeyed the new line exactly, passing through fog so geometrically placed it seemed ruled there, and came out beside a bell tower no county assessor had ever taxed.',
  },
  {
    id: 'p_004',
    scene: 's_003',
    register: 'dialogue',
    state: 'Planned',
    words: 0,
    text: 'Dialogue exchange queued: Maren confronts Elias with the missing pier and the harbor ledger.',
  },
];

export const issues: Issue[] = [
  {
    id: 'i_001',
    severity: 'major',
    source: 'Structural validator',
    paragraph: 's_004',
    description: 'Crisis choice is present in outline but not yet tied to the protagonist\'s original misbelief.',
    disposition: 'accept',
  },
  {
    id: 'i_002',
    severity: 'moderate',
    source: 'Lexical audit',
    paragraph: 'p_003',
    description: 'Potential overuse of map/cartographic terms in adjacent paragraphs; watch for monotony.',
    disposition: 'watch',
  },
  {
    id: 'i_003',
    severity: 'minor',
    source: 'Test reader',
    paragraph: 's_002',
    description: 'Town denial beat may be too subtle unless echoed by a concrete object.',
    disposition: 'accept',
  },
];

export const logs: LogEntry[] = [
  { time: '14:07:13', channel: 'runner', message: 'resumed project at runs/cartographer-1' },
  { time: '14:07:14', channel: 'drafting', message: 'loaded story_map.ron: 5 scenes, 24 planned paragraphs' },
  { time: '14:08:02', channel: 'loom', message: 'selected candidate 2 for scene s_002 paragraph 3' },
  { time: '14:08:19', channel: 'ledger', message: 'saved paragraphs/p_003.ron current_version=1' },
];

export const registers = [
  'dialogue',
  'fragmented',
  'parenthetical',
  'content-heavy',
  'extended',
  'polysyllabic',
  'lexically-rich',
  'cataloguing',
  'monosyllabic-functional',
  'exclamatory',
  'academic',
  'flat',
  'nominal',
  'interrogative-functional',
  'dense-extended',
];
