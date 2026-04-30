import { createServer } from 'node:http';
import { readdir, readFile, stat, writeFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { randomUUID } from 'node:crypto';

const repoRoot = path.resolve(process.cwd(), '..');
const port = Number(process.env.HOLLER_UI_API_PORT || 8787);
const runProcesses = new Map();

function send(res, status, body) {
  res.writeHead(status, {
    'content-type': 'application/json; charset=utf-8',
    'access-control-allow-origin': '*',
    'access-control-allow-methods': 'GET,POST,OPTIONS',
    'access-control-allow-headers': 'content-type',
  });
  res.end(JSON.stringify(body));
}

function decodeRonString(value = '') {
  return value
    .replace(/\\'/g, "'")
    .replace(/\\"/g, '"')
    .replace(/\\n/g, '\n')
    .replace(/\\t/g, '\t')
    .replace(/\\\\/g, '\\');
}

function matchString(raw, key) {
  const match = raw.match(new RegExp(`${key}:\\s*"((?:\\\\.|[^"\\\\])*)"`));
  return match ? decodeRonString(match[1]) : '';
}

function matchWord(raw, key) {
  return raw.match(new RegExp(`${key}:\\s*([A-Za-z][A-Za-z0-9_]*)`))?.[1] ?? '';
}

function normalizeFrame(value) {
  if (!value || value === 'None') return '';
  const map = {
    BebopRatfic: 'action_procedural',
    SciFi: 'sci_fi',
    CosmicHorrorWeird: 'cosmic_horror_weird',
    DetectiveProcedural: 'detective_procedural',
    SpeculativeLiterary: 'speculative_literary',
    HeistCaper: 'heist_caper',
    TimeLoopPuzzle: 'time_loop_puzzle',
    FirstContact: 'first_contact',
    FolkHorror: 'folk_horror',
    EspionageThriller: 'espionage_thriller',
  };
  return map[value] ?? value;
}

function matchFrame(raw, key) {
  return (
    raw.match(new RegExp(`${key}:\\s*Some\\(([A-Za-z][A-Za-z0-9_]*)\\)`))?.[1] ??
    raw.match(new RegExp(`${key}:\\s*([A-Za-z][A-Za-z0-9_]*)`))?.[1] ??
    ''
  );
}

function words(text) {
  return text.trim() ? text.trim().split(/\s+/).length : 0;
}

async function safeRead(file, fallback = '') {
  try {
    return await readFile(file, 'utf8');
  } catch {
    return fallback;
  }
}

async function listFiles(dir) {
  try {
    return await readdir(dir);
  } catch {
    return [];
  }
}

async function listProjects() {
  const roots = ['runs', 'stories'];
  const projects = [];

  for (const root of roots) {
    const rootPath = path.join(repoRoot, root);
    for (const name of await listFiles(rootPath)) {
      const projectPath = path.join(rootPath, name);
      const info = await stat(projectPath).catch(() => null);
      if (!info?.isDirectory()) continue;

      const hasRunConfig = existsSync(path.join(projectPath, 'run_config.ron'));
      const hasStoryMap = existsSync(path.join(projectPath, 'story_map.ron'));
      const hasStory = existsSync(path.join(projectPath, 'story.txt'));
      const hasParagraphs = existsSync(path.join(projectPath, 'paragraphs'));
      if (!hasRunConfig && !hasStoryMap && !hasStory && !hasParagraphs) continue;

      const runConfig = await safeRead(path.join(projectPath, 'run_config.ron'));
      const storyMap = await safeRead(path.join(projectPath, 'story_map.ron'));
      const pipelineState = await safeRead(path.join(projectPath, 'pipeline_state.ron'));
      const paragraphCount = (await listFiles(path.join(projectPath, 'paragraphs'))).filter((file) =>
        /\.(ron|json)$/.test(file),
      ).length;
      const title = matchString(storyMap, 'title') || name;
      const premise = matchString(runConfig, 'premise_prompt') || matchString(storyMap, 'premise');
      const stage = matchWord(pipelineState, 'stage') || (hasStory ? 'Complete' : 'Unknown');

      projects.push({
        id: `${root}/${name}`,
        name,
        root,
        path: `${root}/${name}`,
        title,
        premise,
        stage,
        paragraphCount,
        hasStory,
        hasSubmission: existsSync(path.join(projectPath, 'submission.md')),
        hasBlindReview: existsSync(path.join(projectPath, 'blind_review.json')),
      });
    }
  }

  return projects.sort((a, b) => a.path.localeCompare(b.path));
}

function parseParagraph(raw, file) {
  const id = raw.match(/id:\s*ParagraphId\("([^"]+)"\)/)?.[1] ?? path.basename(file, path.extname(file));
  const scene = raw.match(/scene_id:\s*SceneId\("([^"]+)"\)/)?.[1] ?? '';
  const register = matchString(raw, 'register') || 'default';
  const currentVersion = Number(raw.match(/current_version:\s*(\d+)/)?.[1] ?? 1);
  const versions = [];
  const versionRe =
    /Version\(\s*number:\s*(\d+),\s*text:\s*"((?:\\.|[^"\\])*)",\s*source:\s*([A-Za-z_][A-Za-z0-9_]*),\s*timestamp:\s*"([^"]*)"/gs;
  for (const match of raw.matchAll(versionRe)) {
    const text = decodeRonString(match[2]);
    versions.push({
      number: Number(match[1]),
      text,
      source: match[3],
      timestamp: match[4],
      words: words(text),
    });
  }
  const current = versions.find((version) => version.number === currentVersion) ?? versions.at(-1);
  return {
    id,
    scene,
    register,
    currentVersion,
    versionCount: versions.length,
    isDialogue: /is_dialogue:\s*true/.test(raw),
    isDisposable: /is_disposable:\s*true/.test(raw),
    state: current?.source ?? 'Unknown',
    words: current?.words ?? 0,
    text: current?.text ?? '',
    versions,
  };
}

function parseScenes(storyMap) {
  const scenes = [];
  const sceneRe = /Scene\(([\s\S]*?)\n\s*\)/g;
  for (const match of storyMap.matchAll(sceneRe)) {
    const block = match[1];
    const id = block.match(/id:\s*SceneId\("([^"]+)"\)/)?.[1];
    if (!id) continue;
    scenes.push({
      id,
      summary: matchString(block, 'summary'),
      register: matchString(block, 'register'),
      emotionalTarget: matchString(block, 'emotional_target'),
      paragraphIds: [],
    });
  }
  return scenes;
}

function parseSceneParagraphs(paragraphIndex) {
  const map = new Map();
  const sceneEntryRe = /SceneEntry\(([\s\S]*?)\n\s*\)/g;
  for (const match of paragraphIndex.matchAll(sceneEntryRe)) {
    const block = match[1];
    const sceneId = block.match(/scene_id:\s*SceneId\("([^"]+)"\)/)?.[1];
    if (!sceneId) continue;
    map.set(sceneId, [...block.matchAll(/ParagraphId\("([^"]+)"\)/g)].map((idMatch) => idMatch[1]));
  }
  return map;
}

function parseCharacters(storyMap) {
  const characters = [];
  const characterRe =
    /Character\(\s*id:\s*CharacterId\("([^"]+)"\),[\s\S]*?name:\s*"((?:\\.|[^"\\])*)"[\s\S]*?personality:\s*"((?:\\.|[^"\\])*)"[\s\S]*?speech_patterns:\s*"((?:\\.|[^"\\])*)"/g;
  for (const match of storyMap.matchAll(characterRe)) {
    characters.push({
      id: match[1],
      name: decodeRonString(match[2]),
      personality: decodeRonString(match[3]),
      voice: decodeRonString(match[4]),
    });
  }
  return characters;
}

function parseEditorIssues(raw) {
  if (!raw.trim()) return [];
  return raw
    .split(/\n\s*\/\*\[\d+\]\*\/\s*AggregatedIssue\(/)
    .slice(1)
    .map((chunk) => {
      const id = chunk.match(/id:\s*IssueId\("([^"]+)"\)/)?.[1] ?? randomUUID();
      const severity = (chunk.match(/severity:\s*(Major|Moderate|Minor)/)?.[1] ?? 'Minor').toLowerCase();
      const description = matchString(chunk, 'description');
      const agreementCount = Number(chunk.match(/agreement_count:\s*(\d+)/)?.[1] ?? 0);
      const paragraphs = [...chunk.matchAll(/ParagraphId\("([^"]+)"\)/g)].map((match) => match[1]);
      return {
        id,
        severity,
        paragraphs,
        description,
        agreementCount,
        isStructural: /is_structural:\s*true/.test(chunk),
      };
    })
    .filter((issue) => issue.description);
}

async function projectDetail(id) {
  const projectPath = path.join(repoRoot, id);
  const relative = path.relative(repoRoot, projectPath);
  if (relative.startsWith('..') || path.isAbsolute(relative)) {
    throw new Error('invalid project path');
  }

  const [
    runConfig,
    storyMap,
    pipelineState,
    storyText,
    submission,
    editorReport,
    blindReview,
    launchLog,
    editorIssues,
    frameDecision,
    paragraphIndex,
  ] =
    await Promise.all([
      safeRead(path.join(projectPath, 'run_config.ron')),
      safeRead(path.join(projectPath, 'story_map.ron')),
      safeRead(path.join(projectPath, 'pipeline_state.ron')),
      safeRead(path.join(projectPath, 'story.txt')),
      safeRead(path.join(projectPath, 'submission.md')),
      safeRead(path.join(projectPath, 'editor_report.md')),
      safeRead(path.join(projectPath, 'blind_review.json')),
      safeRead(path.join(projectPath, 'launch.log')),
      safeRead(path.join(projectPath, 'editor_issues.ron')),
      safeRead(path.join(projectPath, 'frame_decision.json')),
      safeRead(path.join(projectPath, 'paragraph_index.ron')),
    ]);

  const paragraphFiles = (await listFiles(path.join(projectPath, 'paragraphs'))).filter((file) =>
    file.endsWith('.ron'),
  );
  const paragraphs = [];
  for (const file of paragraphFiles) {
    const raw = await safeRead(path.join(projectPath, 'paragraphs', file));
    if (raw) paragraphs.push(parseParagraph(raw, file));
  }

  const sortedParagraphs = paragraphs.sort((a, b) => a.id.localeCompare(b.id));
  const assembledStory =
    storyText ||
    sortedParagraphs
      .filter((paragraph) => !paragraph.isDisposable)
      .map((paragraph) => paragraph.text)
      .join('\n\n');

  const apiCalls = await safeRead(path.join(projectPath, 'logs', 'api_calls.jsonl'));
  const logs = apiCalls
    .split('\n')
    .filter(Boolean)
    .slice(-80)
    .map((line) => {
      try {
        const parsed = JSON.parse(line);
        return {
          time: String(parsed.timestamp ?? '').slice(11, 19),
          channel: parsed.context?.module ?? parsed.context?.stage ?? 'api',
          message: `${parsed.request?.model ?? 'model'} -> ${parsed.response?.token_count?.output ?? 0} tokens`,
        };
      } catch {
        return { time: '', channel: 'log', message: line.slice(0, 220) };
      }
    });

  const sceneParagraphs = parseSceneParagraphs(paragraphIndex);
  const parsedScenes = parseScenes(storyMap).map((scene) => ({
    ...scene,
    paragraphIds: sceneParagraphs.get(scene.id) ?? [],
  }));

  return {
    id,
    path: id,
    title: matchString(storyMap, 'title') || path.basename(id),
    premise: matchString(runConfig, 'premise_prompt') || matchString(storyMap, 'premise'),
    targetLength: Number(runConfig.match(/target_length:\s*(\d+)/)?.[1] ?? 0),
    stage: matchWord(pipelineState, 'stage') || (storyText ? 'Complete' : 'Unknown'),
    storyText: assembledStory,
    wordCount: words(assembledStory),
    submission,
    editorReport,
    blindReview,
    launchLog,
    runConfigRaw: runConfig,
    storyMapRaw: storyMap,
    frameDecision,
    frame: normalizeFrame(matchFrame(runConfig, 'frame')),
    frameOverride: normalizeFrame(matchFrame(runConfig, 'frame_override')),
    scenes: parsedScenes,
    characters: parseCharacters(storyMap),
    paragraphs: sortedParagraphs,
    editorIssues: parseEditorIssues(editorIssues),
    logs,
  };
}

async function readBody(req) {
  const chunks = [];
  for await (const chunk of req) chunks.push(chunk);
  return JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}');
}

function runCommand(config) {
  const project = config.project?.trim() || `runs/ui-${Date.now()}`;
  const premise = config.premise?.trim();
  if (!premise) throw new Error('premise required');

  const args = [
    'run',
    '--project',
    project,
    '--premise',
    premise,
    '--target-length',
    String(config.targetLength || 5000),
  ];
  if (config.frame && config.frame !== 'auto') args.push('--frame', config.frame);
  if (config.backendMode === 'claude-cli') {
    args.push('--claude-cli');
  } else if (config.backendConfigPath) {
    args.push('--backends', config.backendConfigPath);
  }
  if (config.skipRevision) args.push('--skip-revision');
  if (config.skipTargetedRevision) args.push('--skip-targeted-revision');
  if (config.registers) args.push('--registers', config.registers);

  const child = spawn('cargo', ['run', '--quiet', '--', ...args], {
    cwd: repoRoot,
    env: process.env,
  });
  const id = `${Date.now()}`;
  const record = {
    id,
    project,
    command: `cargo run --quiet -- ${args.map((arg) => (arg.includes(' ') ? JSON.stringify(arg) : arg)).join(' ')}`,
    status: 'running',
    output: '',
    startedAt: new Date().toISOString(),
  };
  runProcesses.set(id, record);
  child.stdout.on('data', (data) => {
    record.output += data.toString();
  });
  child.stderr.on('data', (data) => {
    record.output += data.toString();
  });
  child.on('exit', (code) => {
    record.status = code === 0 ? 'complete' : 'failed';
    record.exitCode = code;
    record.finishedAt = new Date().toISOString();
  });
  return record;
}

async function updateSceneRegisters(id, sceneRegisters) {
  const projectPath = path.join(repoRoot, id);
  const relative = path.relative(repoRoot, projectPath);
  if (relative.startsWith('..') || path.isAbsolute(relative)) throw new Error('invalid project path');
  const storyMapPath = path.join(projectPath, 'story_map.ron');
  let raw = await safeRead(storyMapPath);
  if (!raw) throw new Error('story_map.ron not found');

  for (const [sceneId, register] of Object.entries(sceneRegisters ?? {})) {
    if (!/^[A-Za-z0-9_.:-]+$/.test(sceneId) || !/^[A-Za-z0-9_.:-]+$/.test(register)) {
      throw new Error('invalid scene/register value');
    }
    const sceneRe = new RegExp(`(Scene\\(\\s*id:\\s*SceneId\\("${sceneId}"\\),[\\s\\S]*?register:\\s*")((?:\\\\.|[^"\\\\])*)(")`);
    raw = raw.replace(sceneRe, `$1${register}$3`);
  }

  await writeFile(storyMapPath, raw, 'utf8');
  return projectDetail(id);
}

createServer(async (req, res) => {
  if (req.method === 'OPTIONS') return send(res, 204, {});
  const url = new URL(req.url ?? '/', `http://${req.headers.host}`);

  try {
    if (req.method === 'GET' && url.pathname === '/api/projects') {
      return send(res, 200, await listProjects());
    }
    if (req.method === 'GET' && url.pathname.startsWith('/api/projects/')) {
      return send(res, 200, await projectDetail(decodeURIComponent(url.pathname.slice('/api/projects/'.length))));
    }
    const sceneRegisterMatch = url.pathname.match(/^\/api\/projects\/(.+)\/scene-registers$/);
    if (req.method === 'POST' && sceneRegisterMatch) {
      const body = await readBody(req);
      return send(res, 200, await updateSceneRegisters(decodeURIComponent(sceneRegisterMatch[1]), body.sceneRegisters));
    }
    if (req.method === 'POST' && url.pathname === '/api/runs') {
      return send(res, 202, runCommand(await readBody(req)));
    }
    if (req.method === 'GET' && url.pathname === '/api/runs') {
      return send(res, 200, [...runProcesses.values()].reverse());
    }
    send(res, 404, { error: 'not found' });
  } catch (error) {
    send(res, 500, { error: error instanceof Error ? error.message : String(error) });
  }
}).listen(port, '127.0.0.1', () => {
  console.log(`HOLLER UI API listening on http://127.0.0.1:${port}`);
});
