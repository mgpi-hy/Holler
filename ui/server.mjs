import { createServer } from 'node:http';
import { readdir, realpath, stat } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import path from 'node:path';
import { execFile, spawn } from 'node:child_process';

import { promisify } from 'node:util';

const repoRoot = path.resolve(process.cwd(), '..');
const port = Number(process.env.HOLLER_UI_API_PORT || 8787);
const runProcesses = new Map();
const maxBodyBytes = 1024 * 1024;
const maxRunOutputBytes = 1024 * 1024;
const execFileAsync = promisify(execFile);
const hollerBin =
  process.env.HOLLER_BIN ||
  path.join(repoRoot, 'target', 'debug', process.platform === 'win32' ? 'holler.exe' : 'holler');
class ClientError extends Error {}

const allowedOrigins = new Set(
  (process.env.HOLLER_UI_ALLOWED_ORIGINS || 'http://127.0.0.1:5173,http://localhost:5173')
    .split(',')
    .map((origin) => origin.trim())
    .filter(Boolean),
);

function send(res, status, body) {
  res.writeHead(status, {
    'content-type': 'application/json; charset=utf-8',
  });
  res.end(JSON.stringify(body));
}

export function validateProjectId(id) {
  if (!/^(runs|stories)\/[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(id)) {
    throw new ClientError('project must be runs/<name> or stories/<name>');
  }
  return id;
}

export function validateBackendConfigPath(value) {
  if (!/^[A-Za-z0-9][A-Za-z0-9._/-]*\.ron$/.test(value) || value.includes('..')) {
    throw new ClientError('backend config must be a repository-relative .ron path');
  }
  return value;
}
async function listFiles(dir) {
  try {
    return await readdir(dir);
  } catch {
    return [];
  }
}

async function listProjects() {
  const projects = [];
  for (const root of ['runs', 'stories']) {
    const rootPath = path.join(repoRoot, root);
    for (const name of await listFiles(rootPath)) {
      const projectPath = path.join(rootPath, name);
      const info = await stat(projectPath).catch(() => null);
      if (!info?.isDirectory()) continue;
      const hasArtifacts = ['run_config.ron', 'story_map.ron', 'story.txt', 'paragraphs'].some(
        (artifact) => existsSync(path.join(projectPath, artifact)),
      );
      if (!hasArtifacts) continue;

      const id = `${root}/${name}`;
      const detail = await projectDetail(id);
      projects.push({
        id,
        name,
        root,
        path: id,
        title: detail.title,
        premise: detail.premise,
        stage: detail.stage,
        paragraphCount: detail.paragraphs.length,
        hasStory: Boolean(detail.storyText),
        hasSubmission: Boolean(detail.submission),
        hasBlindReview: Boolean(detail.blindReview),
      });
    }
  }
  return projects.sort((left, right) => left.path.localeCompare(right.path));
}
async function projectDetail(id) {
  validateProjectId(id);
  const projectPath = path.join(repoRoot, id);
  const resolvedProject = await realpath(projectPath);
  const allowedRoot = await realpath(
    path.join(repoRoot, id.startsWith('runs/') ? 'runs' : 'stories'),
  );
  if (
    resolvedProject !== allowedRoot &&
    !resolvedProject.startsWith(`${allowedRoot}${path.sep}`)
  ) {
    throw new ClientError('project path escapes its allowed root');
  }

  const { stdout } = await execFileAsync(hollerBin, ['project-json', '--project', id], {
    cwd: repoRoot,
    env: process.env,
    encoding: 'utf8',
    timeout: 15_000,
    maxBuffer: 32 * 1024 * 1024,
    windowsHide: true,
  });
  let view;
  try {
    view = JSON.parse(stdout);
  } catch {
    throw new Error('holler project-json returned invalid JSON');
  }
  if (view.schemaVersion !== 1) {
    throw new Error(`unsupported project-json schema: ${view.schemaVersion}`);
  }
  return view;
}

async function readBody(req) {
  const chunks = [];
  let size = 0;
  for await (const chunk of req) {
    size += chunk.length;
    if (size > maxBodyBytes) throw new ClientError('request body exceeds 1 MiB');
    chunks.push(chunk);
  }
  return JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}');
}

function runCommand(config) {
  const project = validateProjectId(config.project?.trim() || `runs/ui-${Date.now()}`);
  const premise = config.premise?.trim();
  if (!premise) throw new ClientError('premise required');
  if (premise.length > 100_000) throw new ClientError('premise exceeds 100,000 characters');
  const targetLength = Number(config.targetLength || 5000);
  if (!Number.isSafeInteger(targetLength) || targetLength < 1 || targetLength > 1_000_000) {
    throw new ClientError('targetLength must be an integer between 1 and 1,000,000');
  }

  const args = [
    'run',
    '--project',
    project,
    '--premise',
    premise,
    '--target-length',
    String(targetLength),
  ];
  if (config.frame && config.frame !== 'auto') args.push('--frame', config.frame);
  if (config.backendMode === 'claude-cli') {
    args.push('--claude-cli');
  } else if (config.backendConfigPath) {
    args.push('--backends', validateBackendConfigPath(config.backendConfigPath));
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
    record.output = (record.output + data.toString()).slice(-maxRunOutputBytes);
  });
  child.stderr.on('data', (data) => {
    record.output = (record.output + data.toString()).slice(-maxRunOutputBytes);
  });
  child.on('exit', (code) => {
    record.status = code === 0 ? 'complete' : 'failed';
    record.exitCode = code;
    record.finishedAt = new Date().toISOString();
  });
  return record;
}

async function updateSceneRegisters(id, sceneRegisters) {
  validateProjectId(id);
  if (!sceneRegisters || typeof sceneRegisters !== 'object' || Array.isArray(sceneRegisters)) {
    throw new ClientError('sceneRegisters must be an object');
  }
  const { stdout } = await execFileAsync(
    hollerBin,
    [
      'set-scene-registers',
      '--project',
      id,
      '--updates-json',
      JSON.stringify(sceneRegisters),
    ],
    {
      cwd: repoRoot,
      env: process.env,
      encoding: 'utf8',
      timeout: 15_000,
      maxBuffer: 32 * 1024 * 1024,
      windowsHide: true,
    },
  );
  const view = JSON.parse(stdout);
  if (view.schemaVersion !== 1) {
    throw new Error(`unsupported project-json schema: ${view.schemaVersion}`);
  }
  return view;
}

createServer(async (req, res) => {
  const origin = req.headers.origin;
  if (origin && !allowedOrigins.has(origin)) return send(res, 403, { error: 'origin not allowed' });
  if (origin) {
    res.setHeader('access-control-allow-origin', origin);
    res.setHeader('vary', 'origin');
  }
  res.setHeader('access-control-allow-methods', 'GET,POST,OPTIONS');
  res.setHeader('access-control-allow-headers', 'content-type');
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
    const status = error instanceof ClientError || error instanceof SyntaxError ? 400 : 500;
    send(res, status, { error: error instanceof Error ? error.message : String(error) });
  }
}).listen(port, '127.0.0.1', () => {
  console.log(`HOLLER UI API listening on http://127.0.0.1:${port}`);
});
