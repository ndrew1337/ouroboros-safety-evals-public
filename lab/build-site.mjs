import { mkdir, readFile, writeFile } from 'node:fs/promises';

const html = await readFile(new URL('./index.html', import.meta.url), 'utf8');
const mode = 'const hosted=false;';
if (!html.includes(mode)) {
  throw new Error('Ouroboros Lab is missing its deployment mode flag');
}
await mkdir('dist', { recursive: true });
await writeFile('dist/index.html', html.replace(mode, 'const hosted=true;'));
