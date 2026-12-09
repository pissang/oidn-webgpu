// Mechanical checks for the code structure rules in AGENTS.md.
import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import test from 'node:test';

const root = fileURLToPath(new URL('../', import.meta.url));

function files(dir, extension) {
  return readdirSync(path.join(root, dir), { recursive: true })
    .filter((file) => file.endsWith(extension))
    .map((file) => path.join(dir, file).split(path.sep).join('/'))
    .sort();
}

const sources = files('src', '.ts').map((file) => ({ file, text: readFileSync(path.join(root, file), 'utf8') }));

// Existing violations, matched by line content so they survive file moves.
// Remove an entry when its line is gone; never add one.
const TEXT_REWRITE_EXCEPTIONS = new Set([
  "outputData[outputIndex] = ${stored.replaceAll('acc', 'acc[row]')};"
]);

test('library code does not rewrite text with replace or regular expressions', () => {
  const pattern = /\.(replace|replaceAll|exec)\(|new RegExp\(/;
  const found = [];
  for (const { file, text } of sources) {
    text.split('\n').forEach((line, index) => {
      if (pattern.test(line) && !TEXT_REWRITE_EXCEPTIONS.has(line.trim())) found.push(`${file}:${index + 1}: ${line.trim()}`);
    });
  }
  assert.deepEqual(found, [], 'Generate code from typed generator options instead of patching text (AGENTS.md, Code structure).');
  const remaining = sources.flatMap(({ text }) => text.split('\n').map((line) => line.trim()));
  for (const exception of TEXT_REWRITE_EXCEPTIONS) {
    assert.ok(remaining.includes(exception), `Remove the stale exception: ${exception}`);
  }
});

const MAX_FILE_LINES = 800;
// Files above the limit may shrink but not grow. Lower a cap when a file shrinks; never raise one.
const FILE_LINE_CAPS = {
  'src/nativeUNetCore.ts': 4144,
  'src/UNet.ts': 1397,
  'src/webnnUNet.ts': 812
};

test('source files stay within their line limits', () => {
  const over = [];
  for (const { file, text } of sources) {
    const lines = text.split('\n').length - (text.endsWith('\n') ? 1 : 0);
    const cap = FILE_LINE_CAPS[file] ?? MAX_FILE_LINES;
    if (lines > cap) over.push(`${file}: ${lines} lines (limit ${cap})`);
  }
  assert.deepEqual(over, [], 'Split the file by concern (AGENTS.md, Code structure).');
  for (const file of Object.keys(FILE_LINE_CAPS)) {
    assert.ok(sources.some((source) => source.file === file), `Remove the cap of the missing file ${file}`);
  }
});

// Assignments to underscore-prefixed fields from tests. Lower when tests move to seams; never raise.
const MAX_PRIVATE_FIELD_ASSIGNMENTS = 49;

test('tests do not add new private-field assignments', () => {
  let count = 0;
  for (const file of files('tests', '.mjs')) {
    count += readFileSync(path.join(root, file), 'utf8').match(/\b[a-zA-Z]+\._[a-zA-Z]\w*\s*=[^=]/g)?.length ?? 0;
  }
  assert.ok(
    count <= MAX_PRIVATE_FIELD_ASSIGNMENTS,
    `${count} private-field assignments in tests (limit ${MAX_PRIVATE_FIELD_ASSIGNMENTS}); test through public APIs or an injected seam (AGENTS.md, Code structure).`
  );
});
