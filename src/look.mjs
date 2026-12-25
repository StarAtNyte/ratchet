/**
 * How Ratchet looks in a terminal: a warm palette (cream on near-black, green for the lead, amber for workers and
 * anything that needs you), a pixel wordmark, rounded cards and aligned rows. Truecolor where the terminal says it
 * has it, the basic 16 colours elsewhere, plain text with NO_COLOR or when the output is not a terminal.
 */
const tty = process.stdout.isTTY && !process.env.NO_COLOR;
const truecolor = tty && /truecolor|24bit/i.test(process.env.COLORTERM ?? '') || /ghostty|kitty|wezterm|iTerm|vscode/i.test(process.env.TERM_PROGRAM ?? process.env.TERM ?? '');
const fg = (rgb, basic) => (s) => (!tty ? String(s) : truecolor ? `\x1b[38;2;${rgb.join(';')}m${s}\x1b[39m` : `\x1b[${basic}m${s}\x1b[39m`);
const sgr = (a, b) => (s) => (tty ? `\x1b[${a}m${s}\x1b[${b}m` : String(s));

export const k = {
  b: sgr(1, 22), dim: sgr(2, 22), i: sgr(3, 23), u: sgr(4, 24),
  text: fg([232, 226, 214], 37),
  mute: fg([140, 132, 120], 90),
  faint: fg([92, 86, 78], 90),
  green: fg([108, 196, 140], 32),
  teal: fg([88, 170, 150], 36),
  amber: fg([226, 150, 78], 33),
  red: fg([226, 110, 100], 31),
  blue: fg([132, 170, 230], 34),
};
export const color = tty;

/** Visible width of a string: escape codes take no room. */
export const width = (s) => [...String(s).replace(/\x1b\[[0-9;]*m/g, '')].length;
export const pad = (s, n) => s + ' '.repeat(Math.max(0, n - width(s)));
export const cols = () => Math.max(48, Math.min(process.stdout.columns || 100, 120));

/** Left and right on one line of a given width. */
export const spread = (left, right, n) => `${left}${' '.repeat(Math.max(1, n - width(left) - width(right)))}${right}`;

/** A rounded card: lines inside a border in one colour. */
export function card(lines, { tint = k.amber, w = Math.min(cols() - 4, 96), indent = '  ' } = {}) {
  const inner = w - 4;
  return [
    `${indent}${tint(`╭${'─'.repeat(w - 2)}╮`)}`,
    ...lines.map((l) => `${indent}${tint('│')} ${pad(l, inner)} ${tint('│')}`),
    `${indent}${tint(`╰${'─'.repeat(w - 2)}╯`)}`,
  ].join('\n');
}

// a 5×5 pixel face for the wordmark; two pixel rows make one line of half blocks
const FONT = {
  R: ['####.', '#...#', '####.', '#..#.', '#...#'],
  A: ['.###.', '#...#', '#####', '#...#', '#...#'],
  T: ['#####', '..#..', '..#..', '..#..', '..#..'],
  C: ['.####', '#....', '#....', '#....', '.####'],
  H: ['#...#', '#...#', '#####', '#...#', '#...#'],
  E: ['#####', '#....', '####.', '#....', '#####'],
};
// the mark: a ratchet wheel, teeth all leaning one way, with a hole in the middle
const WHEEL = ['.#.#.#.', '#######', '##...##', '##...##', '#######', '.#.#.#.'];
/** Half blocks: two pixel rows to one line. */
function halves(rows) {
  const out = [];
  for (let i = 0; i < rows.length; i += 2) { const a = rows[i]; const b = rows[i + 1] ?? ' '.repeat(a.length); out.push([...a].map((ch, j) => { const t = ch !== ' '; const u = b[j] !== ' '; return t && u ? '█' : t ? '▀' : u ? '▄' : ' '; }).join('')); }
  return out;
}
/** Colour a line from one colour to another across its width (one colour where truecolor is missing). */
function sweep(line, a, b, fallback) {
  if (!tty || !truecolor) return fallback(line);
  const ch = [...line]; const n = Math.max(1, ch.length - 1);
  return ch.map((x, i) => (x === ' ' ? x : `\x1b[38;2;${a.map((v, j) => Math.round(v + ((b[j] - v) * i) / n)).join(';')}m${x}`)).join('') + '\x1b[39m';
}
/** RATCHET in pixels beside its wheel, wide when there is room; under it the teeth, and the pawl that holds them. */
export function wordmark(side = [], n = cols()) {
  const x = n >= 100 ? 2 : 1;
  const px = (r) => r.split('').map((p) => (p === '#' ? '█' : ' ').repeat(x)).join('');
  const letters = halves([0, 1, 2, 3, 4, 5].map((r) => (r > 4 ? ' '.repeat(7 * 5 * x + 6 * x) : [...'RATCHET'].map((ch) => px(FONT[ch][r])).join(' '.repeat(x)))));
  const wheel = halves(WHEEL.map(px));
  const lines = letters.map((l, i) => `${sweep(wheel[i], [236, 168, 92], [214, 120, 64], k.amber)}  ${sweep(l, [126, 214, 150], [72, 168, 160], k.green)}`);
  const w = width(lines[0]);
  const out = lines.map((l, i) => `  ${l}${side[i] ? `   ${k.faint('│')}  ${side[i]}` : ''}`);
  out.push(`  ${k.faint('◢'.repeat(Math.max(4, w - 3)))}${k.amber('◢▙')}${k.faint('◢')}`);
  return out.join('\n');
}

/** Spaced capitals, the way labels read on instruments. */
export const caps = (s) => [...String(s).toUpperCase()].join(' ');

/** A labelled section header: a glyph, a bold name, and dim details. */
export const head = (glyph, name, meta = '', tint = k.green) => `${tint(glyph)} ${k.b(tint(name))}${meta ? `  ${k.mute(meta)}` : ''}`;
