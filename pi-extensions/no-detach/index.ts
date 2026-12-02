/**
 * Reject bash commands that start processes outside the tool: nohup, setsid, disown, and a
 * background `&` that the same command does not `wait` for. Such processes are invisible to
 * pi-async-bash and to the host, which ends the run (and kills them) once the agent stops.
 *
 * Loaded by the harness for every role (src/researchrelay/harness/pi_launch.py).
 * No runtime imports: the sandbox mounts only this directory.
 */
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const REJECTION =
  "Rejected: nohup, setsid, disown and a background `&` start processes that this tool does not " +
  "track; they are killed when the run ends and their output never reaches you. Run the command " +
  "in the foreground (`a & b & wait` inside one command is allowed).";

const DETACHERS = new Set(["nohup", "setsid", "disown"]);
// Commands that run their arguments as another command: a detacher anywhere after them counts.
const PREFIXES = new Set([
  "env", "exec", "command", "builtin", "time", "nice", "sudo", "timeout", "stdbuf", "xargs",
]);
const RESERVED = new Set(["!", "{", "}", "if", "then", "elif", "else", "while", "until", "do", "time"]);
const OPERATORS = [
  ";;&", "&>>", "<<<", "<<-",
  "&&", "||", ";;", ";&", "|&", "&>", ">&", "<&", "<<", ">>", ">|", "<>",
  ">", "<", "|", ";", "&", "(", ")", "\n",
];
const SEPARATORS = new Set([";", "&", "&&", "||", "|", "|&", "(", ")", "\n", ";;", ";&", ";;&"]);
const REDIRECTS = new Set([">", "<", ">>", ">|", "<>", "&>", "&>>", ">&", "<&", "<<", "<<-", "<<<"]);
const ASSIGNMENT = /^[A-Za-z_][A-Za-z0-9_]*(\[[^\]]*\])?\+?=/;

type Token = { op: string } | { word: string };

/** Index just past the bracket that closes the one opened before `start`, skipping quotes. */
function skipBalanced(src: string, start: number, open: string, close: string): number {
  let depth = 1;
  let i = start;
  while (i < src.length && depth > 0) {
    const c = src[i];
    if (c === "\\") i += 2;
    else if (c === "'") i = src.indexOf("'", i + 1) < 0 ? src.length : src.indexOf("'", i + 1) + 1;
    else if (c === '"') i = skipDouble(src, i + 1);
    else {
      if (c === open) depth++;
      else if (c === close) depth--;
      i++;
    }
  }
  return i;
}

/** Index just past the closing double quote of a string whose body starts at `start`. */
function skipDouble(src: string, start: number): number {
  let i = start;
  while (i < src.length && src[i] !== '"') {
    if (src[i] === "\\") i += 2;
    else if (src.startsWith("$(", i)) i = skipBalanced(src, i + 2, "(", ")");
    else if (src.startsWith("${", i)) i = skipBalanced(src, i + 2, "{", "}");
    else if (src[i] === "`") i = Math.max(src.indexOf("`", i + 1), i) + 1;
    else i++;
  }
  return i + 1;
}

/** Split a bash command into words (quotes removed) and operators; heredoc bodies are skipped. */
export function tokenize(src: string): Token[] {
  const tokens: Token[] = [];
  const heredocs: { delimiter: string; strip: boolean }[] = [];
  let word: string | null = null;
  const end = () => {
    if (word === null) return;
    const previous = tokens.at(-1);
    if (previous && "op" in previous && (previous.op === "<<" || previous.op === "<<-")) {
      heredocs.push({ delimiter: word, strip: previous.op === "<<-" });
    }
    tokens.push({ word });
    word = null;
  };
  let i = 0;
  while (i < src.length) {
    const c = src[i];
    if (c === " " || c === "\t") {
      end();
      i++;
    } else if (c === "\\") {
      if (src[i + 1] !== "\n") word = (word ?? "") + (src[i + 1] ?? "");
      i += 2;
    } else if (c === "'") {
      const close = src.indexOf("'", i + 1);
      const stop = close < 0 ? src.length : close;
      word = (word ?? "") + src.slice(i + 1, stop);
      i = stop + 1;
    } else if (c === '"') {
      const stop = skipDouble(src, i + 1);
      word = (word ?? "") + src.slice(i + 1, stop - 1);
      i = stop;
    } else if (c === "`") {
      const stop = Math.max(src.indexOf("`", i + 1), i) + 1;
      word = (word ?? "") + src.slice(i, stop);
      i = stop;
    } else if (src.startsWith("$((", i)) {
      const stop = skipBalanced(src, i + 3, "(", ")");
      const after = src[stop] === ")" ? stop + 1 : stop;
      word = (word ?? "") + src.slice(i, after);
      i = after;
    } else if (src.startsWith("${", i)) {
      const stop = skipBalanced(src, i + 2, "{", "}");
      word = (word ?? "") + src.slice(i, stop);
      i = stop;
    } else if (word === null && src.startsWith("((", i)) {
      // Arithmetic command: `&` inside is a bitwise and.
      const stop = skipBalanced(src, i + 2, "(", ")");
      const after = src[stop] === ")" ? stop + 1 : stop;
      tokens.push({ word: src.slice(i, after) });
      i = after;
    } else if (c === "#" && word === null) {
      while (i < src.length && src[i] !== "\n") i++;
    } else if (c === "$" && src[i + 1] === "(") {
      // Command substitution: its body is lexed as commands, between ( and ) operators.
      word = (word ?? "") + "$";
      i++;
    } else {
      const op = OPERATORS.find((candidate) => src.startsWith(candidate, i));
      if (op === undefined) {
        word = (word ?? "") + c;
        i++;
        continue;
      }
      end();
      tokens.push({ op });
      i += op.length;
      if (op === "\n") {
        for (const { delimiter, strip } of heredocs.splice(0)) {
          while (i < src.length) {
            const next = src.indexOf("\n", i);
            const lineEnd = next < 0 ? src.length : next;
            const line = src.slice(i, lineEnd);
            i = lineEnd + 1;
            if ((strip ? line.replace(/^\t+/, "") : line) === delimiter) break;
          }
        }
      }
    }
  }
  end();
  return tokens;
}

/** Why a bash command starts an untracked process ("nohup", "background &", ...), or undefined. */
export function detachReason(command: string): string | undefined {
  const tokens = tokenize(command);
  let atStart = true;
  let prefix = false;
  let background = -1;
  let waited = -1;
  for (let index = 0; index < tokens.length; index++) {
    const token = tokens[index];
    if ("op" in token) {
      if (REDIRECTS.has(token.op)) {
        const target = tokens[index + 1];
        if (target && "word" in target) index++;
      } else if (SEPARATORS.has(token.op)) {
        if (token.op === "&") background = index;
        atStart = true;
        prefix = false;
      }
      continue;
    }
    const name = token.word.split("/").at(-1) ?? "";
    if (atStart) {
      if (RESERVED.has(token.word) || ASSIGNMENT.test(token.word)) continue;
      if (DETACHERS.has(name)) return name;
      if (name === "wait") waited = index;
      prefix = PREFIXES.has(name);
      atStart = false;
    } else if (prefix && DETACHERS.has(name)) {
      return name;
    }
  }
  return background >= 0 && waited < background ? "background &" : undefined;
}

const WAIT_REJECTION =
  "Rejected: waiting with sleep. Do other work or end your turn instead of polling.";

/** Recognise commands, not mentions in strings/comments/heredocs. This is not a shell sandbox. */
export function waitReason(command: string, background = false, depth = 0): string | undefined {
  if (background || depth > 8) return undefined;
  const tokens = tokenize(command);
  let atStart = true;
  let wrapped = false;
  let loops = 0;
  for (let i = 0; i < tokens.length; i++) {
    const token = tokens[i];
    if ("op" in token) {
      if (REDIRECTS.has(token.op)) i++;
      else if (SEPARATORS.has(token.op)) { atStart = true; wrapped = false; }
      continue;
    }
    const word = token.word;
    const name = word.split("/").at(-1) ?? "";
    if (!atStart && !wrapped) continue;
    if (atStart && ["while", "until", "for"].includes(word)) {
      loops++;
      atStart = word !== "for";
      continue;
    }
    if (atStart && word === "done") { loops = Math.max(0, loops - 1); continue; }
    if (RESERVED.has(word) || ASSIGNMENT.test(word)) continue;
    if (PREFIXES.has(name)) { wrapped = true; atStart = false; continue; }
    if (wrapped && (word.startsWith("-") || /^\d+(\.\d+)?[smhd]?$/.test(word))) continue;
    if (name === "sleep") {
      let seconds = 0;
      for (let j = i + 1; j < tokens.length; j++) {
        const arg = tokens[j];
        if (!("word" in arg)) break;
        const match = /^(\d+(?:\.\d+)?|\.\d+)([smhd]?)$/.exec(arg.word);
        if (match) seconds += Number(match[1]) * ({s: 1, m: 60, h: 3600, d: 86400}[match[2]] ?? 1);
      }
      if (loops > 0 || seconds >= 10) return loops > 0 ? "sleep loop" : "sleep >=10s";
    }
    if (["bash", "sh"].includes(name)) {
      const option = tokens[i + 1], body = tokens[i + 2];
      if (option && "word" in option && /^-[a-z]*c[a-z]*$/.test(option.word)
          && body && "word" in body && waitReason(body.word, false, depth + 1)) return "shell sleep";
    }
    atStart = false;
    wrapped = false;
  }
  return undefined;
}

export default function noDetach(pi: ExtensionAPI) {
  pi.on("tool_call", async (event) => {
    if (event.toolName !== "bash") return undefined;
    const command = (event.input as { command?: unknown }).command;
    if (typeof command === "string" && detachReason(command) !== undefined) {
      const schema = pi.getAllTools().find((tool) => tool.name === "bash")?.parameters;
      const supportsBackground = pi.getActiveTools().includes("bash") &&
        schema && "properties" in schema && Object.hasOwn(schema.properties ?? {}, "background");
      const reason = supportsBackground
        ? REJECTION + " You can also use `background: true` with the bash tool."
        : REJECTION;
      return { block: true, reason };
    }
    if (typeof command === "string") {
      const background = (event.input as { background?: unknown }).background === true;
      if (process.env.RELAY_REJECT_SLEEP === "1" && waitReason(command, background)) {
        return { block: true, reason: WAIT_REJECTION };
      }
      // In-place tool_call input mutation is supported by Pi, including pi-async-bash calls.
      // Do not export SHELLOPTS: it would alter every child shell as well.
      if (process.env.RELAY_BASH_PIPEFAIL === "1") event.input.command = "set -o pipefail;\n" + command;
    }
    return undefined;
  });
}
