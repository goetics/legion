import fs from "node:fs";
import { randomUUID, createHash } from "node:crypto";
import { spawnSync } from "node:child_process";

const limit = 32768;
const decoder = new TextDecoder("utf-8", { fatal: true });

const { O_DIRECTORY, O_NOFOLLOW, O_NONBLOCK, O_RDONLY, O_WRONLY, O_CREAT, O_EXCL } = fs.constants;

// Linux provides descriptor-relative paths through procfs. Hold each parent
// open until the next component is pinned, including across an edit's rename.
function inParent(file, operation) {
  if (typeof file !== "string" || file.includes("\\")) throw Error("invalid_path");
  const parts = file.split("/");
  if (parts.some(part => !part || part.startsWith("."))) throw Error("invalid_path");
  const name = parts.pop();
  const flags = O_RDONLY | O_NOFOLLOW | O_DIRECTORY;
  let dir = fs.openSync(".", flags);
  try {
    for (const part of parts) {
      const next = fs.openSync(`/proc/self/fd/${dir}/${part}`, flags);
      fs.closeSync(dir);
      dir = next;
    }
    return operation(`/proc/self/fd/${dir}/${name}`, `/proc/self/fd/${dir}`);
  } finally {
    fs.closeSync(dir);
  }
}

function readFile(target) {
  const fd = fs.openSync(target, O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
  try {
    const stat = fs.fstatSync(fd);
    if (!stat.isFile() || stat.nlink !== 1 || stat.size > limit) throw Error("invalid_file");
    const buffer = Buffer.alloc(limit + 1);
    let size = 0;
    while (size < buffer.length) {
      const count = fs.readSync(fd, buffer, size, buffer.length - size, null);
      if (!count) break;
      size += count;
    }
    const bytes = buffer.subarray(0, size);
    if (size > limit || bytes.includes(0)) throw Error("invalid_file");
    return { text: decoder.decode(bytes), stat };
  } finally {
    fs.closeSync(fd);
  }
}

function read(file) {
  return inParent(file, target => readFile(target).text);
}

function writeNew(target, text, mode = 0o644) {
  if (Buffer.byteLength(text) > limit || text.includes("\0")) throw Error("invalid_file");
  const fd = fs.openSync(target, O_WRONLY | O_NOFOLLOW | O_CREAT | O_EXCL, mode);
  try {
    const stat = fs.fstatSync(fd);
    if (!stat.isFile() || stat.nlink !== 1) throw Error("invalid_file");
    fs.writeFileSync(fd, text);
  } finally {
    // A failed job is quarantined. Unlinking by name could remove a replacement inode.
    fs.closeSync(fd);
  }
}

function edit(file, old, value) {
  inParent(file, (target, dir) => {
    const {text, stat} = readFile(target);
    if (text.indexOf(old) < 0 || text.indexOf(old) !== text.lastIndexOf(old)) throw Error();
    const temp = `${dir}/.pi-${randomUUID()}`;
    // Replace the directory entry instead of truncating a possibly linked inode.
    writeNew(temp, text.replace(old, () => value), stat.mode & 0o777);
    const current = fs.lstatSync(target);
    if (current.dev !== stat.dev || current.ino !== stat.ino || current.nlink !== 1) throw Error();
    fs.renameSync(temp, target);
  });
}

function boundRead(options, path) {
  const content = read(path);
  if (options.candidate && createHash("sha256").update(content).digest("hex") !== options.candidate.files[path]?.sha256) {
    throw Error("candidate_mismatch");
  }
  return content;
}

export function instructions(options) {
  const included = new Set();
  const blocks = [];
  for (const file of options.instructions) {
    const content = boundRead(options, file).trim();
    if (content && !included.has(content) && !options.task.includes(content)) {
      blocks.push(file + "\n" + content);
      included.add(content);
    }
  }
  return blocks.join("\n\n");
}

function tool(name, description, fields, execute) {
  return {
    name, label: name, description,
    parameters: {
      type: "object",
      properties: Object.fromEntries(fields.map(f => [f, { type: "string" }])),
      required: fields, additionalProperties: false,
    },
    async execute(_id, args) {
      try {
        return { content: [{ type: "text", text: execute(args) }] };
      } catch {
        throw Error("File operation denied or invalid arguments");
      }
    },
  };
}

// Only the operator supplies this command. The model gets a fixed, argument-free tool.
export function verify(gate) {
  const result = spawnSync("/usr/bin/bwrap", [
    "--unshare-all", "--die-with-parent", "--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
    "--setenv", "HOME", "/tmp", "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
    "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
    "--symlink", "usr/bin", "/bin", "--dev", "/dev", "--tmpfs", "/tmp",
    "--ro-bind", process.cwd(), "/work", "--chdir", "/work", "/bin/sh", "-c", gate,
  ], { timeout: 30000, maxBuffer: 65536, stdio: ["ignore", "pipe", "pipe"] });
  return result.status === 0;
}

export function tools(options, stats) {
  const exists = file => inParent(file, target => fs.lstatSync(target, {throwIfNoEntry: false}) !== undefined);
  const readable = new Set(options.readable.filter(exists));
  const owned = new Set(options.owned);
  const loaded = new Set();
  const list = [];
  if (readable.size) {
    list.push(tool("read", "Read a listed file.", ["path"], ({ path }) => {
      if (!readable.has(path)) throw Error();
      const content = boundRead(options, path);
      loaded.add(path);
      if (options.candidate) stats.inspected = [...loaded].sort();
      return content;
    }));
  }
  if ([...owned].some(file => exists(file))) {
    list.push(tool("edit", "Replace one exact match in a read file.", ["path", "old", "new"], ({ path, old, new: value }) => {
      if (!owned.has(path) || !loaded.has(path) || !old) throw Error();
      edit(path, old, value);
      return "Edited";
    }));
  }
  if ([...owned].some(file => !exists(file))) {
    list.push(tool("write", "Create a missing owned file.", ["path", "text"], ({ path, text }) => {
      if (!owned.has(path)) throw Error();
      inParent(path, target => writeNew(target, text));
      return "Created";
    }));
  }
  if (options.gate) {
    list.push(tool("verify", "Run the assigned check.", [], () => {
      stats.verifications++;
      return verify(options.gate) ? "Passed" : "Failed";
    }));
  }
  return list;
}
