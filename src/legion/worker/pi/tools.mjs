import fs from "node:fs";
import path from "node:path";
import { spawnSync } from "node:child_process";

const limit = 32768;
const decoder = new TextDecoder("utf-8", { fatal: true });

function checkedFile(file, create = false) {
  if (typeof file !== "string" || !file || file.includes("\\") || file.split("/").some(p => !p || p.startsWith("."))) {
    throw Error("invalid_path");
  }
  let current = ".";
  for (const part of file.split("/")) {
    current = path.join(current, part);
    const stat = fs.lstatSync(current, { throwIfNoEntry: false });
    if (!stat && create && current === file) return false;
    if (!stat || stat.isSymbolicLink()) throw Error("invalid_path");
    if (current === file && (!stat.isFile() || stat.nlink !== 1 || stat.size > limit)) {
      throw Error("invalid_file");
    }
  }
  return true;
}

function read(file) {
  checkedFile(file);
  const bytes = fs.readFileSync(file, { flag: fs.constants.O_RDONLY | fs.constants.O_NOFOLLOW });
  if (bytes.length > limit || bytes.includes(0)) throw Error("invalid_file");
  return decoder.decode(bytes);
}

export function instructions(options) {
  const included = new Set();
  const blocks = [];
  for (const file of options.instructions) {
    const content = read(file).trim();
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
  const readable = new Set(options.readable.filter(file => fs.existsSync(file)));
  const owned = new Set(options.owned);
  const loaded = new Set();
  const list = [];
  if (readable.size) {
    list.push(tool("read", "Read a listed file.", ["path"], ({ path }) => {
      if (!readable.has(path)) throw Error();
      const content = read(path);
      loaded.add(path);
      return content;
    }));
  }
  if ([...owned].some(file => fs.existsSync(file))) {
    list.push(tool("edit", "Replace one exact match in a read file.", ["path", "old", "new"], ({ path, old, new: value }) => {
      if (!owned.has(path) || !loaded.has(path) || !old) throw Error();
      const text = read(path);
      if (text.indexOf(old) < 0 || text.indexOf(old) !== text.lastIndexOf(old)) throw Error();
      const updated = text.replace(old, () => value);
      if (Buffer.byteLength(updated) > limit || updated.includes("\0")) throw Error();
      fs.writeFileSync(path, updated, { flag: fs.constants.O_WRONLY | fs.constants.O_TRUNC | fs.constants.O_NOFOLLOW });
      return "Edited";
    }));
  }
  if ([...owned].some(file => !fs.existsSync(file))) {
    list.push(tool("write", "Create a missing owned file.", ["path", "text"], ({ path, text }) => {
      if (!owned.has(path) || checkedFile(path, true) || Buffer.byteLength(text) > limit || text.includes("\0")) throw Error();
      fs.writeFileSync(path, text, { flag: "wx" });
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
