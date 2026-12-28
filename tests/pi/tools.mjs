import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { instructions, tools } from "../../src/legion/worker/pi/tools.mjs";

const root = fs.mkdtempSync(path.join(os.tmpdir(), "pi-tools-"));
process.chdir(root);
try {
  fs.mkdirSync("src");
  fs.mkdirSync("outside");
  fs.mkdirSync(".hidden");
  fs.writeFileSync("src/file", "original");
  fs.writeFileSync("outside/file", "outside");
  fs.writeFileSync("locked", "locked");
  fs.writeFileSync(".hidden/file", "hidden");
  fs.writeFileSync("large", Buffer.alloc(32769, 65));
  fs.writeFileSync("bad", Buffer.from([255]));
  fs.symlinkSync("locked", "link");
  fs.linkSync("locked", "hard");
  const files = ["src/file", "locked", "link", "hard", "large", "bad"];
  assert.throws(() => tools({readable: [".hidden/file"], owned: []}, {}));
  const list = tools({readable: files, owned: ["src/file", "src/new"]}, {});
  const execute = (name, args) => list.find(t => t.name === name).execute("call", args);
  for (const file of ["link", "hard", "large", "bad", ".hidden/file", "../locked"]) {
    await assert.rejects(execute("read", {path: file}));
  }
  fs.unlinkSync("hard");
  await execute("read", {path: "locked"});
  await assert.rejects(execute("edit", {path: "locked", old: "locked", new: "changed"}));
  await execute("read", {path: "src/file"});
  fs.renameSync("src", "original");
  fs.symlinkSync("outside", "src");
  await assert.rejects(execute("read", {path: "src/file"}));
  await assert.rejects(execute("edit", {path: "src/file", old: "outside", new: "changed"}));
  await assert.rejects(execute("write", {path: "src/new", text: "changed"}));
  assert.equal(fs.readFileSync("outside/file", "utf8"), "outside");
  assert.equal(fs.existsSync("outside/new"), false);
  fs.unlinkSync("src");
  fs.renameSync("original", "src");

  // Interpose the last open, after checking the path, to deterministically swap the parent.
  const open = fs.openSync;
  let swapped = false;
  fs.openSync = function (file, flags, ...args) {
    if (!swapped && file.endsWith("/file")) {
      swapped = true;
      fs.renameSync("src", "original");
      fs.symlinkSync("outside", "src");
    }
    return open.call(this, file, flags, ...args);
  };
  try {
    const result = await execute("read", {path: "src/file"});
    assert.equal(result.content[0].text, "original");
    assert.equal(swapped, true);
  } finally {
    fs.openSync = open;
    if (swapped) {
      fs.unlinkSync("src");
      fs.renameSync("original", "src");
    }
  }

  // Replace the target with a hard link immediately before the final mutation.
  const rename = fs.renameSync;
  let replaced = false;
  fs.renameSync = function (from, to) {
    if (to.endsWith("/file")) {
      replaced = true;
      fs.unlinkSync(to);
      fs.linkSync("locked", to);
    }
    return rename.call(this, from, to);
  };
  try {
    await execute("edit", {path: "src/file", old: "original", new: "changed"});
    assert.equal(replaced, true);
    assert.equal(fs.readFileSync("locked", "utf8"), "locked");
    assert.equal(fs.readFileSync("src/file", "utf8"), "changed");
  } finally {
    fs.renameSync = rename;
  }
  fs.symlinkSync("locked", "AGENTS.md");
  assert.throws(() => instructions({instructions: ["AGENTS.md"], task: "Test"}));
  fs.mkdirSync("nested");
  fs.symlinkSync("../src", "nested/alias");
  assert.throws(() => tools({readable: ["nested/alias/file"], owned: []}, {}));

  // After exclusive creation, replace the entry and fail the descriptor check.
  const fstat = fs.fstatSync;
  let injected = false;
  fs.fstatSync = function (fd, ...args) {
    if (!injected && fs.existsSync("src/new")) {
      injected = true;
      fs.renameSync("locked", "src/new");
      throw Error("injected failure");
    }
    return fstat.call(this, fd, ...args);
  };
  try {
    await assert.rejects(execute("write", {path: "src/new", text: "new"}));
    assert.equal(injected, true);
    assert.equal(fs.readFileSync("src/new", "utf8"), "locked");
  } finally {
    fs.fstatSync = fstat;
    if (fs.existsSync("src/new")) fs.renameSync("src/new", "locked");
  }
  // Trigger a failed rename after a replacement of the temporary entry.
  fs.renameSync = function (from, to) {
    if (to.endsWith("/file")) {
      fs.renameSync = rename;
      rename("locked", from);
      throw Error("injected failure");
    }
    return rename.call(this, from, to);
  };
  try {
    await assert.rejects(execute("edit", {path: "src/file", old: "changed", new: "bad"}));
    const temp = fs.readdirSync("src").find(name => name.startsWith(".pi-"));
    assert.ok(temp);
    assert.equal(fs.readFileSync("src/" + temp, "utf8"), "locked");
    rename("src/" + temp, "locked");
    assert.equal(fs.readFileSync("src/file", "utf8"), "changed");
  } finally {
    fs.renameSync = rename;
  }
  await execute("write", {path: "src/new", text: "new"});
  await assert.rejects(execute("write", {path: "src/new", text: "overwrite"}));
  assert.equal(fs.readFileSync("src/new", "utf8"), "new");
} finally {
  process.chdir(os.tmpdir());
  fs.rmSync(root, {recursive: true});
}
