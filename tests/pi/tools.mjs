import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { tools } from "../../src/legion/worker/pi/tools.mjs";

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
  await execute("write", {path: "src/new", text: "new"});
  await assert.rejects(execute("write", {path: "src/new", text: "overwrite"}));
  assert.equal(fs.readFileSync("src/new", "utf8"), "new");
} finally {
  process.chdir(os.tmpdir());
  fs.rmSync(root, {recursive: true});
}
