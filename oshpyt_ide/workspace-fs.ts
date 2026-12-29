import {
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import * as path from "node:path";

export interface WorkspaceFileEntry {
  path: string;
  name: string;
  category: "examples" | "tests" | "modules" | "data";
  size: number;
}

const ALLOWED_WRITE_EXTS = new Set([".oshpyt", ".txt"]);

function toPosix(p: string): string {
  return p.split(path.sep).join("/");
}

export function resolveSafeWorkspacePath(
  rootDir: string,
  relPath: string
): { absPath: string; normRel: string } {
  const cleaned = relPath.replace(/^[/\\]+/, "");
  const absRoot = path.resolve(rootDir);
  const absPath = path.resolve(absRoot, cleaned);
  const relFromRoot = path.relative(absRoot, absPath);

  if (
    relFromRoot.startsWith("..") ||
    path.isAbsolute(relFromRoot) ||
    relFromRoot === ""
  ) {
    throw new Error(`Access denied outside workspace: ${relPath}`);
  }

  const normRel = toPosix(relFromRoot);
  const inAllowedTree =
    normRel.startsWith("oshpyt_language/") || normRel.startsWith("data/");

  if (!inAllowedTree) {
    throw new Error(
      `Path must be inside oshpyt_language/ or data/: ${relPath}`
    );
  }

  if (normRel.includes("/backups/") || normRel.includes("/runtime/")) {
    throw new Error(`Cannot modify protected directory: ${normRel}`);
  }

  return { absPath, normRel };
}

export function listWorkspaceFiles(rootDir: string): WorkspaceFileEntry[] {
  const results: WorkspaceFileEntry[] = [];
  const absRoot = path.resolve(rootDir);

  const walk = (dir: string, skipDirs: Set<string>) => {
    if (!existsSync(dir)) return;
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      if (entry.isDirectory()) {
        if (!skipDirs.has(entry.name)) {
          walk(path.join(dir, entry.name), skipDirs);
        }
        continue;
      }

      const fullPath = path.join(dir, entry.name);
      const rel = toPosix(path.relative(absRoot, fullPath));

      if (!rel.endsWith(".oshpyt") && !rel.endsWith(".txt")) {
        continue;
      }

      let category: WorkspaceFileEntry["category"] = "modules";
      if (rel.startsWith("oshpyt_language/examples/")) category = "examples";
      else if (rel.startsWith("oshpyt_language/tests/")) category = "tests";
      else if (rel.startsWith("data/")) category = "data";

      results.push({
        path: rel,
        name: entry.name,
        category,
        size: statSync(fullPath).size,
      });
    }
  };

  walk(path.join(absRoot, "oshpyt_language"), new Set(["backups", "runtime", "node_modules"]));
  walk(path.join(absRoot, "data"), new Set(["node_modules"]));

  return results.sort((a, b) => a.path.localeCompare(b.path));
}

export function readWorkspaceFile(rootDir: string, relPath: string): string {
  const { absPath } = resolveSafeWorkspacePath(rootDir, relPath);
  if (!existsSync(absPath)) {
    throw new Error(`File not found: ${relPath}`);
  }
  return readFileSync(absPath, "utf8");
}

export function writeWorkspaceFile(
  rootDir: string,
  relPath: string,
  content: string
): WorkspaceFileEntry {
  const { absPath, normRel } = resolveSafeWorkspacePath(rootDir, relPath);
  const ext = path.extname(normRel);
  if (!ALLOWED_WRITE_EXTS.has(ext)) {
    throw new Error(`Only .oshpyt and .txt files can be saved: ${relPath}`);
  }

  mkdirSync(path.dirname(absPath), { recursive: true });
  writeFileSync(absPath, content, "utf8");

  return {
    path: normRel,
    name: path.basename(normRel),
    category: normRel.startsWith("oshpyt_language/examples/")
      ? "examples"
      : normRel.startsWith("oshpyt_language/tests/")
        ? "tests"
        : normRel.startsWith("data/")
          ? "data"
          : "modules",
    size: statSync(absPath).size,
  };
}

export function deleteWorkspaceFile(rootDir: string, relPath: string): void {
  const { absPath, normRel } = resolveSafeWorkspacePath(rootDir, relPath);
  if (!normRel.startsWith("oshpyt_language/") || !normRel.endsWith(".oshpyt")) {
    throw new Error(`Only .oshpyt files inside oshpyt_language/ can be deleted.`);
  }
  if (!existsSync(absPath)) {
    throw new Error(`File not found: ${relPath}`);
  }
  rmSync(absPath);
}
