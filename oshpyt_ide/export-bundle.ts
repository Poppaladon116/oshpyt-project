import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import * as path from "node:path";

const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[i] = c >>> 0;
  }
  return table;
})();

export function crc32(data: Buffer): number {
  let crc = 0xffffffff;
  for (let i = 0; i < data.length; i++) {
    crc = CRC_TABLE[(crc ^ data[i]) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

/**
 * Builds a standard uncompressed (STORE) PKZIP archive buffer with zero external dependencies.
 */
export function createZipBuffer(
  entries: Array<{ name: string; data: Buffer }>
): Buffer {
  const localParts: Buffer[] = [];
  const centralParts: Buffer[] = [];
  let offset = 0;

  for (const entry of entries) {
    const cleanName = entry.name.replace(/\\/g, "/").replace(/^\/+/, "");
    const nameBuf = Buffer.from(cleanName, "utf8");
    const crc = crc32(entry.data);
    const size = entry.data.length;

    const localHeader = Buffer.alloc(30);
    localHeader.writeUInt32LE(0x04034b50, 0); // local file header signature
    localHeader.writeUInt16LE(20, 4); // version needed to extract (2.0)
    localHeader.writeUInt16LE(0x0800, 6); // UTF-8 filename flag
    localHeader.writeUInt16LE(0, 8); // compression method: 0 (STORE)
    localHeader.writeUInt16LE(0, 10); // mod time
    localHeader.writeUInt16LE(0x5421, 12); // mod date
    localHeader.writeUInt32LE(crc, 14);
    localHeader.writeUInt32LE(size, 18);
    localHeader.writeUInt32LE(size, 22);
    localHeader.writeUInt16LE(nameBuf.length, 26);
    localHeader.writeUInt16LE(0, 28); // extra field length

    localParts.push(localHeader, nameBuf, entry.data);

    const centralHeader = Buffer.alloc(46);
    centralHeader.writeUInt32LE(0x02014b50, 0); // central file header signature
    centralHeader.writeUInt16LE(20, 4); // version made by
    centralHeader.writeUInt16LE(20, 6); // version needed
    centralHeader.writeUInt16LE(0x0800, 8); // UTF-8 flag
    centralHeader.writeUInt16LE(0, 10); // STORE
    centralHeader.writeUInt16LE(0, 12);
    centralHeader.writeUInt16LE(0x5421, 14);
    centralHeader.writeUInt32LE(crc, 16);
    centralHeader.writeUInt32LE(size, 20);
    centralHeader.writeUInt32LE(size, 24);
    centralHeader.writeUInt16LE(nameBuf.length, 28);
    centralHeader.writeUInt16LE(0, 30); // extra length
    centralHeader.writeUInt16LE(0, 32); // comment length
    centralHeader.writeUInt16LE(0, 34); // disk number start
    centralHeader.writeUInt16LE(0, 36); // internal attrs
    centralHeader.writeUInt32LE(0, 38); // external attrs
    centralHeader.writeUInt32LE(offset, 42); // relative offset of local header

    centralParts.push(centralHeader, nameBuf);
    offset += localHeader.length + nameBuf.length + size;
  }

  const centralDir = Buffer.concat(centralParts);
  const endRecord = Buffer.alloc(22);
  endRecord.writeUInt32LE(0x06054b50, 0); // end of central dir signature
  endRecord.writeUInt16LE(0, 4);
  endRecord.writeUInt16LE(0, 6);
  endRecord.writeUInt16LE(entries.length, 8);
  endRecord.writeUInt16LE(entries.length, 10);
  endRecord.writeUInt32LE(centralDir.length, 12);
  endRecord.writeUInt32LE(offset, 16);
  endRecord.writeUInt16LE(0, 20);

  return Buffer.concat([...localParts, centralDir, endRecord]);
}

/**
 * Packages all files in a directory into a ZIP buffer rooted under folderName/.
 */
export function packageDirectoryAsZip(dirPath: string, folderName: string): Buffer {
  const absRoot = path.resolve(dirPath);
  const entries: Array<{ name: string; data: Buffer }> = [];

  const walk = (current: string) => {
    const dirents = readdirSync(current, { withFileTypes: true }).sort((a, b) =>
      a.name.localeCompare(b.name)
    );
    for (const d of dirents) {
      const full = path.join(current, d.name);
      if (d.isDirectory()) {
        walk(full);
      } else if (d.isFile() && statSync(full).isFile()) {
        const rel = path.relative(absRoot, full).split(path.sep).join("/");
        entries.push({
          name: `${folderName}/${rel}`,
          data: readFileSync(full),
        });
      }
    }
  };

  walk(absRoot);
  return createZipBuffer(entries);
}

function resolveSafeLocalAsset(appDir: string, entryDir: string, ref: string): string | null {
  const clean = ref.split("?")[0].split("#")[0].trim();
  if (!clean || /^[a-z]+:/i.test(clean) || clean.startsWith("//")) {
    return null;
  }
  const absApp = path.resolve(appDir);
  const candidate = clean.startsWith("/")
    ? path.resolve(absApp, clean.slice(1))
    : path.resolve(entryDir, clean);
  const rel = path.relative(absApp, candidate);
  if (rel.startsWith("..") || path.isAbsolute(rel) || !existsSync(candidate)) {
    return null;
  }
  return candidate;
}

/**
 * Inlines local stylesheets and scripts referenced by an app's HTML entrypoint
 * so the resulting file opens cleanly via file:// on any device.
 */
export function buildStandaloneAppHtml(appDir: string): {
  filename: string;
  html: string;
} {
  const absApp = path.resolve(appDir);
  const allFiles: string[] = [];
  const collect = (d: string) => {
    for (const entry of readdirSync(d, { withFileTypes: true })) {
      const full = path.join(d, entry.name);
      if (entry.isDirectory()) collect(full);
      else if (entry.isFile()) allFiles.push(path.relative(absApp, full).split(path.sep).join("/"));
    }
  };
  collect(absApp);

  const entryRel =
    allFiles.find((f) => f === "index.html") ??
    allFiles.find((f) => f.toLowerCase().endsWith(".html"));

  if (!entryRel) {
    throw new Error("App folder does not contain an HTML file to bundle.");
  }

  const entryAbs = path.join(absApp, entryRel);
  const entryDir = path.dirname(entryAbs);
  let html = readFileSync(entryAbs, "utf8");

  // Inline local <link rel="stylesheet" href="...">
  html = html.replace(
    /<link\b([^>]*?)\bhref=["']([^"']+)["']([^>]*)>/gi,
    (fullTag, before, href, after) => {
      const combined = `${before} ${after}`;
      if (!/\brel=["']?stylesheet["']?/i.test(combined)) {
        return fullTag;
      }
      const assetPath = resolveSafeLocalAsset(absApp, entryDir, href);
      if (!assetPath) return fullTag;
      const css = readFileSync(assetPath, "utf8").replace(/<\/style>/gi, "<\\/style>");
      return `<style>\n${css}\n</style>`;
    }
  );

  // Inline local <script src="..."></script>
  html = html.replace(
    /<script\b([^>]*?)\bsrc=["']([^"']+)["']([^>]*)>\s*<\/script>/gi,
    (fullTag, before, src, after) => {
      const assetPath = resolveSafeLocalAsset(absApp, entryDir, src);
      if (!assetPath) return fullTag;
      const js = readFileSync(assetPath, "utf8").replace(/<\/script>/gi, "<\\/script>");
      const attrs = `${before} ${after}`.replace(/\btype=["']module["']/gi, "").trim();
      const attrSuffix = attrs ? ` ${attrs}` : "";
      return `<script${attrSuffix}>\n${js}\n</script>`;
    }
  );

  return {
    filename: `${path.basename(absApp)}-standalone.html`,
    html,
  };
}
