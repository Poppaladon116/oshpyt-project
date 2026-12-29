import { createInterface } from "node:readline/promises";
import { stdin as input, stdout as output } from "node:process";
import { Interpreter } from "./interpreter";
import { ModuleRunner } from "./module-runner";

function printUsage(): void {
  process.stderr.write(
    "Usage: npm run oshpyt:run -- <file1.oshpyt> [file2.oshpyt ...]\n"
  );
}

async function main(): Promise<void> {
  const files = process.argv.slice(2);

  if (files.length === 0) {
    printUsage();
    process.exitCode = 1;
    return;
  }

  const readline = createInterface({
    input,
    output,
  });

  try {
    const interpreter = new Interpreter(async (prompt) =>
      readline.question(prompt)
    );
    const runner = new ModuleRunner(interpreter);

    await runner.runFiles(files);
  } catch (error) {
    const message =
      error instanceof Error
        ? error.message
        : "Unknown Oshpyt runtime error.";

    process.stderr.write(`OSHPYT error: ${message}\n`);
    process.exitCode = 1;
  } finally {
    readline.close();
  }
}

void main();
