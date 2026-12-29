import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
import {
  BUILTIN_EXPRESSION_NAMES,
  type BuiltinCallExpr,
  type BuiltinExpressionName,
  type CallNode,
  type DefineNode,
  type Expr,
  type FunctionCallExpr,
  type MultiSubscriptExpr,
  type Node,
  type SliceExpr,
  type SourceLocation,
  type StatementNode,
  type SubscriptArg,
  type VariableTypeName,
} from "./parser";
import {
  isOpaqueValue,
  type OpaqueValue,
  OshpytNativeBridge,
} from "./native-llm";
import type { StdlibFn } from "./stdlib";

export type RuntimeDict = { [key: string]: RuntimeValue };

export type RuntimeValue =
  | string
  | number
  | boolean
  | RuntimeValue[]
  | RuntimeDict
  | OpaqueValue;

export type InputProvider = (prompt: string) => Promise<string>;
export type OutputHandler = (value: RuntimeValue) => void;

export class RuntimeError extends Error {}

class BreakSignal extends Error {}

class ContinueSignal extends Error {}

class ReturnSignal extends Error {
  constructor(readonly value: RuntimeValue | undefined) {
    super();
  }
}

type SlotTypeName = VariableTypeName | "Any";

type VariableSlot = {
  typeName: SlotTypeName;
  value?: RuntimeValue;
  initialized: boolean;
  isConstant: boolean;
};

const BUILTIN_EXPRESSION_SET = new Set<string>(BUILTIN_EXPRESSION_NAMES);

function isDict(value: RuntimeValue): value is RuntimeDict {
  return (
    typeof value === "object" &&
    value !== null &&
    !Array.isArray(value) &&
    !isOpaqueValue(value)
  );
}

class Environment {
  private readonly values = new Map<string, VariableSlot>();

  constructor(private readonly parent?: Environment) {}

  declare(name: string, typeName: VariableTypeName): void {
    if (this.values.has(name)) {
      throw new RuntimeError(`Variable "${name}" already exists in this scope.`);
    }

    this.values.set(name, {
      typeName,
      initialized: false,
      isConstant: false,
    });
  }

  define(
    name: string,
    value: RuntimeValue,
    typeName: SlotTypeName = "Any",
    isConstant = false
  ): void {
    if (this.values.has(name)) {
      throw new RuntimeError(`Variable "${name}" already exists in this scope.`);
    }

    this.values.set(name, {
      typeName,
      value: cloneRuntimeValue(value),
      initialized: true,
      isConstant,
    });
  }

  set(name: string, value: RuntimeValue): void {
    const slot = this.values.get(name);

    if (slot !== undefined) {
      if (slot.isConstant) {
        throw new RuntimeError(`Cannot reassign Constant "${name}".`);
      }
      this.checkType(slot.typeName, value, name);
      slot.value = cloneRuntimeValue(value);
      slot.initialized = true;
      return;
    }

    if (this.parent) {
      this.parent.set(name, value);
      return;
    }

    throw new RuntimeError(`Undeclared variable "${name}".`);
  }

  get(name: string): RuntimeValue {
    const slot = this.values.get(name);

    if (slot !== undefined) {
      if (!slot.initialized || slot.value === undefined) {
        throw new RuntimeError(
          `Variable "${name}" is used before being initialized.`
        );
      }

      return cloneRuntimeValue(slot.value);
    }

    if (this.parent) {
      return this.parent.get(name);
    }

    throw new RuntimeError(`Undefined variable "${name}".`);
  }

  getMutableList(name: string): RuntimeValue[] {
    const slot = this.values.get(name);

    if (slot !== undefined) {
      if (!slot.initialized || slot.value === undefined) {
        throw new RuntimeError(
          `Variable "${name}" is used before being initialized.`
        );
      }

      if (!Array.isArray(slot.value)) {
        throw new RuntimeError(`Variable "${name}" is not a List.`);
      }

      return slot.value;
    }

    if (this.parent) {
      return this.parent.getMutableList(name);
    }

    throw new RuntimeError(`Undefined variable "${name}".`);
  }

  private checkType(
    typeName: SlotTypeName,
    value: RuntimeValue,
    name: string
  ): void {
    if (typeName === "Any") {
      return;
    }

    let valid = false;
    switch (typeName) {
      case "String":
        valid = typeof value === "string";
        break;
      case "Number":
        valid = typeof value === "number";
        break;
      case "Boolean":
        valid = typeof value === "boolean";
        break;
      case "List":
        valid = Array.isArray(value);
        break;
      case "Dict":
        valid = isDict(value);
        break;
      case "Tensor":
        valid =
          (isOpaqueValue(value) &&
            (value.__oshpytType === "Tensor" || value.__oshpytType === "Loss")) ||
          typeof value === "number";
        break;
      case "Tokenizer":
        valid =
          (isOpaqueValue(value) && value.__oshpytType === "Tokenizer") ||
          typeof value === "number";
        break;
      case "Model":
        valid =
          (isOpaqueValue(value) && value.__oshpytType === "Model") ||
          typeof value === "number";
        break;
      case "Optimizer":
        valid =
          (isOpaqueValue(value) && value.__oshpytType === "Optimizer") ||
          typeof value === "number";
        break;
      case "DataLoader":
        valid =
          (isOpaqueValue(value) && value.__oshpytType === "DataLoader") ||
          typeof value === "number";
        break;
      case "Batch":
        valid = isOpaqueValue(value) && value.__oshpytType === "Batch";
        break;
      default:
        valid = true;
        break;
    }

    if (!valid) {
      throw new RuntimeError(
        `Type mismatch: variable "${name}" expects ${typeName}, received ${getRuntimeTypeName(value)}.`
      );
    }
  }
}

function getRuntimeTypeName(value: RuntimeValue): string {
  if (isOpaqueValue(value)) {
    return value.__oshpytType;
  }

  if (Array.isArray(value)) {
    return "List";
  }

  if (isDict(value)) {
    return "Dict";
  }

  if (typeof value === "string") {
    return "String";
  }

  if (typeof value === "number") {
    return "Number";
  }

  return "Boolean";
}

function cloneRuntimeValue(value: RuntimeValue): RuntimeValue {
  if (isOpaqueValue(value)) {
    return value;
  }

  if (Array.isArray(value)) {
    return value.map((item) => cloneRuntimeValue(item));
  }

  if (isDict(value)) {
    const copy: RuntimeDict = {};
    for (const key of Object.keys(value)) {
      copy[key] = cloneRuntimeValue(value[key]);
    }
    return copy;
  }

  return value;
}

export class Interpreter {
  private static readonly MAX_WHILE_ITERATIONS = 10_000;

  private readonly functions = new Map<string, DefineNode>();
  private readonly namespaces = new Map<string, Map<string, DefineNode>>();
  private readonly nativeNamespaces = new Map<string, Map<string, StdlibFn>>();
  private readonly global = new Environment();

  constructor(
    private readonly inputProvider: InputProvider = async () => {
      throw new RuntimeError(
        "Input is unavailable because no input provider was configured."
      );
    },
    private readonly nativeBridge = new OshpytNativeBridge(),
    private readonly outputHandler: OutputHandler = (value) => {
      console.log(value);
    }
  ) {}

  getInputProvider(): InputProvider {
    return this.inputProvider;
  }

  getNativeBridge(): OshpytNativeBridge {
    return this.nativeBridge;
  }

  getOutputHandler(): OutputHandler {
    return this.outputHandler;
  }

  register(nodes: Node[], sourceName = "<source>"): void {
    for (const node of nodes) {
      if (node.type !== "Define") {
        continue;
      }

      if (
        node.name === "Print" ||
        node.name === "Push" ||
        BUILTIN_EXPRESSION_SET.has(node.name)
      ) {
        throw new RuntimeError(
          `Cannot redefine reserved built-in "${node.name}" at ${sourceName}:${node.location.line}:${node.location.col}.`
        );
      }

      const existing = this.functions.get(node.name);

      if (existing) {
        throw new RuntimeError(
          `Duplicate function "${node.name}" at ${sourceName}:${node.location.line}:${node.location.col}; ` +
            `first defined at ${existing.location.line}:${existing.location.col}.`
        );
      }

      this.functions.set(node.name, node);
    }
  }

  getFunctions(): Map<string, DefineNode> {
    return new Map(this.functions);
  }

  registerNamespace(
    alias: string,
    functions: Map<string, DefineNode>
  ): void {
    if (this.namespaces.has(alias) || this.nativeNamespaces.has(alias)) {
      throw new RuntimeError(`Import alias "${alias}" already exists.`);
    }

    this.namespaces.set(alias, new Map(functions));
  }

  registerNativeNamespace(
    alias: string,
    functions: Map<string, StdlibFn>
  ): void {
    if (this.namespaces.has(alias) || this.nativeNamespaces.has(alias)) {
      throw new RuntimeError(`Import alias "${alias}" already exists.`);
    }

    this.nativeNamespaces.set(alias, new Map(functions));
  }

  async executeTopLevelCalls(nodes: Node[]): Promise<void> {
    for (const node of nodes) {
      if (node.type !== "Define" && node.type !== "Import") {
        await this.executeStatement(node, this.global, this.functions);
      }
    }
  }

  private async executeBlock(
    statements: StatementNode[],
    parentEnvironment: Environment,
    functions: Map<string, DefineNode>
  ): Promise<void> {
    const blockEnvironment = new Environment(parentEnvironment);

    for (const statement of statements) {
      await this.executeStatement(statement, blockEnvironment, functions);
    }
  }

  private async executeStatement(
    node: StatementNode,
    environment: Environment,
    functions: Map<string, DefineNode>
  ): Promise<void> {
    switch (node.type) {
      case "Create":
        environment.declare(node.name, node.typeName);
        return;

      case "Global":
        this.global.declare(node.name, node.typeName);
        return;

      case "Constant":
        environment.define(
          node.name,
          await this.evaluate(node.value, environment, functions),
          "Any",
          true
        );
        return;

      case "Set":
        environment.set(
          node.name,
          await this.evaluate(node.value, environment, functions)
        );
        return;

      case "Call":
        await this.executeCall(node, environment, functions);
        return;

      case "Return":
        throw new ReturnSignal(
          node.value !== undefined
            ? await this.evaluate(node.value, environment, functions)
            : undefined
        );

      case "Fail": {
        const msg = await this.evaluate(node.message, environment, functions);
        throw new RuntimeError(this.valueToString(msg));
      }

      case "Break":
        throw new BreakSignal();

      case "Continue":
        throw new ContinueSignal();

      case "Block":
        await this.executeBlock(node.statements, environment, functions);
        return;

      case "When": {
        const condition = await this.evaluate(
          node.condition,
          environment,
          functions
        );

        if (typeof condition !== "boolean") {
          throw new RuntimeError(
            `Condition in When statement must evaluate to Boolean at ${node.location.line}:${node.location.col}.`
          );
        }

        const branch = condition ? node.thenBranch : node.elseBranch;

        if (branch) {
          await this.executeBlock(branch, environment, functions);
        }

        return;
      }

      case "Repeat": {
        const count = await this.evaluate(node.count, environment, functions);

        if (typeof count !== "number") {
          throw new RuntimeError(
            `Repeat count must evaluate to Number at ${node.location.line}:${node.location.col}.`
          );
        }

        if (!Number.isInteger(count) || count < 0) {
          throw new RuntimeError(
            `Repeat count must be a non-negative integer at ${node.location.line}:${node.location.col}.`
          );
        }

        for (let index = 0; index < count; index += 1) {
          try {
            await this.executeBlock(node.body, environment, functions);
          } catch (error) {
            if (error instanceof BreakSignal) {
              return;
            }

            if (error instanceof ContinueSignal) {
              continue;
            }

            throw error;
          }
        }

        return;
      }

      case "While": {
        let iterations = 0;

        while (true) {
          const condition = await this.evaluate(
            node.condition,
            environment,
            functions
          );

          if (typeof condition !== "boolean") {
            throw new RuntimeError(
              `Condition in While statement must evaluate to Boolean at ${node.location.line}:${node.location.col}.`
            );
          }

          if (!condition) {
            return;
          }

          if (iterations >= Interpreter.MAX_WHILE_ITERATIONS) {
            throw new RuntimeError(
              `While loop exceeded the maximum of ${Interpreter.MAX_WHILE_ITERATIONS} iterations at ${node.location.line}:${node.location.col}.`
            );
          }

          iterations += 1;

          try {
            await this.executeBlock(node.body, environment, functions);
          } catch (error) {
            if (error instanceof BreakSignal) {
              return;
            }

            if (error instanceof ContinueSignal) {
              continue;
            }

            throw error;
          }
        }
      }
    }
  }

  private async executeCall(
    node: CallNode,
    environment: Environment,
    functions: Map<string, DefineNode>
  ): Promise<void> {
    if (node.namespace !== undefined) {
      await this.callNamespacedFunction(
        node.namespace,
        node.name,
        node.args,
        node.location.line,
        node.location.col,
        environment
      );
      return;
    }

    if (node.name === "Print") {
      this.expectStatementArguments(node, 1);
      this.outputHandler(await this.evaluate(node.args[0], environment, functions));
      return;
    }

    if (node.name === "Push") {
      this.expectStatementArguments(node, 2);

      const listArgument = node.args[0];

      if (listArgument.type !== "Identifier") {
        throw new RuntimeError(
          `Push expects a List variable as its first argument at ${node.location.line}:${node.location.col}.`
        );
      }

      const list = environment.getMutableList(listArgument.name);

      list.push(
        cloneRuntimeValue(
          await this.evaluate(node.args[1], environment, functions)
        )
      );

      return;
    }

    if (BUILTIN_EXPRESSION_SET.has(node.name)) {
      await this.evaluateBuiltinCall(
        {
          type: "BuiltinCall",
          name: node.name as BuiltinExpressionName,
          args: node.args,
          location: node.location,
        },
        environment,
        functions
      );
      return;
    }

    await this.callUserFunction(
      node.name,
      node.args,
      node.location.line,
      node.location.col,
      environment,
      functions
    );
  }

  private async evaluate(
    expression: Expr,
    environment: Environment,
    functions: Map<string, DefineNode>
  ): Promise<RuntimeValue> {
    switch (expression.type) {
      case "StringLiteral":
      case "NumberLiteral":
      case "BooleanLiteral":
        return expression.value;

      case "ListLiteral": {
        const values: RuntimeValue[] = [];

        for (const element of expression.elements) {
          values.push(
            cloneRuntimeValue(
              await this.evaluate(element, environment, functions)
            )
          );
        }

        return values;
      }

      case "DictLiteral": {
        const dict: RuntimeDict = {};
        for (const entry of expression.entries) {
          const key = await this.evaluate(entry.key, environment, functions);
          if (typeof key !== "string") {
            throw new RuntimeError(
              `Dictionary key must be String at ${expression.location.line}:${expression.location.col}.`
            );
          }
          dict[key] = cloneRuntimeValue(
            await this.evaluate(entry.value, environment, functions)
          );
        }
        return dict;
      }

      case "TensorLiteral": {
        const nested = await this.evaluate(expression.data, environment, functions);
        return this.nativeBridge.v31TensorFromNested(nested);
      }

      case "Index":
        return this.evaluateIndex(
          await this.evaluate(expression.target, environment, functions),
          await this.evaluate(expression.index, environment, functions),
          expression.location
        );

      case "Slice":
        return this.evaluateSlice(expression, environment, functions);

      case "MultiSubscript":
        return this.evaluateMultiSubscript(expression, environment, functions);

      case "PropertyAccess":
        return this.evaluatePropertyAccess(
          await this.evaluate(expression.target, environment, functions),
          expression.property,
          expression.location
        );

      case "BuiltinCall":
        return this.evaluateBuiltinCall(expression, environment, functions);

      case "FunctionCall":
        return this.evaluateFunctionCall(expression, environment, functions);

      case "Identifier":
        return environment.get(expression.name);

      case "Unary": {
        const operand = await this.evaluate(
          expression.operand,
          environment,
          functions
        );

        if (expression.operator === "not") {
          if (typeof operand !== "boolean") {
            throw new RuntimeError(
              `Operator "not" expects Boolean operand at ${expression.location.line}:${expression.location.col}.`
            );
          }

          return !operand;
        }

        if (typeof operand !== "number") {
          throw new RuntimeError(
            `Operator "-" expects Number operand at ${expression.location.line}:${expression.location.col}.`
          );
        }

        return -operand;
      }

      case "Binary":
        return this.evaluateBinary(expression, environment, functions);
    }
  }

  private async evaluateIndex(
    target: RuntimeValue,
    index: RuntimeValue,
    loc: SourceLocation
  ): Promise<RuntimeValue> {
    if (isOpaqueValue(target) && target.__oshpytType === "Tensor") {
      const idx = this.requireNumber(index, "Tensor index", loc);
      return this.nativeBridge.v31TensorSubscript(target, [
        { kind: "Index", index: idx },
      ]);
    }

    if (typeof target === "string" || Array.isArray(target)) {
      if (typeof index !== "number" || !Number.isInteger(index) || index < 0) {
        throw new RuntimeError(
          `Index must be a non-negative integer at ${loc.line}:${loc.col}.`
        );
      }

      if (index >= target.length) {
        throw new RuntimeError(
          `Index ${index} is out of bounds at ${loc.line}:${loc.col}.`
        );
      }

      return typeof target === "string"
        ? target[index]
        : cloneRuntimeValue(target[index]);
    }

    if (isDict(target)) {
      if (typeof index !== "string") {
        throw new RuntimeError(
          `Dictionary index must be a String at ${loc.line}:${loc.col}.`
        );
      }

      if (!Object.prototype.hasOwnProperty.call(target, index)) {
        throw new RuntimeError(
          `Key "${index}" not found in Dict at ${loc.line}:${loc.col}.`
        );
      }

      return cloneRuntimeValue(target[index]);
    }

    throw new RuntimeError(
      `Cannot index value of type ${getRuntimeTypeName(target)} at ${loc.line}:${loc.col}.`
    );
  }

  private async evalSubscriptArg(
    sub: SubscriptArg,
    environment: Environment,
    functions: Map<string, DefineNode>,
    loc: SourceLocation
  ): Promise<{
    kind: "Index" | "Slice";
    index?: number;
    start?: number;
    stop?: number;
    stride?: number;
  }> {
    if (sub.kind === "Index") {
      const val = await this.evaluate(sub.expr, environment, functions);
      return { kind: "Index", index: this.requireNumber(val, "Subscript", loc) };
    }

    const start =
      sub.start !== undefined
        ? this.requireNumber(await this.evaluate(sub.start, environment, functions), "Slice", loc)
        : undefined;
    const stop =
      sub.stop !== undefined
        ? this.requireNumber(await this.evaluate(sub.stop, environment, functions), "Slice", loc)
        : undefined;
    const stride =
      sub.stride !== undefined
        ? this.requireNumber(await this.evaluate(sub.stride, environment, functions), "Slice", loc)
        : undefined;

    return { kind: "Slice", start, stop, stride };
  }

  private async evaluateSlice(
    expr: SliceExpr,
    environment: Environment,
    functions: Map<string, DefineNode>
  ): Promise<RuntimeValue> {
    const target = await this.evaluate(expr.target, environment, functions);
    const sub = await this.evalSubscriptArg(
      { kind: "Slice", start: expr.start, stop: expr.stop, stride: expr.stride },
      environment,
      functions,
      expr.location
    );

    if (isOpaqueValue(target) && target.__oshpytType === "Tensor") {
      return this.nativeBridge.v31TensorSubscript(target, [sub]);
    }

    if (typeof target === "string" || Array.isArray(target)) {
      const stride = sub.stride ?? 1;
      if (!Number.isInteger(stride) || stride <= 0) {
        throw new RuntimeError(
          `Slice stride must be a positive integer at ${expr.location.line}:${expr.location.col}.`
        );
      }
      const start = Math.max(0, Math.min(target.length, sub.start ?? 0));
      const stop = Math.max(0, Math.min(target.length, sub.stop ?? target.length));

      if (typeof target === "string") {
        let out = "";
        for (let i = start; i < stop; i += stride) {
          out += target[i];
        }
        return out;
      }

      const out: RuntimeValue[] = [];
      for (let i = start; i < stop; i += stride) {
        out.push(cloneRuntimeValue(target[i]));
      }
      return out;
    }

    throw new RuntimeError(
      `Cannot slice value of type ${getRuntimeTypeName(target)} at ${expr.location.line}:${expr.location.col}.`
    );
  }

  private async evaluateMultiSubscript(
    expr: MultiSubscriptExpr,
    environment: Environment,
    functions: Map<string, DefineNode>
  ): Promise<RuntimeValue> {
    const target = await this.evaluate(expr.target, environment, functions);
    if (!isOpaqueValue(target) || target.__oshpytType !== "Tensor") {
      throw new RuntimeError(
        `Multi-dimensional subscripting requires Tensor at ${expr.location.line}:${expr.location.col}.`
      );
    }

    const evaluatedSubs = [];
    for (const sub of expr.subscripts) {
      evaluatedSubs.push(
        await this.evalSubscriptArg(sub, environment, functions, expr.location)
      );
    }

    return this.nativeBridge.v31TensorSubscript(target, evaluatedSubs);
  }

  private evaluatePropertyAccess(
    target: RuntimeValue,
    property: string,
    loc: SourceLocation
  ): RuntimeValue {
    if (isOpaqueValue(target)) {
      if (target.__oshpytType === "Batch" && target.meta) {
        if (property === "inputs") {
          return target.meta.inputs as RuntimeValue;
        }
        if (property === "targets") {
          return target.meta.targets as RuntimeValue;
        }
      }
      if (target.__oshpytType === "Tensor" && target.shape) {
        if (property === "shape") {
          return [...target.shape];
        }
        if (property === "rows") {
          return target.shape[0];
        }
        if (property === "cols") {
          return target.shape[1] ?? 1;
        }
      }
      throw new RuntimeError(
        `Unsupported property "${property}" on ${target.__oshpytType} at ${loc.line}:${loc.col}.`
      );
    }

    if (isDict(target)) {
      if (Object.prototype.hasOwnProperty.call(target, property)) {
        return cloneRuntimeValue(target[property]);
      }
      if (property === "length") {
        return Object.keys(target).length;
      }
      throw new RuntimeError(
        `Property "${property}" not found in Dict at ${loc.line}:${loc.col}.`
      );
    }

    if (
      property === "length" &&
      (typeof target === "string" || Array.isArray(target))
    ) {
      return target.length;
    }

    throw new RuntimeError(
      `Unsupported property "${property}" on ${getRuntimeTypeName(target)} at ${loc.line}:${loc.col}.`
    );
  }

  private async evaluateFunctionCall(
    expression: FunctionCallExpr,
    environment: Environment,
    functions: Map<string, DefineNode>
  ): Promise<RuntimeValue> {
    const value =
      expression.namespace === undefined
        ? await this.callUserFunction(
            expression.name,
            expression.args,
            expression.location.line,
            expression.location.col,
            environment,
            functions
          )
        : await this.callNamespacedFunction(
            expression.namespace,
            expression.name,
            expression.args,
            expression.location.line,
            expression.location.col,
            environment
          );

    if (value === undefined) {
      const fullName =
        expression.namespace === undefined
          ? expression.name
          : `${expression.namespace}.${expression.name}`;

      throw new RuntimeError(
        `Function "${fullName}" did not Return a value at ${expression.location.line}:${expression.location.col}.`
      );
    }

    return value;
  }

  private async callNamespacedFunction(
    namespace: string,
    name: string,
    args: Expr[],
    line: number,
    col: number,
    callerEnvironment: Environment
  ): Promise<RuntimeValue | undefined> {
    const functions = this.namespaces.get(namespace);

    if (functions) {
      const definition = functions.get(name);

      if (!definition) {
        throw new RuntimeError(
          `Undefined function "${namespace}.${name}" at ${line}:${col}.`
        );
      }

      if (args.length !== definition.params.length) {
        throw new RuntimeError(
          `Function "${namespace}.${name}" expects ${definition.params.length} argument(s), received ${args.length} at ${line}:${col}.`
        );
      }

      return this.callUserFunction(
        name,
        args,
        line,
        col,
        callerEnvironment,
        functions
      );
    }

    const nativeFns = this.nativeNamespaces.get(namespace);
    if (!nativeFns) {
      throw new RuntimeError(`Undefined namespace "${namespace}" at ${line}:${col}.`);
    }

    const fn = nativeFns.get(name);
    if (!fn) {
      throw new RuntimeError(
        `Undefined function "${namespace}.${name}" at ${line}:${col}.`
      );
    }

    const evaled: RuntimeValue[] = [];
    for (const arg of args) {
      evaled.push(await this.evaluate(arg, callerEnvironment, this.functions));
    }

    return (await fn(evaled, { line, col })) as RuntimeValue;
  }

  private async callUserFunction(
    name: string,
    args: Expr[],
    line: number,
    col: number,
    callerEnvironment: Environment,
    functions: Map<string, DefineNode>
  ): Promise<RuntimeValue | undefined> {
    const definition = functions.get(name);

    if (!definition) {
      throw new RuntimeError(`Undefined function "${name}" at ${line}:${col}.`);
    }

    if (args.length !== definition.params.length) {
      throw new RuntimeError(
        `Function "${name}" expects ${definition.params.length} argument(s), received ${args.length} at ${line}:${col}.`
      );
    }

    const argumentValues: RuntimeValue[] = [];

    for (const argument of args) {
      argumentValues.push(
        await this.evaluate(argument, callerEnvironment, functions)
      );
    }

    const local = new Environment(callerEnvironment);

    for (let index = 0; index < definition.params.length; index += 1) {
      local.define(definition.params[index], argumentValues[index]);
    }

    try {
      for (const statement of definition.body) {
        await this.executeStatement(statement, local, functions);
      }
    } catch (error) {
      if (error instanceof ReturnSignal) {
        return error.value === undefined
          ? undefined
          : cloneRuntimeValue(error.value);
      }

      throw error;
    }

    return undefined;
  }

  private async evalArgs(
    expression: BuiltinCallExpr,
    expected: number,
    environment: Environment,
    functions: Map<string, DefineNode>
  ): Promise<RuntimeValue[]> {
    this.expectExpressionArguments(expression, expected);
    const values: RuntimeValue[] = [];
    for (const arg of expression.args) {
      values.push(await this.evaluate(arg, environment, functions));
    }
    return values;
  }

  private requireNumber(
    value: RuntimeValue,
    fnName: string,
    loc: SourceLocation
  ): number {
    if (typeof value !== "number" || !Number.isFinite(value)) {
      throw new RuntimeError(
        `${fnName} expects a finite Number argument at ${loc.line}:${loc.col}.`
      );
    }
    return value;
  }

  private requireString(
    value: RuntimeValue,
    fnName: string,
    loc: SourceLocation
  ): string {
    if (typeof value !== "string") {
      throw new RuntimeError(
        `${fnName} expects a String argument at ${loc.line}:${loc.col}.`
      );
    }
    return value;
  }

  private requireTensorRef(
    value: RuntimeValue,
    fnName: string,
    loc: SourceLocation
  ): number | OpaqueValue {
    if (typeof value === "number") return value;
    if (isOpaqueValue(value) && value.__oshpytType === "Tensor") return value;
    throw new RuntimeError(
      `${fnName} expects a Tensor argument at ${loc.line}:${loc.col}.`
    );
  }

  private async evaluateBuiltinCall(
    expression: BuiltinCallExpr,
    environment: Environment,
    functions: Map<string, DefineNode>
  ): Promise<RuntimeValue> {
    const loc = expression.location;
    const name = expression.name;

    switch (name) {
      case "Length": {
        const [arg] = await this.evalArgs(expression, 1, environment, functions);
        if (!Array.isArray(arg) && typeof arg !== "string") {
          throw new RuntimeError(
            `Length expects a List argument at ${loc.line}:${loc.col}.`
          );
        }
        return arg.length;
      }

      case "Get": {
        this.expectExpressionArguments(expression, 2);
        const list = await this.evaluate(expression.args[0], environment, functions);
        if (!Array.isArray(list)) {
          throw new RuntimeError(
            `Get expects a List as its first argument at ${loc.line}:${loc.col}.`
          );
        }
        const index = await this.evaluateListIndex(
          expression.args[1],
          environment,
          expression,
          functions
        );
        if (index >= list.length) {
          throw new RuntimeError(
            `List index ${index} is out of bounds at ${loc.line}:${loc.col}.`
          );
        }
        return cloneRuntimeValue(list[index]);
      }

      case "Pop": {
        this.expectExpressionArguments(expression, 1);
        const listArgument = expression.args[0];
        if (listArgument.type !== "Identifier") {
          throw new RuntimeError(
            `Pop expects a List variable as its argument at ${loc.line}:${loc.col}.`
          );
        }
        const list = environment.getMutableList(listArgument.name);
        if (list.length === 0) {
          throw new RuntimeError(
            `Cannot Pop from an empty List at ${loc.line}:${loc.col}.`
          );
        }
        return cloneRuntimeValue(list.pop() as RuntimeValue);
      }

      case "ToString": {
        const [arg] = await this.evalArgs(expression, 1, environment, functions);
        return this.valueToString(arg);
      }

      case "ToNumber": {
        const [arg] = await this.evalArgs(expression, 1, environment, functions);
        if (typeof arg !== "string") {
          throw new RuntimeError(
            `ToNumber expects a String argument at ${loc.line}:${loc.col}.`
          );
        }
        const normalized = arg.trim();
        if (normalized === "" || !Number.isFinite(Number(normalized))) {
          throw new RuntimeError(
            `ToNumber could not convert "${arg}" to Number at ${loc.line}:${loc.col}.`
          );
        }
        return Number(normalized);
      }

      case "TypeOf": {
        const [arg] = await this.evalArgs(expression, 1, environment, functions);
        return getRuntimeTypeName(arg);
      }

      case "Input": {
        const [prompt] = await this.evalArgs(expression, 1, environment, functions);
        if (typeof prompt !== "string") {
          throw new RuntimeError(
            `Input expects a String prompt at ${loc.line}:${loc.col}.`
          );
        }
        return this.inputProvider(prompt);
      }

      case "Exp": {
        const [x] = await this.evalArgs(expression, 1, environment, functions);
        return Math.exp(this.requireNumber(x, name, loc));
      }

      case "Log": {
        const [x] = await this.evalArgs(expression, 1, environment, functions);
        const n = this.requireNumber(x, name, loc);
        if (n <= 0) {
          throw new RuntimeError(`Log expects a positive Number at ${loc.line}:${loc.col}.`);
        }
        return Math.log(n);
      }

      case "Sqrt": {
        const [x] = await this.evalArgs(expression, 1, environment, functions);
        const n = this.requireNumber(x, name, loc);
        if (n < 0) {
          throw new RuntimeError(`Sqrt expects a non-negative Number at ${loc.line}:${loc.col}.`);
        }
        return Math.sqrt(n);
      }

      case "Pow": {
        const [base, exp] = await this.evalArgs(expression, 2, environment, functions);
        return Math.pow(
          this.requireNumber(base, name, loc),
          this.requireNumber(exp, name, loc)
        );
      }

      case "Abs": {
        const [x] = await this.evalArgs(expression, 1, environment, functions);
        return Math.abs(this.requireNumber(x, name, loc));
      }

      case "Floor": {
        const [x] = await this.evalArgs(expression, 1, environment, functions);
        return Math.floor(this.requireNumber(x, name, loc));
      }

      case "Sin": {
        const [x] = await this.evalArgs(expression, 1, environment, functions);
        return Math.sin(this.requireNumber(x, name, loc));
      }

      case "Cos": {
        const [x] = await this.evalArgs(expression, 1, environment, functions);
        return Math.cos(this.requireNumber(x, name, loc));
      }

      case "Slice": {
        const [seq, startVal, endVal] = await this.evalArgs(
          expression,
          3,
          environment,
          functions
        );
        const start = this.requireNumber(startVal, name, loc);
        const end = this.requireNumber(endVal, name, loc);
        if (typeof seq === "string") {
          return seq.slice(start, end);
        }
        if (Array.isArray(seq)) {
          return seq.slice(start, end).map((item) => cloneRuntimeValue(item));
        }
        throw new RuntimeError(
          `Slice expects String or List as first argument at ${loc.line}:${loc.col}.`
        );
      }

      case "Split": {
        const [strVal, sepVal] = await this.evalArgs(
          expression,
          2,
          environment,
          functions
        );
        const str = this.requireString(strVal, name, loc);
        const sep = this.requireString(sepVal, name, loc);
        return str.split(sep);
      }

      case "Join": {
        const [listVal, sepVal] = await this.evalArgs(
          expression,
          2,
          environment,
          functions
        );
        if (!Array.isArray(listVal)) {
          throw new RuntimeError(`Join expects a List as first argument at ${loc.line}:${loc.col}.`);
        }
        const sep = this.requireString(sepVal, name, loc);
        return listVal.map((item) => this.valueToString(item)).join(sep);
      }

      case "Contains": {
        const [container, item] = await this.evalArgs(
          expression,
          2,
          environment,
          functions
        );
        if (typeof container === "string") {
          return container.includes(this.requireString(item, name, loc));
        }
        if (Array.isArray(container)) {
          return container.some((el) => this.valuesEqual(el, item));
        }
        if (isDict(container)) {
          return Object.prototype.hasOwnProperty.call(
            container,
            this.requireString(item, name, loc)
          );
        }
        throw new RuntimeError(
          `Contains expects String, List, or Dict as first argument at ${loc.line}:${loc.col}.`
        );
      }

      case "CharCode": {
        const [strVal] = await this.evalArgs(expression, 1, environment, functions);
        const str = this.requireString(strVal, name, loc);
        if (str.length === 0) {
          throw new RuntimeError(`CharCode expects a non-empty String at ${loc.line}:${loc.col}.`);
        }
        return str.charCodeAt(0);
      }

      case "Keys": {
        const [dictVal] = await this.evalArgs(expression, 1, environment, functions);
        if (!isDict(dictVal)) {
          throw new RuntimeError(`Keys expects a Dict argument at ${loc.line}:${loc.col}.`);
        }
        return Object.keys(dictVal);
      }

      case "ReadFile": {
        const [filePathVal] = await this.evalArgs(expression, 1, environment, functions);
        const filePath = this.requireString(filePathVal, name, loc);
        return readFileSync(filePath, "utf8");
      }

      case "WriteFile": {
        const [filePathVal, contentVal] = await this.evalArgs(
          expression,
          2,
          environment,
          functions
        );
        const filePath = this.requireString(filePathVal, name, loc);
        const content = this.requireString(contentVal, name, loc);
        mkdirSync(dirname(filePath), { recursive: true });
        writeFileSync(filePath, content, "utf8");
        return true;
      }

      case "FileExists": {
        const [filePathVal] = await this.evalArgs(expression, 1, environment, functions);
        return existsSync(this.requireString(filePathVal, name, loc));
      }

      case "TensorAllocate": {
        const [rowsVal, colsVal] = await this.evalArgs(
          expression,
          2,
          environment,
          functions
        );
        return this.nativeBridge.tensorAllocate(
          this.requireNumber(rowsVal, name, loc),
          this.requireNumber(colsVal, name, loc)
        );
      }

      case "TensorFromList": {
        const [listVal, rowsVal, colsVal] = await this.evalArgs(
          expression,
          3,
          environment,
          functions
        );
        if (!Array.isArray(listVal)) {
          throw new RuntimeError(
            `TensorFromList expects a List of Numbers as first argument at ${loc.line}:${loc.col}.`
          );
        }
        const numbers = listVal.map((item) => this.requireNumber(item, name, loc));
        return this.nativeBridge.tensorFromList(
          numbers,
          this.requireNumber(rowsVal, name, loc),
          this.requireNumber(colsVal, name, loc)
        );
      }

      case "TensorToList": {
        const [handleVal] = await this.evalArgs(expression, 1, environment, functions);
        return this.nativeBridge.tensorToList(this.requireTensorRef(handleVal, name, loc));
      }

      case "TensorMatmul": {
        const [aVal, bVal] = await this.evalArgs(expression, 2, environment, functions);
        return this.nativeBridge.tensorMatmul(
          this.requireTensorRef(aVal, name, loc),
          this.requireTensorRef(bVal, name, loc)
        );
      }

      case "TensorAdd": {
        const [aVal, bVal] = await this.evalArgs(expression, 2, environment, functions);
        return this.nativeBridge.tensorAdd(
          this.requireTensorRef(aVal, name, loc),
          this.requireTensorRef(bVal, name, loc)
        );
      }

      case "TensorSub": {
        const [aVal, bVal] = await this.evalArgs(expression, 2, environment, functions);
        return this.nativeBridge.tensorSub(
          this.requireTensorRef(aVal, name, loc),
          this.requireTensorRef(bVal, name, loc)
        );
      }

      case "TensorMul": {
        const [aVal, bVal] = await this.evalArgs(expression, 2, environment, functions);
        return this.nativeBridge.tensorMul(
          this.requireTensorRef(aVal, name, loc),
          this.requireTensorRef(bVal, name, loc)
        );
      }

      case "TensorScale": {
        const [hVal, factorVal] = await this.evalArgs(
          expression,
          2,
          environment,
          functions
        );
        return this.nativeBridge.tensorScale(
          this.requireTensorRef(hVal, name, loc),
          this.requireNumber(factorVal, name, loc)
        );
      }

      case "TensorRelu": {
        const [hVal] = await this.evalArgs(expression, 1, environment, functions);
        return this.nativeBridge.tensorRelu(this.requireTensorRef(hVal, name, loc));
      }

      case "TensorGelu": {
        const [hVal] = await this.evalArgs(expression, 1, environment, functions);
        return this.nativeBridge.tensorGelu(this.requireTensorRef(hVal, name, loc));
      }

      case "TensorSoftmax": {
        const [hVal] = await this.evalArgs(expression, 1, environment, functions);
        return this.nativeBridge.tensorSoftmax(this.requireTensorRef(hVal, name, loc));
      }

      case "TensorDestroy": {
        const [hVal] = await this.evalArgs(expression, 1, environment, functions);
        return this.nativeBridge.tensorDestroy(this.requireTensorRef(hVal, name, loc));
      }

      case "LoadModel": {
        const [dirVal] = await this.evalArgs(expression, 1, environment, functions);
        return this.nativeBridge.loadModel(this.requireString(dirVal, name, loc));
      }

      case "TrainModel": {
        const [corpusVal, dirVal, epochsVal, lrVal] = await this.evalArgs(
          expression,
          4,
          environment,
          functions
        );
        return this.nativeBridge.trainModel(
          this.requireString(corpusVal, name, loc),
          this.requireString(dirVal, name, loc),
          this.requireNumber(epochsVal, name, loc),
          this.requireNumber(lrVal, name, loc)
        );
      }

      case "GenerateText": {
        const [handleVal, promptVal, maxTokensVal, tempVal] = await this.evalArgs(
          expression,
          4,
          environment,
          functions
        );
        return this.nativeBridge.generateText(
          this.requireNumber(handleVal, name, loc),
          this.requireString(promptVal, name, loc),
          this.requireNumber(maxTokensVal, name, loc),
          this.requireNumber(tempVal, name, loc)
        );
      }

      case "TokenizeText": {
        const [handleVal, textVal] = await this.evalArgs(
          expression,
          2,
          environment,
          functions
        );
        return this.nativeBridge.tokenizeText(
          this.requireNumber(handleVal, name, loc),
          this.requireString(textVal, name, loc)
        );
      }

      case "DecodeTokens": {
        const [handleVal, idsVal] = await this.evalArgs(
          expression,
          2,
          environment,
          functions
        );
        if (!Array.isArray(idsVal)) {
          throw new RuntimeError(`DecodeTokens expects List of token IDs at ${loc.line}:${loc.col}.`);
        }
        return this.nativeBridge.decodeTokensForModel(
          this.requireNumber(handleVal, name, loc),
          idsVal.map((v) => this.requireNumber(v, name, loc))
        );
      }

      case "TopKSample": {
        const [logitsVal, tempVal, topKVal] = await this.evalArgs(
          expression,
          3,
          environment,
          functions
        );
        return this.nativeBridge.v31TopKSample(
          this.requireTensorRef(logitsVal, name, loc),
          this.requireNumber(tempVal, name, loc),
          this.requireNumber(topKVal, name, loc)
        );
      }

      case "ModelInfo": {
        const [handleVal] = await this.evalArgs(expression, 1, environment, functions);
        return this.nativeBridge.modelInfo(this.requireNumber(handleVal, name, loc));
      }

      case "DestroyModel": {
        const [handleVal] = await this.evalArgs(expression, 1, environment, functions);
        return this.nativeBridge.destroyModel(this.requireNumber(handleVal, name, loc));
      }
    }
  }

  private expectStatementArguments(node: CallNode, expected: number): void {
    if (node.args.length !== expected) {
      throw new RuntimeError(
        `${node.name} expects ${expected} argument${expected === 1 ? "" : "s"} at ${node.location.line}:${node.location.col}.`
      );
    }
  }

  private expectExpressionArguments(
    expression: BuiltinCallExpr,
    expected: number
  ): void {
    if (expression.args.length !== expected) {
      throw new RuntimeError(
        `${expression.name} expects ${expected} argument${expected === 1 ? "" : "s"} at ${expression.location.line}:${expression.location.col}.`
      );
    }
  }

  private async evaluateListIndex(
    expression: Expr,
    environment: Environment,
    builtin: BuiltinCallExpr,
    functions: Map<string, DefineNode>
  ): Promise<number> {
    const value = await this.evaluate(expression, environment, functions);

    if (typeof value !== "number" || !Number.isInteger(value) || value < 0) {
      throw new RuntimeError(
        `Get index must be a non-negative integer at ${builtin.location.line}:${builtin.location.col}.`
      );
    }

    return value;
  }

  private async evaluateBinary(
    expression: Extract<Expr, { type: "Binary" }>,
    environment: Environment,
    functions: Map<string, DefineNode>
  ): Promise<RuntimeValue> {
    const left = await this.evaluate(expression.left, environment, functions);

    if (expression.operator === "and") {
      if (typeof left !== "boolean") {
        throw new RuntimeError(
          `Operator "and" expects Boolean operands at ${expression.location.line}:${expression.location.col}.`
        );
      }

      if (!left) {
        return false;
      }

      const right = await this.evaluate(
        expression.right,
        environment,
        functions
      );

      if (typeof right !== "boolean") {
        throw new RuntimeError(
          `Operator "and" expects Boolean operands at ${expression.location.line}:${expression.location.col}.`
        );
      }

      return right;
    }

    if (expression.operator === "or") {
      if (typeof left !== "boolean") {
        throw new RuntimeError(
          `Operator "or" expects Boolean operands at ${expression.location.line}:${expression.location.col}.`
        );
      }

      if (left) {
        return true;
      }

      const right = await this.evaluate(
        expression.right,
        environment,
        functions
      );

      if (typeof right !== "boolean") {
        throw new RuntimeError(
          `Operator "or" expects Boolean operands at ${expression.location.line}:${expression.location.col}.`
        );
      }

      return right;
    }

    const right = await this.evaluate(expression.right, environment, functions);

    if (expression.operator === "+") {
      if (typeof left === "number" && typeof right === "number") {
        return left + right;
      }

      if (typeof left === "string" && typeof right === "string") {
        return left + right;
      }

      if (Array.isArray(left) && Array.isArray(right)) {
        return [
          ...left.map((item) => cloneRuntimeValue(item)),
          ...right.map((item) => cloneRuntimeValue(item)),
        ];
      }

      if (Array.isArray(left) || Array.isArray(right)) {
        throw new RuntimeError(
          `Operator "+" expects two Lists when adding Lists at ${expression.location.line}:${expression.location.col}.`
        );
      }

      throw new RuntimeError(
        `Operator "+" expects two Numbers or two Strings at ${expression.location.line}:${expression.location.col}.`
      );
    }

    if (
      expression.operator === "-" ||
      expression.operator === "*" ||
      expression.operator === "/" ||
      expression.operator === "%"
    ) {
      if (typeof left !== "number" || typeof right !== "number") {
        throw new RuntimeError(
          `Operator "${expression.operator}" expects Number operands at ${expression.location.line}:${expression.location.col}.`
        );
      }

      switch (expression.operator) {
        case "-":
          return left - right;

        case "*":
          return left * right;

        case "/":
          if (right === 0) {
            throw new RuntimeError(
              `Division by zero at ${expression.location.line}:${expression.location.col}.`
            );
          }

          return left / right;

        case "%":
          if (right === 0) {
            throw new RuntimeError(
              `Modulo by zero at ${expression.location.line}:${expression.location.col}.`
            );
          }

          return left % right;
      }
    }

    if (expression.operator === "==") {
      return this.valuesEqual(left, right);
    }

    if (expression.operator === "!=") {
      return !this.valuesEqual(left, right);
    }

    if (typeof left !== "number" || typeof right !== "number") {
      throw new RuntimeError(
        `Operator "${expression.operator}" expects Number operands at ${expression.location.line}:${expression.location.col}.`
      );
    }

    switch (expression.operator) {
      case "<":
        return left < right;

      case "<=":
        return left <= right;

      case ">":
        return left > right;

      case ">=":
        return left >= right;

      default:
        throw new RuntimeError(
          `Unsupported operator "${expression.operator}".`
        );
    }
  }

  private valueToString(value: RuntimeValue): string {
    if (isOpaqueValue(value)) {
      const shapeStr = value.shape ? ` shape=[${value.shape.join(", ")}]` : "";
      return `<${value.__oshpytType} #${value.handle}${shapeStr}>`;
    }

    if (Array.isArray(value)) {
      return `[${value.map((item) => this.valueToString(item)).join(", ")}]`;
    }

    if (isDict(value)) {
      const pairs = Object.keys(value).map(
        (key) => `"${key}": ${this.valueToString(value[key])}`
      );
      return `{${pairs.join(", ")}}`;
    }

    return String(value);
  }

  private valuesEqual(left: RuntimeValue, right: RuntimeValue): boolean {
    if (isOpaqueValue(left) || isOpaqueValue(right)) {
      return (
        isOpaqueValue(left) &&
        isOpaqueValue(right) &&
        left.__oshpytType === right.__oshpytType &&
        left.handle === right.handle
      );
    }

    if (Array.isArray(left) || Array.isArray(right)) {
      if (!Array.isArray(left) || !Array.isArray(right)) {
        return false;
      }

      if (left.length !== right.length) {
        return false;
      }

      return left.every((value, index) =>
        this.valuesEqual(value, right[index])
      );
    }

    if (isDict(left) || isDict(right)) {
      if (!isDict(left) || !isDict(right)) {
        return false;
      }

      const leftKeys = Object.keys(left);
      const rightKeys = Object.keys(right);
      if (leftKeys.length !== rightKeys.length) {
        return false;
      }

      return leftKeys.every(
        (key) =>
          Object.prototype.hasOwnProperty.call(right, key) &&
          this.valuesEqual(left[key], right[key])
      );
    }

    return left === right;
  }
}
