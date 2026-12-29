import type { Token, TokenType } from "./lexer";

export class ParserError extends Error {}

export type SourceLocation = {
  line: number;
  col: number;
};

export const BUILTIN_EXPRESSION_NAMES = [
  "Length",
  "Get",
  "Pop",
  "ToString",
  "ToNumber",
  "TypeOf",
  "Input",
  "Exp",
  "Log",
  "Sqrt",
  "Pow",
  "Abs",
  "Floor",
  "Sin",
  "Cos",
  "Slice",
  "Split",
  "Join",
  "Contains",
  "CharCode",
  "Keys",
  "ReadFile",
  "WriteFile",
  "FileExists",
  "TensorAllocate",
  "TensorFromList",
  "TensorToList",
  "TensorMatmul",
  "TensorAdd",
  "TensorSub",
  "TensorMul",
  "TensorScale",
  "TensorRelu",
  "TensorGelu",
  "TensorSoftmax",
  "TensorDestroy",
  "LoadModel",
  "TrainModel",
  "GenerateText",
  "TokenizeText",
  "DecodeTokens",
  "TopKSample",
  "ModelInfo",
  "DestroyModel",
] as const;

export type BuiltinExpressionName = (typeof BUILTIN_EXPRESSION_NAMES)[number];

const BUILTIN_EXPRESSION_SET = new Set<string>(BUILTIN_EXPRESSION_NAMES);

const ALLOWED_TYPES = new Set<string>([
  "String",
  "Number",
  "Boolean",
  "List",
  "Dict",
  "Map",
  "Tensor",
  "Matrix",
  "NDArray",
  "Tokenizer",
  "Optimizer",
  "Model",
  "DataLoader",
  "Batch",
  "Device",
  "Stream",
]);

export type VariableTypeName =
  | "String"
  | "Number"
  | "Boolean"
  | "List"
  | "Dict"
  | "Tensor"
  | "Tokenizer"
  | "Optimizer"
  | "Model"
  | "DataLoader"
  | "Batch"
  | "Device"
  | "Stream";

function normalizeTypeName(raw: string): VariableTypeName {
  if (raw === "Map") return "Dict";
  if (raw === "Matrix" || raw === "NDArray") return "Tensor";
  return raw as VariableTypeName;
}

export type BinaryExpr = {
  type: "Binary";
  operator:
    | "=="
    | "!="
    | "<"
    | "<="
    | ">"
    | ">="
    | "and"
    | "or"
    | "+"
    | "-"
    | "*"
    | "/"
    | "%";
  left: Expr;
  right: Expr;
  location: SourceLocation;
};

export type UnaryExpr = {
  type: "Unary";
  operator: "not" | "-";
  operand: Expr;
  location: SourceLocation;
};

export type ListLiteralExpr = {
  type: "ListLiteral";
  elements: Expr[];
  location: SourceLocation;
};

export type DictLiteralExpr = {
  type: "DictLiteral";
  entries: Array<{ key: Expr; value: Expr }>;
  location: SourceLocation;
};

export type TensorLiteralExpr = {
  type: "TensorLiteral";
  data: ListLiteralExpr;
  location: SourceLocation;
};

export type IndexExpr = {
  type: "Index";
  target: Expr;
  index: Expr;
  location: SourceLocation;
};

export type SliceExpr = {
  type: "Slice";
  target: Expr;
  start?: Expr;
  stop?: Expr;
  stride?: Expr;
  location: SourceLocation;
};

export type SubscriptArg =
  | { kind: "Index"; expr: Expr }
  | { kind: "Slice"; start?: Expr; stop?: Expr; stride?: Expr };

export type MultiSubscriptExpr = {
  type: "MultiSubscript";
  target: Expr;
  subscripts: SubscriptArg[];
  location: SourceLocation;
};

export type PropertyAccessExpr = {
  type: "PropertyAccess";
  target: Expr;
  property: string;
  location: SourceLocation;
};

export type BuiltinCallExpr = {
  type: "BuiltinCall";
  name: BuiltinExpressionName;
  args: Expr[];
  location: SourceLocation;
};

export type FunctionCallExpr = {
  type: "FunctionCall";
  name: string;
  namespace?: string;
  args: Expr[];
  location: SourceLocation;
};

export type Expr =
  | {
      type: "Identifier";
      name: string;
      location: SourceLocation;
    }
  | {
      type: "StringLiteral";
      value: string;
      location: SourceLocation;
    }
  | {
      type: "NumberLiteral";
      value: number;
      location: SourceLocation;
    }
  | {
      type: "BooleanLiteral";
      value: boolean;
      location: SourceLocation;
    }
  | ListLiteralExpr
  | DictLiteralExpr
  | TensorLiteralExpr
  | IndexExpr
  | SliceExpr
  | MultiSubscriptExpr
  | PropertyAccessExpr
  | BuiltinCallExpr
  | FunctionCallExpr
  | BinaryExpr
  | UnaryExpr;

export type CreateNode = {
  type: "Create";
  name: string;
  typeName: VariableTypeName;
  location: SourceLocation;
};

export type GlobalNode = {
  type: "Global";
  name: string;
  typeName: VariableTypeName;
  location: SourceLocation;
};

export type ConstantNode = {
  type: "Constant";
  name: string;
  value: Expr;
  location: SourceLocation;
};

export type SetNode = {
  type: "Set";
  name: string;
  value: Expr;
  location: SourceLocation;
};

export type CallNode = {
  type: "Call";
  name: string;
  namespace?: string;
  args: Expr[];
  location: SourceLocation;
};

export type ReturnNode = {
  type: "Return";
  value?: Expr;
  location: SourceLocation;
};

export type FailNode = {
  type: "Fail";
  message: Expr;
  location: SourceLocation;
};

export type WhenNode = {
  type: "When";
  condition: Expr;
  thenBranch: StatementNode[];
  elseBranch?: StatementNode[];
  location: SourceLocation;
};

export type RepeatNode = {
  type: "Repeat";
  count: Expr;
  body: StatementNode[];
  location: SourceLocation;
};

export type WhileNode = {
  type: "While";
  condition: Expr;
  body: StatementNode[];
  location: SourceLocation;
};

export type BreakNode = {
  type: "Break";
  location: SourceLocation;
};

export type ContinueNode = {
  type: "Continue";
  location: SourceLocation;
};

export type BlockNode = {
  type: "Block";
  statements: StatementNode[];
  location: SourceLocation;
};

export type StatementNode =
  | CallNode
  | CreateNode
  | GlobalNode
  | ConstantNode
  | SetNode
  | ReturnNode
  | FailNode
  | WhenNode
  | RepeatNode
  | WhileNode
  | BreakNode
  | ContinueNode
  | BlockNode;

export type DefineNode = {
  type: "Define";
  name: string;
  params: string[];
  body: StatementNode[];
  returnType?: string;
  location: SourceLocation;
};

export type ImportNode = {
  type: "Import";
  path: string;
  alias?: string;
  location: SourceLocation;
};

export type Node = ImportNode | DefineNode | StatementNode;

export class Parser {
  private pos = 0;
  private loopDepth = 0;
  private functionDepth = 0;

  constructor(private readonly tokens: Token[]) {}

  parse(): Node[] {
    const nodes: Node[] = [];

    while (!this.check("EOF")) {
      if (this.match("SEMICOLON")) {
        continue;
      }

      if (this.checkIdentifier("Import")) {
        nodes.push(this.parseImport());
      } else if (this.checkIdentifier("Define")) {
        nodes.push(this.parseDefine());
      } else {
        nodes.push(this.parseStatement());
      }

      this.consumeOptionalSemicolons();
    }

    return nodes;
  }

  private consumeOptionalSemicolons(): void {
    while (this.match("SEMICOLON")) {
      // Skip optional v3.1 statement terminators
    }
  }

  private parseImport(): ImportNode {
    const start = this.expectIdentifier("Import");

    let importPath: string;
    if (this.check("STRING")) {
      importPath = this.advance().value;
    } else {
      const segments = [this.expect("IDENT").value];
      while (this.match("DOT")) {
        segments.push(this.expect("IDENT").value);
      }
      importPath = segments.join(".");
    }

    let alias: string | undefined;

    if (this.checkIdentifier("as")) {
      this.advance();
      alias = this.expect("IDENT").value;
    }

    this.consumeOptionalSemicolons();

    return {
      type: "Import",
      path: importPath,
      alias,
      location: this.location(start),
    };
  }

  private parseDefine(): DefineNode {
    const start = this.expectIdentifier("Define");
    const name = this.expect("IDENT").value;

    this.expect("LPAREN");

    const params: string[] = [];

    if (!this.check("RPAREN")) {
      do {
        const parameter = this.expect("IDENT").value;

        if (params.includes(parameter)) {
          const token = this.peek();

          throw new ParserError(
            `Duplicate parameter "${parameter}" at ${token.line}:${token.col}.`
          );
        }

        params.push(parameter);
      } while (this.match("COMMA"));
    }

    this.expect("RPAREN");
    this.expect("LBRACE");

    this.functionDepth += 1;
    const body = this.parseStatementList();
    this.functionDepth -= 1;

    this.expect("RBRACE");

    let returnType: string | undefined;
    if (this.checkIdentifier("Returns")) {
      this.advance();
      returnType = this.expect("IDENT").value;
    }

    this.consumeOptionalSemicolons();

    return {
      type: "Define",
      name,
      params,
      body,
      returnType,
      location: this.location(start),
    };
  }

  private parseStatementList(): StatementNode[] {
    const body: StatementNode[] = [];

    while (!this.check("RBRACE")) {
      if (this.check("EOF")) {
        const token = this.peek();

        throw new ParserError(
          `Unterminated block at ${token.line}:${token.col}.`
        );
      }

      if (this.match("SEMICOLON")) {
        continue;
      }

      body.push(this.parseStatement());
      this.consumeOptionalSemicolons();
    }

    return body;
  }

  private parseStatement(): StatementNode {
    if (this.checkIdentifier("Create")) {
      return this.parseCreate();
    }

    if (this.checkIdentifier("Global")) {
      return this.parseGlobal();
    }

    if (this.checkIdentifier("Constant")) {
      return this.parseConstant();
    }

    if (this.checkIdentifier("Set")) {
      return this.parseSet();
    }

    if (this.checkIdentifier("Call")) {
      return this.parseCall();
    }

    if (this.checkIdentifier("Log")) {
      return this.parseLog();
    }

    if (this.checkIdentifier("Return")) {
      return this.parseReturn();
    }

    if (this.checkIdentifier("Fail")) {
      return this.parseFail();
    }

    if (this.checkIdentifier("When")) {
      return this.parseWhen();
    }

    if (this.checkIdentifier("Repeat")) {
      return this.parseRepeat();
    }

    if (this.checkIdentifier("While")) {
      return this.parseWhile();
    }

    if (this.checkIdentifier("Break")) {
      return this.parseBreak();
    }

    if (this.checkIdentifier("Continue")) {
      return this.parseContinue();
    }

    if (this.match("LBRACE")) {
      const start = this.previous();
      const statements = this.parseStatementList();
      this.expect("RBRACE");
      return {
        type: "Block",
        statements,
        location: this.location(start),
      };
    }

    const token = this.peek();

    throw new ParserError(
      `Expected Create, Set, Call, Return, When, Repeat, While, Break, or Continue at ${token.line}:${token.col}, found "${token.value}".`
    );
  }

  private parseCreate(): CreateNode {
    const start = this.expectIdentifier("Create");
    const name = this.expect("IDENT").value;

    this.expectIdentifier("as");
    const typeToken = this.expect("IDENT");

    if (!ALLOWED_TYPES.has(typeToken.value)) {
      throw new ParserError(
        `Expected type "String", "Number", "Boolean", "List", or "Dict" at ${typeToken.line}:${typeToken.col}, found "${typeToken.value}".`
      );
    }

    return {
      type: "Create",
      name,
      typeName: normalizeTypeName(typeToken.value),
      location: this.location(start),
    };
  }

  private parseGlobal(): GlobalNode {
    const start = this.expectIdentifier("Global");
    const name = this.expect("IDENT").value;

    this.expectIdentifier("as");
    const typeToken = this.expect("IDENT");

    if (!ALLOWED_TYPES.has(typeToken.value)) {
      throw new ParserError(
        `Expected valid type in Global declaration at ${typeToken.line}:${typeToken.col}, found "${typeToken.value}".`
      );
    }

    return {
      type: "Global",
      name,
      typeName: normalizeTypeName(typeToken.value),
      location: this.location(start),
    };
  }

  private parseConstant(): ConstantNode {
    const start = this.expectIdentifier("Constant");
    const name = this.expect("IDENT").value;
    this.expectIdentifier("is");

    return {
      type: "Constant",
      name,
      value: this.parseExpression(),
      location: this.location(start),
    };
  }

  private parseSet(): SetNode {
    const start = this.expectIdentifier("Set");
    const name = this.expect("IDENT").value;

    this.expectIdentifier("to");

    return {
      type: "Set",
      name,
      value: this.parseExpression(),
      location: this.location(start),
    };
  }

  private parseCall(): CallNode {
    const start = this.expectIdentifier("Call");
    const firstName = this.expect("IDENT");

    let namespace: string | undefined;
    let name = firstName.value;

    if (this.match("DOT")) {
      namespace = firstName.value;
      name = this.expect("IDENT").value;
    }

    this.expect("LPAREN");
    const args = this.parseArguments();
    this.expect("RPAREN");

    return {
      type: "Call",
      name,
      namespace,
      args,
      location: this.location(start),
    };
  }

  private parseLog(): CallNode {
    const start = this.expectIdentifier("Log");
    const message = this.parseExpression();

    return {
      type: "Call",
      name: "Print",
      args: [message],
      location: this.location(start),
    };
  }

  private parseReturn(): ReturnNode {
    const start = this.expectIdentifier("Return");

    if (this.functionDepth === 0) {
      throw new ParserError(
        `Return can only be used inside a function at ${start.line}:${start.col}.`
      );
    }

    if (this.check("SEMICOLON") || this.check("RBRACE")) {
      return {
        type: "Return",
        location: this.location(start),
      };
    }

    return {
      type: "Return",
      value: this.parseExpression(),
      location: this.location(start),
    };
  }

  private parseFail(): FailNode {
    const start = this.expectIdentifier("Fail");
    return {
      type: "Fail",
      message: this.parseExpression(),
      location: this.location(start),
    };
  }

  private parseWhen(): WhenNode {
    const start = this.expectIdentifier("When");
    const condition = this.parseExpression();

    this.expectIdentifier("then");
    this.expect("LBRACE");

    const thenBranch = this.parseStatementList();

    this.expect("RBRACE");

    let elseBranch: StatementNode[] | undefined;

    if (this.checkIdentifier("Otherwise")) {
      this.advance();
      this.expect("LBRACE");

      elseBranch = this.parseStatementList();

      this.expect("RBRACE");
    }

    return {
      type: "When",
      condition,
      thenBranch,
      elseBranch,
      location: this.location(start),
    };
  }

  private parseRepeat(): RepeatNode {
    const start = this.expectIdentifier("Repeat");
    const count = this.parseExpression();

    this.expectIdentifier("times");
    this.expect("LBRACE");

    this.loopDepth += 1;
    const body = this.parseStatementList();
    this.loopDepth -= 1;

    this.expect("RBRACE");

    return {
      type: "Repeat",
      count,
      body,
      location: this.location(start),
    };
  }

  private parseWhile(): WhileNode {
    const start = this.expectIdentifier("While");
    const condition = this.parseExpression();

    this.expect("LBRACE");

    this.loopDepth += 1;
    const body = this.parseStatementList();
    this.loopDepth -= 1;

    this.expect("RBRACE");

    return {
      type: "While",
      condition,
      body,
      location: this.location(start),
    };
  }

  private parseBreak(): BreakNode {
    const start = this.expectIdentifier("Break");

    if (this.loopDepth === 0) {
      throw new ParserError(
        `Break can only be used inside a While or Repeat loop at ${start.line}:${start.col}.`
      );
    }

    return {
      type: "Break",
      location: this.location(start),
    };
  }

  private parseContinue(): ContinueNode {
    const start = this.expectIdentifier("Continue");

    if (this.loopDepth === 0) {
      throw new ParserError(
        `Continue can only be used inside a While or Repeat loop at ${start.line}:${start.col}.`
      );
    }

    return {
      type: "Continue",
      location: this.location(start),
    };
  }

  private parseArguments(): Expr[] {
    const args: Expr[] = [];

    if (!this.check("RPAREN")) {
      do {
        args.push(this.parseExpression());
      } while (this.match("COMMA"));
    }

    return args;
  }

  private parseExpression(): Expr {
    return this.parseLogicalOr();
  }

  private parseLogicalOr(): Expr {
    let expr = this.parseLogicalAnd();

    while (this.checkIdentifier("or")) {
      const operator = this.advance();

      expr = {
        type: "Binary",
        operator: "or",
        left: expr,
        right: this.parseLogicalAnd(),
        location: this.location(operator),
      };
    }

    return expr;
  }

  private parseLogicalAnd(): Expr {
    let expr = this.parseLogicalNot();

    while (this.checkIdentifier("and")) {
      const operator = this.advance();

      expr = {
        type: "Binary",
        operator: "and",
        left: expr,
        right: this.parseLogicalNot(),
        location: this.location(operator),
      };
    }

    return expr;
  }

  private parseLogicalNot(): Expr {
    if (this.checkIdentifier("not")) {
      const operator = this.advance();

      return {
        type: "Unary",
        operator: "not",
        operand: this.parseLogicalNot(),
        location: this.location(operator),
      };
    }

    return this.parseEquality();
  }

  private parseEquality(): Expr {
    let expr = this.parseComparison();

    while (this.check("EQ_EQ") || this.check("BANG_EQ")) {
      const operator = this.advance();

      expr = {
        type: "Binary",
        operator: operator.value as "==" | "!=",
        left: expr,
        right: this.parseComparison(),
        location: this.location(operator),
      };
    }

    return expr;
  }

  private parseComparison(): Expr {
    let expr = this.parseAddSub();

    while (
      this.check("LT") ||
      this.check("LT_EQ") ||
      this.check("GT") ||
      this.check("GT_EQ")
    ) {
      const operator = this.advance();

      expr = {
        type: "Binary",
        operator: operator.value as "<" | "<=" | ">" | ">=",
        left: expr,
        right: this.parseAddSub(),
        location: this.location(operator),
      };
    }

    return expr;
  }

  private parseAddSub(): Expr {
    let expr = this.parseMulDiv();

    while (this.check("PLUS") || this.check("MINUS")) {
      const operator = this.advance();

      expr = {
        type: "Binary",
        operator: operator.value as "+" | "-",
        left: expr,
        right: this.parseMulDiv(),
        location: this.location(operator),
      };
    }

    return expr;
  }

  private parseMulDiv(): Expr {
    let expr = this.parseUnaryMinus();

    while (
      this.check("STAR") ||
      this.check("SLASH") ||
      this.check("PERCENT")
    ) {
      const operator = this.advance();

      expr = {
        type: "Binary",
        operator: operator.value as "*" | "/" | "%",
        left: expr,
        right: this.parseUnaryMinus(),
        location: this.location(operator),
      };
    }

    return expr;
  }

  private parseUnaryMinus(): Expr {
    if (this.check("MINUS")) {
      const operator = this.advance();

      return {
        type: "Unary",
        operator: "-",
        operand: this.parseUnaryMinus(),
        location: this.location(operator),
      };
    }

    return this.parsePostfix();
  }

  private parseSubscriptArg(): SubscriptArg {
    if (this.match("COLON")) {
      let stop: Expr | undefined;
      if (
        !this.check("COLON") &&
        !this.check("COMMA") &&
        !this.check("RBRACKET")
      ) {
        stop = this.parseExpression();
      }

      let stride: Expr | undefined;
      if (this.match("COLON")) {
        if (!this.check("COMMA") && !this.check("RBRACKET")) {
          stride = this.parseExpression();
        }
      }

      return { kind: "Slice", stop, stride };
    }

    const first = this.parseExpression();

    if (this.match("COLON")) {
      let stop: Expr | undefined;
      if (
        !this.check("COLON") &&
        !this.check("COMMA") &&
        !this.check("RBRACKET")
      ) {
        stop = this.parseExpression();
      }

      let stride: Expr | undefined;
      if (this.match("COLON")) {
        if (!this.check("COMMA") && !this.check("RBRACKET")) {
          stride = this.parseExpression();
        }
      }

      return { kind: "Slice", start: first, stop, stride };
    }

    return { kind: "Index", expr: first };
  }

  private parsePostfix(): Expr {
    let expr = this.parsePrimary();

    while (true) {
      if (this.match("LBRACKET")) {
        const bracket = this.previous();
        const subscripts: SubscriptArg[] = [this.parseSubscriptArg()];

        while (this.match("COMMA")) {
          subscripts.push(this.parseSubscriptArg());
        }

        this.expect("RBRACKET");

        if (subscripts.length === 1) {
          const single = subscripts[0];
          if (single.kind === "Index") {
            expr = {
              type: "Index",
              target: expr,
              index: single.expr,
              location: this.location(bracket),
            };
          } else {
            expr = {
              type: "Slice",
              target: expr,
              start: single.start,
              stop: single.stop,
              stride: single.stride,
              location: this.location(bracket),
            };
          }
        } else {
          expr = {
            type: "MultiSubscript",
            target: expr,
            subscripts,
            location: this.location(bracket),
          };
        }
        continue;
      }

      if (this.match("DOT")) {
        const dot = this.previous();
        const propertyToken = this.expect("IDENT");

        if (expr.type === "Identifier" && this.check("LPAREN")) {
          expr = this.parseExpressionCall(
            {
              ...propertyToken,
              line: expr.location.line,
              col: expr.location.col,
            },
            expr.name,
            propertyToken.value
          );
          continue;
        }

        expr = {
          type: "PropertyAccess",
          target: expr,
          property: propertyToken.value,
          location: this.location(dot),
        };
        continue;
      }

      break;
    }

    return expr;
  }

  private parsePrimary(): Expr {
    const token = this.peek();

    if (token.type === "STRING") {
      this.advance();

      return {
        type: "StringLiteral",
        value: token.value,
        location: this.location(token),
      };
    }

    if (token.type === "NUMBER") {
      this.advance();

      return {
        type: "NumberLiteral",
        value: Number(token.value),
        location: this.location(token),
      };
    }

    if (token.type === "IDENT") {
      this.advance();

      if (token.value === "true" || token.value === "false") {
        return {
          type: "BooleanLiteral",
          value: token.value === "true",
          location: this.location(token),
        };
      }

      if (token.value === "Tensor" && this.check("LBRACKET")) {
        const bracket = this.advance();
        const listExpr = this.parseListLiteral(bracket);
        return {
          type: "TensorLiteral",
          data: listExpr,
          location: this.location(token),
        };
      }

      if (token.value === "Call") {
        const firstName = this.expect("IDENT");
        if (this.match("DOT")) {
          const fnName = this.expect("IDENT");
          return this.parseExpressionCall(token, firstName.value, fnName.value);
        }
        return this.parseExpressionCall(firstName);
      }

      if (this.check("LPAREN")) {
        return this.parseExpressionCall(token);
      }

      return {
        type: "Identifier",
        name: token.value,
        location: this.location(token),
      };
    }

    if (this.match("LBRACKET")) {
      return this.parseListLiteral(token);
    }

    if (this.match("LBRACE")) {
      return this.parseDictLiteral(token);
    }

    if (this.match("LPAREN")) {
      const expression = this.parseExpression();
      this.expect("RPAREN");
      return expression;
    }

    throw new ParserError(
      `Expected expression at ${token.line}:${token.col}, found "${token.value}".`
    );
  }

  private parseExpressionCall(
    start: Token,
    namespace?: string,
    qualifiedName?: string
  ): BuiltinCallExpr | FunctionCallExpr {
    this.expect("LPAREN");
    const args = this.parseArguments();
    this.expect("RPAREN");

    const name = qualifiedName ?? start.value;

    if (namespace === undefined && BUILTIN_EXPRESSION_SET.has(name)) {
      return {
        type: "BuiltinCall",
        name: name as BuiltinExpressionName,
        args,
        location: this.location(start),
      };
    }

    return {
      type: "FunctionCall",
      name,
      namespace,
      args,
      location: this.location(start),
    };
  }

  private parseListLiteral(start: Token): ListLiteralExpr {
    const elements: Expr[] = [];

    if (!this.check("RBRACKET")) {
      do {
        elements.push(this.parseExpression());
      } while (this.match("COMMA"));
    }

    this.expect("RBRACKET");

    return {
      type: "ListLiteral",
      elements,
      location: this.location(start),
    };
  }

  private parseDictLiteral(start: Token): DictLiteralExpr {
    const entries: Array<{ key: Expr; value: Expr }> = [];

    if (!this.check("RBRACE")) {
      do {
        const keyToken = this.peek();
        let key: Expr;

        if (keyToken.type === "STRING" || keyToken.type === "IDENT") {
          this.advance();
          key = {
            type: "StringLiteral",
            value: keyToken.value,
            location: this.location(keyToken),
          };
        } else {
          throw new ParserError(
            `Expected dictionary key at ${keyToken.line}:${keyToken.col}, found ${keyToken.type} "${keyToken.value}".`
          );
        }

        this.expect("COLON");
        const value = this.parseExpression();
        entries.push({ key, value });
      } while (this.match("COMMA"));
    }

    this.expect("RBRACE");

    return {
      type: "DictLiteral",
      entries,
      location: this.location(start),
    };
  }

  private previous(): Token {
    return this.tokens[this.pos - 1];
  }

  private peek(): Token {
    return this.tokens[this.pos];
  }

  private advance(): Token {
    const token = this.peek();
    this.pos += 1;
    return token;
  }

  private check(type: TokenType): boolean {
    return this.peek().type === type;
  }

  private checkIdentifier(value: string): boolean {
    const token = this.peek();
    return token.type === "IDENT" && token.value === value;
  }

  private match(type: TokenType): boolean {
    if (!this.check(type)) {
      return false;
    }

    this.advance();
    return true;
  }

  private expect(type: TokenType): Token {
    const token = this.peek();

    if (token.type !== type) {
      throw new ParserError(
        `Expected ${type} at ${token.line}:${token.col}, found ${token.type} "${token.value}".`
      );
    }

    return this.advance();
  }

  private expectIdentifier(value: string): Token {
    const token = this.peek();

    if (token.type !== "IDENT" || token.value !== value) {
      throw new ParserError(
        `Expected "${value}" at ${token.line}:${token.col}, found "${token.value}".`
      );
    }

    return this.advance();
  }

  private location(token: Token): SourceLocation {
    return {
      line: token.line,
      col: token.col,
    };
  }
}
