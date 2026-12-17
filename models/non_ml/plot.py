import ast
import cmath
import random
import re
import tkinter as tk
from tkinter import ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

try:
    import sympy as sp

    HAS_SYMPY = True
except ImportError:
    sp = None
    HAS_SYMPY = False

FUNCTIONS = {"sqrt", "sin", "cos", "tan", "abs", "log", "exp"}
CONSTANTS_C = {"pi": cmath.pi, "i": 1j}
CONSTANTS_R = {"pi": np.pi, "e": np.e}


def strip_comment(line: str) -> str:
    return line.split("//", 1)[0].strip()


def preprocess_math(expr: str, single_letter_vars: bool = True) -> str:
    expr = strip_comment(expr)
    if not expr:
        return ""
    expr = expr.replace("^", "**")

    token_pattern = r"\d+(?:\.\d+)?|[A-Za-z_][A-Za-z0-9_]*|\*\*|[+\-*/(),]"
    tokens = re.findall(token_pattern, expr.replace(" ", ""))

    expanded = []
    for tok in tokens:
        if (
            tok.isalpha()
            and tok not in FUNCTIONS
            and tok not in CONSTANTS_C
            and single_letter_vars
        ):
            expanded.extend(list(tok))
        else:
            expanded.append(tok)

    out = []
    for i, tok in enumerate(expanded):
        if i > 0:
            prev = expanded[i - 1]
            prev_is_val = (
                prev == ")"
                or re.fullmatch(r"\d+(?:\.\d+)?", prev) is not None
                or (
                    re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", prev) is not None
                    and prev not in FUNCTIONS
                )
            )
            curr_is_val = (
                tok == "("
                or re.fullmatch(r"\d+(?:\.\d+)?", tok) is not None
                or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", tok) is not None
            )
            if prev in FUNCTIONS and tok == "(":
                pass
            elif prev_is_val and curr_is_val:
                out.append("*")
        out.append(tok)
    return "".join(out)


def format_math(expr_str: str, compact_single_letters: bool = True) -> str:
    s = expr_str.replace("**", "^")
    s = re.sub(r"\s+", " ", s).strip()
    if compact_single_letters:
        s = re.sub(r"\)\s*\*\s*\(", ")(", s)
        if not re.search(r"[A-Za-z]\d", s):
            while True:
                new_s = re.sub(
                    r"(?<![A-Za-z0-9_])([A-Za-z]+)\s*\*\s*([A-Za-z]+)(?![A-Za-z0-9_\^])",
                    lambda m: (
                        m.group(1) + m.group(2)
                        if m.group(1) not in FUNCTIONS
                        and m.group(2) not in FUNCTIONS
                        and "i" not in (m.group(1), m.group(2))
                        else m.group(0)
                    ),
                    s,
                )
                if new_s == s:
                    break
                s = new_s
        s = re.sub(
            r"(?<![A-Za-z0-9_\^])\b(\d+(?:\.\d+)?)\s*\*\s*([A-Za-z]+|\()",
            lambda m: m.group(1) + m.group(2) if m.group(2) not in FUNCTIONS else m.group(0),
            s,
        )
        s = re.sub(
            r"(?<![A-Za-z0-9_])([A-Za-z])\s*\*\s*\(",
            lambda m: m.group(1) + "(" if m.group(1) not in FUNCTIONS else m.group(0),
            s,
        )
    return s


def wrap_math_lines(text: str, width: int = 76, indent: str = "    ") -> str:
    if len(text) <= width:
        return text

    def split_at_depth(s: str, target_depth: int):
        tokens = []
        depth = 0
        last = 0
        i = 0
        while i < len(s):
            ch = s[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
            elif depth == target_depth and i > 0 and s[i : i + 3] in (" + ", " - "):
                tokens.append(s[last:i] + " " + s[i + 1])
                last = i + 3
                i += 3
                continue
            i += 1
        tokens.append(s[last:])
        return tokens

    tokens = split_at_depth(text, 0)
    if len(tokens) == 1:
        tokens = split_at_depth(text, 1)
    if len(tokens) == 1:
        return text

    out = []
    cur = tokens[0]
    for tok in tokens[1:]:
        if len(cur) + 1 + len(tok) <= width:
            cur += " " + tok
        else:
            out.append(cur)
            cur = indent + tok
    out.append(cur)
    return "\n".join(out)


def group_statements(lines):
    """Group raw lines into logical statements with multiline continuation."""
    items = []
    cur = None

    def flush():
        nonlocal cur
        if cur is not None:
            items.append(
                {
                    "kind": "stmt",
                    "start": cur["start"],
                    "end": cur["end"],
                    "lines": cur["lines"],
                    "text": " ".join(cur["parts"]),
                }
            )
            cur = None

    for idx, raw in enumerate(lines, 1):
        if not raw.strip():
            flush()
            items.append(
                {
                    "kind": "blank",
                    "start": idx,
                    "end": idx,
                    "lines": [idx],
                    "text": "",
                }
            )
            continue

        code = strip_comment(raw)
        if not code:
            if cur is not None and (cur["needs_cont"] or cur["paren_depth"] > 0):
                cur["lines"].append(idx)
                cur["end"] = idx
            else:
                flush()
                items.append(
                    {
                        "kind": "comment",
                        "start": idx,
                        "end": idx,
                        "lines": [idx],
                        "text": "",
                    }
                )
            continue

        has_backslash = code.endswith("\\")
        code_clean = code[:-1].rstrip() if has_backslash else code
        starts_with_cont = bool(code_clean) and code_clean[0] in "+*/^=)"

        if cur is not None and (
            cur["needs_cont"] or cur["paren_depth"] > 0 or starts_with_cont
        ):
            cur["parts"].append(code_clean)
            cur["lines"].append(idx)
            cur["end"] = idx
            cur["paren_depth"] += code_clean.count("(") - code_clean.count(")")
            cur["needs_cont"] = has_backslash or (
                bool(code_clean) and code_clean[-1] in "+-*/^=,"
            )
        else:
            flush()
            cur = {
                "start": idx,
                "end": idx,
                "lines": [idx],
                "parts": [code_clean],
                "paren_depth": code_clean.count("(") - code_clean.count(")"),
                "needs_cont": has_backslash
                or (bool(code_clean) and code_clean[-1] in "+-*/^=,"),
            }

    flush()
    return items


def compile_safe(expr_str: str):
    node = ast.parse(expr_str, mode="eval")
    allowed = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Call,
        ast.Name,
        ast.Constant,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.Pow,
        ast.UAdd,
        ast.USub,
        ast.Load,
    )
    vars_found = set()
    for sub in ast.walk(node):
        if not isinstance(sub, allowed):
            raise ValueError(f"Unsupported syntax: {type(sub).__name__}")
        if isinstance(sub, ast.Call):
            if not isinstance(sub.func, ast.Name) or sub.func.id not in FUNCTIONS:
                raise ValueError("Unsupported function")
        if isinstance(sub, ast.Name):
            if sub.id not in FUNCTIONS and sub.id not in CONSTANTS_C:
                vars_found.add(sub.id)
    return compile(node, "<expr>", "eval"), vars_found


def to_sympy(py_expr: str):
    if not HAS_SYMPY:
        raise RuntimeError("Install sympy (pip install sympy) for this mode")
    node = ast.parse(py_expr, mode="eval")
    names = {
        n.id
        for n in ast.walk(node)
        if isinstance(n, ast.Name) and n.id not in FUNCTIONS
    }
    local_dict = {name: sp.Symbol(name) for name in names}
    local_dict.update(
        {
            "sqrt": sp.sqrt,
            "sin": sp.sin,
            "cos": sp.cos,
            "tan": sp.tan,
            "abs": sp.Abs,
            "log": sp.log,
            "exp": sp.exp,
            "pi": sp.pi,
            "i": sp.I,
        }
    )
    return sp.sympify(py_expr, locals=local_dict)


def split_mul_factors(py_expr: str):
    node = ast.parse(py_expr, mode="eval").body
    factors = []

    def collect(n):
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mult):
            collect(n.left)
            collect(n.right)
        else:
            factors.append(ast.unparse(n))

    collect(node)
    return factors


def raw_expand_ast(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return [(node.value, [])]
    if isinstance(node, ast.Name):
        return [(1, [node.id])]
    if isinstance(node, ast.UnaryOp):
        inner = raw_expand_ast(node.operand)
        if isinstance(node.op, ast.USub):
            return [(-c, f) for c, f in inner]
        return inner
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Add):
            return raw_expand_ast(node.left) + raw_expand_ast(node.right)
        if isinstance(node.op, ast.Sub):
            return raw_expand_ast(node.left) + [
                (-c, f) for c, f in raw_expand_ast(node.right)
            ]
        if isinstance(node.op, ast.Mult):
            left_terms = raw_expand_ast(node.left)
            right_terms = raw_expand_ast(node.right)
            return [
                (c1 * c2, f1 + f2) for c1, f1 in left_terms for c2, f2 in right_terms
            ]
        if (
            isinstance(node.op, ast.Pow)
            and isinstance(node.right, ast.Constant)
            and isinstance(node.right.value, int)
            and 0 <= node.right.value <= 8
        ):
            n = node.right.value
            if n == 0:
                return [(1, [])]
            res = raw_expand_ast(node.left)
            base = res
            for _ in range(n - 1):
                res = [(c1 * c2, f1 + f2) for c1, f1 in res for c2, f2 in base]
            return res
    return [(1, [f"({ast.unparse(node).replace('**', '^')})"])]


def format_raw_terms(terms, compact: bool = True) -> str:
    parts = []
    for i, (c, facs) in enumerate(terms):
        if c == 0:
            continue
        sign = "-" if c < 0 else "+"
        ac = abs(c)
        body = "*".join(facs)
        if ac != 1 or not body:
            c_str = str(int(ac)) if isinstance(ac, float) and ac.is_integer() else str(ac)
            term_str = f"{c_str}*{body}" if body else c_str
        else:
            term_str = body
        term_str = format_math(term_str, compact)
        if i == 0:
            parts.append(f"-{term_str}" if sign == "-" else term_str)
        else:
            parts.append(f" {sign} {term_str}")
    return "".join(parts) if parts else "0"


def transform_expr(
    py_expr: str,
    action: str,
    mode: str,
    target_var: str,
    compact: bool,
    rename_start_idx: int = 1,
):
    if action == "expand":
        if mode == "Step + Rename var":
            factors = split_mul_factors(py_expr)
            if target_var and len(factors) >= 2:
                hits = [
                    idx
                    for idx, f in enumerate(factors)
                    if re.search(rf"\b{re.escape(target_var)}\b", f)
                ]
                if len(hits) >= 2:
                    new_factors = []
                    renames = []
                    counter = rename_start_idx
                    for f in factors:
                        if re.search(rf"\b{re.escape(target_var)}\b", f):
                            vnew = f"{target_var}{counter}"
                            counter += 1
                            renames.append(f"{vnew} = {target_var}")
                            new_factors.append(
                                re.sub(rf"\b{re.escape(target_var)}\b", vnew, f)
                            )
                        else:
                            new_factors.append(f)
                    expr_out = "".join(
                        f"({format_math(f, compact)})" for f in new_factors
                    )
                    return renames, expr_out, counter
            mode = "Step (FOIL next 2)"

        if mode == "Step (FOIL next 2)":
            factors = split_mul_factors(py_expr)
            if len(factors) >= 2:
                pair_node = ast.parse(
                    f"({factors[0]})*({factors[1]})", mode="eval"
                ).body
                foil_str = format_raw_terms(raw_expand_ast(pair_node), compact)
                if len(factors) == 2:
                    return [], foil_str, rename_start_idx
                rest = "".join(f"({format_math(f, compact)})" for f in factors[2:])
                return [], f"({foil_str}){rest}", rename_start_idx
            node = ast.parse(py_expr, mode="eval").body
            return [], format_raw_terms(raw_expand_ast(node), compact), rename_start_idx

        if mode == "Expand Raw (no ^)":
            node = ast.parse(py_expr, mode="eval").body
            return [], format_raw_terms(raw_expand_ast(node), compact), rename_start_idx

        if mode == "Expand Full":
            res = sp.expand(to_sympy(py_expr))
            return [], format_math(str(res), compact), rename_start_idx

        if mode == "Expand & Collect":
            res = sp.expand(to_sympy(py_expr))
            if target_var:
                res = sp.collect(res, sp.Symbol(target_var))
            return [], format_math(str(res), compact), rename_start_idx

    elif action == "contract":
        sym = to_sympy(py_expr)
        if mode == "Factor":
            return [], format_math(str(sp.factor(sym)), compact), rename_start_idx
        if mode == "Collect (by var)":
            res = sp.collect(sym, sp.Symbol(target_var)) if target_var else sym
            return [], format_math(str(res), compact), rename_start_idx
        if mode == "Combine / Simplify":
            return [], format_math(str(sp.simplify(sym)), compact), rename_start_idx

    return [], format_math(py_expr, compact), rename_start_idx


def parse_algebra_statement(text: str, single_letter_vars: bool = True):
    clean = text.strip()
    if not clean:
        return None
    if clean.lower().startswith("let "):
        body = clean[4:].strip()
        subs_list = []
        for item in body.split(","):
            item = item.strip()
            if not item:
                continue
            if "=" not in item:
                raise ValueError("Use format: let M = A/2")
            lhs, rhs = item.split("=", 1)
            var_name = lhs.strip()
            if not var_name.isidentifier():
                raise ValueError(f"Invalid variable name: {var_name}")
            rhs_py = preprocess_math(rhs, single_letter_vars)
            c, v = compile_safe(rhs_py)
            subs_list.append((var_name, c, v))
        if not subs_list:
            raise ValueError("Empty let statement")
        return ("sub", subs_list)
    if "=" in clean:
        parts = clean.split("=")
        if len(parts) != 2:
            raise ValueError("More than one '=' in statement")
        lhs_s = preprocess_math(parts[0], single_letter_vars)
        rhs_s = preprocess_math(parts[1], single_letter_vars)
        if not lhs_s or not rhs_s:
            raise ValueError("Empty side of '='")
        c1, v1 = compile_safe(lhs_s)
        c2, v2 = compile_safe(rhs_s)
        return ("eq", c1, c2, v1 | v2)

    s = preprocess_math(clean, single_letter_vars)
    c, v = compile_safe(s)
    return ("expr", c, None, v)


def check_lines(lines, single_letter_vars: bool = True):
    items = group_statements(lines)
    prev = None
    subs = {}
    line_results = {}
    rng = random.Random(42)
    safe_base = {
        "__builtins__": {},
        "sqrt": cmath.sqrt,
        "sin": cmath.sin,
        "cos": cmath.cos,
        "tan": cmath.tan,
        "abs": abs,
        "log": cmath.log,
        "exp": cmath.exp,
    }
    safe_base.update(CONSTANTS_C)

    for item in items:
        if item["kind"] == "blank":
            prev = None
            subs = {}
            for ln in item["lines"]:
                line_results[ln] = ("blank", "", item)
            continue

        if item["kind"] == "comment":
            for ln in item["lines"]:
                line_results[ln] = ("comment", "", item)
            continue

        label = (
            f"Lines {item['start']}-{item['end']}"
            if item["start"] != item["end"]
            else f"Line {item['start']}"
        )

        try:
            parsed = parse_algebra_statement(item["text"], single_letter_vars)
        except Exception as exc:
            status, msg = "error", f"{label}: Syntax error ({exc})"
            for i, ln in enumerate(item["lines"]):
                line_results[ln] = (status if i == 0 else "error_cont", msg, item)
            continue

        if parsed[0] == "sub":
            names = []
            for var_name, c, v in parsed[1]:
                subs[var_name] = (c, v)
                names.append(var_name)
            msg = f"{label}: Substitution saved ({', '.join(names)})"
            for i, ln in enumerate(item["lines"]):
                line_results[ln] = ("info" if i == 0 else "info_cont", msg, item)
            continue

        if prev is None:
            prev = parsed
            msg = f"{label}: Block start"
            for i, ln in enumerate(item["lines"]):
                line_results[ln] = ("start" if i == 0 else "start_cont", msg, item)
            continue

        if prev[0] != parsed[0]:
            msg = f"{label}: Switched between expression and equation"
            for i, ln in enumerate(item["lines"]):
                line_results[ln] = ("error" if i == 0 else "error_cont", msg, item)
            prev = parsed
            continue

        all_vars = set(prev[3]) | set(parsed[3])
        for _, (_, sv) in subs.items():
            all_vars |= sv
        all_vars -= set(subs.keys())

        ratios, diffs = [], []
        err_msg = None
        for _ in range(10):
            env = dict(safe_base)
            for v in all_vars:
                env[v] = complex(rng.uniform(1.3, 4.7), rng.uniform(0.4, 2.3))
            try:
                for sname, (sc, _) in subs.items():
                    env[sname] = eval(sc, env)
                v1 = (
                    eval(prev[1], env) - eval(prev[2], env)
                    if prev[0] == "eq"
                    else eval(prev[1], env)
                )
                v2 = (
                    eval(parsed[1], env) - eval(parsed[2], env)
                    if parsed[0] == "eq"
                    else eval(parsed[1], env)
                )
            except ZeroDivisionError:
                err_msg = f"{label}: Division by zero"
                break
            except Exception as exc:
                err_msg = f"{label}: Eval error ({exc})"
                break

            if parsed[0] == "expr":
                diffs.append(abs(v1 - v2))
            else:
                if abs(v1) < 1e-9 and abs(v2) < 1e-9:
                    ratios.append(1.0)
                elif abs(v2) < 1e-9:
                    err_msg = f"{label}: Equation doesn't match previous step"
                    break
                else:
                    ratios.append(v1 / v2)

        if err_msg:
            status, msg = "error", err_msg
        elif parsed[0] == "expr":
            if max(diffs) < 1e-7:
                status, msg = "ok", f"{label}: Equivalent"
            else:
                status, msg = (
                    "error",
                    f"{label}: Expressions don't match (check signs or terms)",
                )
        else:
            r0 = ratios[0]
            if all(abs(r - r0) < 1e-6 * max(1.0, abs(r0)) for r in ratios):
                status, msg = "ok", f"{label}: Equivalent equation"
            else:
                status, msg = (
                    "error",
                    f"{label}: Equation changed (check algebra, or add blank line for new step)",
                )

        for i, ln in enumerate(item["lines"]):
            tag = status if i == 0 else f"{status}_cont"
            line_results[ln] = (tag, msg, item)
        prev = parsed

    return line_results


SAMPLE_ALGEBRA = """// Multiline statements work automatically!
// Put cursor on line 4 and press Ctrl+E or Expand Raw:
0 = (a+b)(c+d)(e+f)
0 = ace + acf + ade + adf +
    bce + bcf + bde + bdf

let M = A/2
B = (M + u)(M - u)
B = MM - uu
B = A^2 /4 - uu

(x+2)(x+3)
x^2 + 5x + 6
x^2 + 5x - 6      // typo example!
"""

EXPAND_MODES = [
    "Step + Rename var",
    "Step (FOIL next 2)",
    "Expand Raw (no ^)",
    "Expand Full",
    "Expand & Collect",
]

CONTRACT_MODES = [
    "Factor",
    "Collect (by var)",
    "Combine / Simplify",
]


class AlgebraHelperApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Factoring Checker & f(x) = y Plotter")
        self.root.geometry("1280x780")
        self._check_job = None
        self.line_results = {}

        paned = ttk.PanedWindow(root, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        # --- LEFT PANE: Algebra Step Checker ---
        left = ttk.Frame(paned, padding=6)
        paned.add(left, weight=1)

        top_bar = ttk.Frame(left)
        top_bar.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(
            top_bar, text="Factoring / Step Checker", font=("Segoe UI", 11, "bold")
        ).pack(side=tk.LEFT)

        toggles = ttk.Frame(top_bar)
        toggles.pack(side=tk.RIGHT)
        self.wrap_output = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            toggles,
            text="Wrap long output",
            variable=self.wrap_output,
        ).pack(side=tk.LEFT, padx=(0, 8))

        self.single_var_mode = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            toggles,
            text="Single-letter vars (uu = u*u)",
            variable=self.single_var_mode,
            command=self.run_check,
        ).pack(side=tk.LEFT)

        ops_bar = ttk.Frame(left)
        ops_bar.pack(fill=tk.X, pady=(0, 4))

        self.expand_mode = tk.StringVar(value=EXPAND_MODES[0])
        ttk.Button(
            ops_bar,
            text="Expand (Ctrl+E)",
            command=lambda: self.apply_transform("expand"),
        ).pack(side=tk.LEFT)
        ttk.Combobox(
            ops_bar,
            textvariable=self.expand_mode,
            values=EXPAND_MODES,
            state="readonly",
            width=18,
        ).pack(side=tk.LEFT, padx=(3, 10))

        self.contract_mode = tk.StringVar(value=CONTRACT_MODES[0])
        ttk.Button(
            ops_bar,
            text="Contract (Ctrl+R)",
            command=lambda: self.apply_transform("contract"),
        ).pack(side=tk.LEFT)
        ttk.Combobox(
            ops_bar,
            textvariable=self.contract_mode,
            values=CONTRACT_MODES,
            state="readonly",
            width=16,
        ).pack(side=tk.LEFT, padx=(3, 10))

        ttk.Label(ops_bar, text="var:").pack(side=tk.LEFT)
        self.target_var_entry = ttk.Entry(ops_bar, width=4)
        self.target_var_entry.insert(0, "x")
        self.target_var_entry.pack(side=tk.LEFT, padx=(2, 0))

        hint = ttk.Label(
            left,
            text="Multiline: trailing + - * = \\ or unclosed ( )  |  Blank line = new block  |  Right-click for options",
            foreground="#555555",
            font=("Segoe UI", 9),
        )
        hint.pack(anchor="w", pady=(0, 4))

        editor_frame = ttk.Frame(left)
        editor_frame.pack(fill=tk.BOTH, expand=True)

        self.gutter = tk.Text(
            editor_frame,
            width=4,
            padx=4,
            pady=4,
            takefocus=0,
            border=0,
            background="#f3f3f3",
            foreground="#666666",
            font=("Consolas", 11),
            wrap="none",
            state="disabled",
        )
        self.gutter.pack(side=tk.LEFT, fill=tk.Y)

        self.editor = tk.Text(
            editor_frame,
            padx=6,
            pady=4,
            undo=True,
            wrap="none",
            font=("Consolas", 11),
        )
        self.editor.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        scroll_y = ttk.Scrollbar(editor_frame, orient=tk.VERTICAL, command=self._on_scroll)
        scroll_y.pack(side=tk.RIGHT, fill=tk.Y)
        self.editor.configure(
            yscrollcommand=lambda *args: self._sync_scroll(scroll_y, *args)
        )

        try:
            self.editor.tag_configure(
                "err",
                underline=True,
                underlinefg="#d32f2f",
                background="#ffebee",
                foreground="#b71c1c",
            )
        except tk.TclError:
            self.editor.tag_configure(
                "err", underline=True, background="#ffebee", foreground="#b71c1c"
            )
        self.gutter.tag_configure("g_ok", foreground="#2e7d32")
        self.gutter.tag_configure(
            "g_err", foreground="#d32f2f", font=("Consolas", 11, "bold")
        )
        self.gutter.tag_configure("g_info", foreground="#1565c0")
        self.gutter.tag_configure("g_start", foreground="#555555")

        btn_bar = ttk.Frame(left)
        btn_bar.pack(fill=tk.X, pady=(6, 2))
        ttk.Button(
            btn_bar, text="Plot Current Statement →", command=self.send_line_to_plot
        ).pack(side=tk.LEFT)
        ttk.Button(btn_bar, text="Clear", command=self.clear_editor).pack(side=tk.RIGHT)

        self.status_lbl = ttk.Label(
            left, text="Ready", foreground="#333333", font=("Segoe UI", 10)
        )
        self.status_lbl.pack(fill=tk.X, pady=(4, 0))

        self.ctx_menu = tk.Menu(self.editor, tearoff=0)
        self.ctx_menu.add_command(
            label="Expand (Ctrl+E)", command=lambda: self.apply_transform("expand")
        )
        expand_sub = tk.Menu(self.ctx_menu, tearoff=0)
        for m in EXPAND_MODES:
            expand_sub.add_command(
                label=m, command=lambda mode=m: self.apply_transform("expand", mode)
            )
        self.ctx_menu.add_cascade(label="Expand How", menu=expand_sub)

        self.ctx_menu.add_command(
            label="Contract (Ctrl+R)", command=lambda: self.apply_transform("contract")
        )
        contract_sub = tk.Menu(self.ctx_menu, tearoff=0)
        for m in CONTRACT_MODES:
            contract_sub.add_command(
                label=m, command=lambda mode=m: self.apply_transform("contract", mode)
            )
        self.ctx_menu.add_cascade(label="Contract How", menu=contract_sub)
        self.ctx_menu.add_separator()
        self.ctx_menu.add_command(
            label="Plot Current Statement →", command=self.send_line_to_plot
        )
        self.ctx_menu.add_separator()
        self.ctx_menu.add_command(
            label="Cut", command=lambda: self.editor.event_generate("<<Cut>>")
        )
        self.ctx_menu.add_command(
            label="Copy", command=lambda: self.editor.event_generate("<<Copy>>")
        )
        self.ctx_menu.add_command(
            label="Paste", command=lambda: self.editor.event_generate("<<Paste>>")
        )

        self.editor.insert("1.0", SAMPLE_ALGEBRA)
        self.editor.bind("<KeyRelease>", self._schedule_check)
        self.editor.bind("<ButtonRelease-1>", self._update_cursor_status)
        self.editor.bind("<Button-3>", self._show_context_menu)
        self.editor.bind("<Button-2>", self._show_context_menu)
        self.editor.bind("<Control-e>", lambda _e: self._hotkey_transform("expand"))
        self.editor.bind("<Control-E>", lambda _e: self._hotkey_transform("expand"))
        self.editor.bind("<Control-r>", lambda _e: self._hotkey_transform("contract"))
        self.editor.bind("<Control-R>", lambda _e: self._hotkey_transform("contract"))

        # --- RIGHT PANE: f(x) = y Quick Plotter ---
        right = ttk.Frame(paned, padding=6)
        paned.add(right, weight=1)

        ttk.Label(
            right, text="Quick f(x) = y Plotter", font=("Segoe UI", 11, "bold")
        ).pack(anchor="w")

        ctrl_frame = ttk.Frame(right)
        ctrl_frame.pack(fill=tk.X, pady=4)

        ttk.Label(ctrl_frame, text="Functions (one per line):").grid(
            row=0, column=0, sticky="w"
        )
        self.plot_input = tk.Text(ctrl_frame, height=4, font=("Consolas", 10), undo=True)
        self.plot_input.grid(row=1, column=0, columnspan=4, sticky="ew", pady=(2, 4))
        self.plot_input.insert("1.0", "(x+2)(x+3)\nx^2 + 5x + 6\n")

        ttk.Label(ctrl_frame, text="Params (e.g. A=5, B=6):").grid(
            row=2, column=0, sticky="w"
        )
        self.params_entry = ttk.Entry(ctrl_frame)
        self.params_entry.grid(row=2, column=1, sticky="ew", padx=(4, 8))
        self.params_entry.insert(0, "A=5, B=6")

        ttk.Label(ctrl_frame, text="x min / max:").grid(row=2, column=2, sticky="e")
        range_box = ttk.Frame(ctrl_frame)
        range_box.grid(row=2, column=3, sticky="e")
        self.xmin_entry = ttk.Entry(range_box, width=6)
        self.xmin_entry.insert(0, "-8")
        self.xmin_entry.pack(side=tk.LEFT)
        ttk.Label(range_box, text=" to ").pack(side=tk.LEFT)
        self.xmax_entry = ttk.Entry(range_box, width=6)
        self.xmax_entry.insert(0, "8")
        self.xmax_entry.pack(side=tk.LEFT)

        ctrl_frame.columnconfigure(1, weight=1)

        plot_btns = ttk.Frame(right)
        plot_btns.pack(fill=tk.X, pady=(0, 4))
        ttk.Button(plot_btns, text="Plot f(x)", command=self.update_plot).pack(
            side=tk.LEFT
        )
        self.roots_lbl = ttk.Label(
            plot_btns, text="", foreground="#333333", font=("Segoe UI", 9)
        )
        self.roots_lbl.pack(side=tk.LEFT, padx=10)

        self.fig = Figure(figsize=(5.5, 4.5), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        toolbar = NavigationToolbar2Tk(self.canvas, right)
        toolbar.update()

        self.run_check()
        self.update_plot()

    def _show_context_menu(self, event):
        self.editor.mark_set(tk.INSERT, f"@{event.x},{event.y}")
        self._update_cursor_status()
        self.ctx_menu.tk_popup(event.x_root, event.y_root)

    def _hotkey_transform(self, action: str):
        self.apply_transform(action)
        return "break"

    def _current_statement(self):
        cur_line = int(self.editor.index(tk.INSERT).split(".")[0])
        entry = self.line_results.get(cur_line)
        if entry:
            return entry[2]
        return None

    def apply_transform(self, action: str, mode_override: str | None = None):
        mode = mode_override or (
            self.expand_mode.get() if action == "expand" else self.contract_mode.get()
        )
        if mode_override:
            if action == "expand":
                self.expand_mode.set(mode)
            else:
                self.contract_mode.set(mode)

        stmt = self._current_statement()
        if not stmt or stmt["kind"] != "stmt" or stmt["text"].lower().startswith("let "):
            self.status_lbl.configure(
                text="Put cursor on a math expression or equation first",
                foreground="#c62828",
            )
            return

        clean = stmt["text"]
        insert_after_line = stmt["end"]
        single = self.single_var_mode.get()
        target_var = self.target_var_entry.get().strip()

        try:
            if "=" in clean:
                parts = clean.split("=")
                if len(parts) != 2:
                    raise ValueError("More than one '=' in statement")
                lhs_py = preprocess_math(parts[0], single)
                rhs_py = preprocess_math(parts[1], single)
                pre1, new_lhs, next_idx = transform_expr(
                    lhs_py, action, mode, target_var, single, 1
                )
                pre2, new_rhs, _ = transform_expr(
                    rhs_py, action, mode, target_var, single, next_idx
                )
                renames = pre1 + pre2
                new_stmt = f"{new_lhs} = {new_rhs}"
            else:
                py = preprocess_math(clean, single)
                renames, new_stmt, _ = transform_expr(
                    py, action, mode, target_var, single, 1
                )
        except Exception as exc:
            self.status_lbl.configure(
                text=f"{action.title()} error: {exc}", foreground="#c62828"
            )
            return

        if self.wrap_output.get():
            new_stmt = wrap_math_lines(new_stmt, width=76)

        insert_blocks = []
        if renames:
            let_str = "let " + ", ".join(renames)
            if self.wrap_output.get() and len(let_str) > 76:
                let_str = let_str.replace(", ", ",\n    ")
            insert_blocks.append(let_str)
        insert_blocks.append(new_stmt)

        payload_text = "\n".join(insert_blocks)
        self.editor.insert(f"{insert_after_line}.end", "\n" + payload_text)
        added_lines = payload_text.count("\n") + 1
        new_cursor_line = insert_after_line + added_lines
        self.editor.mark_set(tk.INSERT, f"{new_cursor_line}.end")
        self.editor.see(tk.INSERT)
        self.run_check()

    def _on_scroll(self, *args):
        self.editor.yview(*args)
        self.gutter.yview(*args)

    def _sync_scroll(self, scrollbar, first, last):
        scrollbar.set(first, last)
        self.gutter.yview_moveto(first)

    def _schedule_check(self, _event=None):
        if self._check_job is not None:
            self.root.after_cancel(self._check_job)
        self._check_job = self.root.after(220, self.run_check)

    def clear_editor(self):
        self.editor.delete("1.0", tk.END)
        self.run_check()

    def run_check(self):
        self._check_job = None
        text = self.editor.get("1.0", "end-1c")
        lines = text.split("\n")
        self.line_results = check_lines(lines, self.single_var_mode.get())

        self.editor.tag_remove("err", "1.0", tk.END)
        self.gutter.configure(state="normal")
        self.gutter.delete("1.0", tk.END)

        for idx in range(1, len(lines) + 1):
            status, _, _ = self.line_results.get(idx, ("blank", "", None))
            if status == "ok":
                self.gutter.insert(tk.END, " ✓\n", "g_ok")
            elif status == "ok_cont":
                self.gutter.insert(tk.END, " │\n", "g_ok")
            elif status == "error":
                self.gutter.insert(tk.END, " ~\n", "g_err")
                self.editor.tag_add("err", f"{idx}.0", f"{idx}.end")
            elif status == "error_cont":
                self.gutter.insert(tk.END, " │\n", "g_err")
                self.editor.tag_add("err", f"{idx}.0", f"{idx}.end")
            elif status == "info":
                self.gutter.insert(tk.END, " →\n", "g_info")
            elif status == "info_cont":
                self.gutter.insert(tk.END, " │\n", "g_info")
            elif status == "start":
                self.gutter.insert(tk.END, " •\n", "g_start")
            elif status == "start_cont":
                self.gutter.insert(tk.END, " │\n", "g_start")
            else:
                self.gutter.insert(tk.END, "  \n")

        self.gutter.configure(state="disabled")
        self.gutter.yview_moveto(self.editor.yview()[0])
        self._update_cursor_status()

    def _update_cursor_status(self, _event=None):
        cur_line = int(self.editor.index(tk.INSERT).split(".")[0])
        status, msg, _ = self.line_results.get(cur_line, ("blank", "", None))
        if msg:
            color = "#c62828" if status.startswith("error") else "#2e7d32"
            self.status_lbl.configure(text=msg, foreground=color)
        else:
            total_err = sum(
                1 for s, _, _ in self.line_results.values() if s == "error"
            )
            if total_err == 0:
                self.status_lbl.configure(
                    text="All steps look good!", foreground="#2e7d32"
                )
            else:
                self.status_lbl.configure(
                    text=f"{total_err} statement(s) flagged — click a red line for details",
                    foreground="#c62828",
                )

    def send_line_to_plot(self):
        stmt = self._current_statement()
        if not stmt or stmt["kind"] != "stmt" or stmt["text"].lower().startswith("let "):
            return
        self.plot_input.delete("1.0", tk.END)
        self.plot_input.insert("1.0", stmt["text"])
        self.update_plot()

    def _parse_params(self):
        params = {}
        raw = self.params_entry.get().strip()
        if not raw:
            return params
        for item in raw.split(","):
            if "=" in item:
                k, v = item.split("=", 1)
                params[k.strip()] = float(v.strip())
        return params

    def update_plot(self):
        self.ax.clear()
        self.ax.axhline(0, color="black", linewidth=0.8, alpha=0.5)
        self.ax.axvline(0, color="black", linewidth=0.8, alpha=0.5)
        self.ax.grid(True, alpha=0.25)

        try:
            xmin = float(self.xmin_entry.get())
            xmax = float(self.xmax_entry.get())
            if xmin >= xmax:
                raise ValueError("x min must be < x max")
            params = self._parse_params()
        except Exception as exc:
            self.roots_lbl.configure(
                text=f"Plot input error: {exc}", foreground="#c62828"
            )
            self.canvas.draw()
            return

        xs = np.linspace(xmin, xmax, 1600)
        raw_lines = self.plot_input.get("1.0", "end-1c").split("\n")
        stmts = [it["text"] for it in group_statements(raw_lines) if it["kind"] == "stmt"]
        all_roots_summary = []

        for clean in stmts:
            if "=" in clean:
                lhs, rhs = clean.split("=", 1)
                if lhs.strip().lower() in ("y", "f(x)"):
                    expr_raw = rhs.strip()
                elif rhs.strip().lower() in ("y", "f(x)"):
                    expr_raw = lhs.strip()
                else:
                    expr_raw = f"({lhs.strip()}) - ({rhs.strip()})"
            else:
                expr_raw = clean

            try:
                py_expr = preprocess_math(expr_raw, self.single_var_mode.get())
                code, _ = compile_safe(py_expr)
                env = {
                    "__builtins__": {},
                    "x": xs,
                    "sqrt": lambda z: np.sqrt(np.where(z >= 0, z, np.nan)),
                    "sin": np.sin,
                    "cos": np.cos,
                    "tan": np.tan,
                    "abs": np.abs,
                    "log": lambda z: np.log(np.where(z > 0, z, np.nan)),
                    "exp": np.exp,
                }
                env.update(CONSTANTS_R)
                env.update(params)
                with np.errstate(divide="ignore", invalid="ignore"):
                    ys = eval(code, env)
                    if np.isscalar(ys):
                        ys = np.full_like(xs, float(ys), dtype=float)
                    ys = np.asarray(ys, dtype=float)
            except Exception as exc:
                self.roots_lbl.configure(
                    text=f"Error in '{clean}': {exc}", foreground="#c62828"
                )
                self.canvas.draw()
                return

            ys_plot = ys.copy()
            dy = np.abs(np.diff(ys_plot))
            ys_plot[np.where(dy > 50)[0]] = np.nan

            label = clean if len(clean) <= 36 else clean[:33] + "..."
            (line_obj,) = self.ax.plot(xs, ys_plot, linewidth=2, label=label)

            roots = []
            finite = np.isfinite(ys)
            for i in range(len(xs) - 1):
                if finite[i] and abs(ys[i]) < 1e-12:
                    roots.append(float(xs[i]))
                elif finite[i] and finite[i + 1]:
                    y1, y2 = ys[i], ys[i + 1]
                    if y1 * y2 < 0 and abs(y2 - y1) < 50:
                        r = xs[i] - y1 * (xs[i + 1] - xs[i]) / (y2 - y1)
                        roots.append(float(r))
            if roots:
                self.ax.scatter(
                    roots, [0] * len(roots), color=line_obj.get_color(), zorder=5, s=40
                )
                formatted = ", ".join(f"{r:.3g}" for r in roots[:6])
                all_roots_summary.append(f"{label}: [{formatted}]")

        if self.ax.get_legend_handles_labels()[0]:
            self.ax.legend(fontsize=8.5)
        self.ax.set_xlabel("x")
        self.ax.set_ylabel("y")
        self.fig.tight_layout()
        self.canvas.draw()

        if all_roots_summary:
            self.roots_lbl.configure(
                text="Roots: " + " | ".join(all_roots_summary), foreground="#2e7d32"
            )
        else:
            self.roots_lbl.configure(text="No roots in view", foreground="#555555")


if __name__ == "__main__":
    root = tk.Tk()
    AlgebraHelperApp(root)
    root.mainloop()