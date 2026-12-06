"""DLLens paper-derived components, authored locally (profile dllens-reimpl-v1).

References: arXiv:2406.07944v2 §3.1.1 Table 3 and §3.3.
This is a component implementation, not a replacement for the entire upstream
generator. Unsupported constraint expressions fail explicitly; no eval is used.
"""
from __future__ import annotations

import ast
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

PROPERTY_CONSTRAINT_PROBABILITY = 0.3
TENSOR_DTYPES = ("int32", "int64", "float16", "float32", "float64", "complex64", "complex128")


class UnsupportedConstraint(ValueError):
    pass


@dataclass(frozen=True)
class Solution:
    status: str
    values: dict[str, Any]
    reason: str | None = None


class ConstraintSolver:
    """Typed AST-to-Z3 scalar/property subset. Unknown/unsat stay distinct.

    Natural bounds are supplied explicitly (typically those from Table 3).
    Shape indices must be integer constants: no invented field-insensitive alias.
    """
    def __init__(self, variable_types: dict[str, str], *, timeout_ms: int = 1000):
        import z3
        if type(timeout_ms) is not int or timeout_ms <= 0:
            raise ValueError("timeout_ms must be positive")
        self.z3 = z3
        constructors = {"int": z3.Int, "real": z3.Real, "bool": z3.Bool, "str": z3.String}
        if any(t not in constructors for t in variable_types.values()):
            raise ValueError("Types must be int, real, bool or str")
        self.variables = {name: constructors[t](name) for name, t in variable_types.items()}
        self.timeout_ms = timeout_ms

    def require_numeric(self, *values: Any) -> None:
        if any(type(value) not in (int, float) and not self.z3.is_arith(value) for value in values):
            raise UnsupportedConstraint("Arithmetic requires numeric operands")

    @staticmethod
    def property_name(node: ast.AST) -> str:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.attr not in ("ndims", "dtype", "num_element", "intmin", "intmax", "value"):
                raise UnsupportedConstraint("Unsupported tensor property: " + node.attr)
            return node.value.id + "_" + node.attr
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) and node.value.attr == "shape" and isinstance(node.value.value, ast.Name):
            if isinstance(node.slice, ast.Constant) and type(node.slice.value) is int and node.slice.value >= 0:
                return f"{node.value.value.id}_shape_{node.slice.value}"
        raise UnsupportedConstraint("Only named variables and constant tensor property indices are supported")

    def expression(self, node: ast.AST) -> Any:
        z = self.z3
        if isinstance(node, ast.Constant) and type(node.value) in (int, float, bool, str):
            if isinstance(node.value, float) and not math.isfinite(node.value):
                raise UnsupportedConstraint("Nonfinite literal")
            return node.value
        if isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)):
            name = self.property_name(node)
            if name not in self.variables:
                raise UnsupportedConstraint("Undeclared variable: " + name)
            return self.variables[name]
        if isinstance(node, (ast.List, ast.Tuple)):
            return [self.expression(n) for n in node.elts]
        if isinstance(node, ast.BoolOp):
            values = [self.expression(n) for n in node.values]
            return z.And(*values) if isinstance(node.op, ast.And) else z.Or(*values)
        if isinstance(node, ast.UnaryOp):
            value = self.expression(node.operand)
            if isinstance(node.op, ast.Not): return z.Not(value)
            self.require_numeric(value)
            if isinstance(node.op, ast.USub): return -value
            if isinstance(node.op, ast.UAdd): return value
        if isinstance(node, ast.BinOp):
            left, right = self.expression(node.left), self.expression(node.right)
            self.require_numeric(left, right)
            if isinstance(node.op, ast.Add): return left + right
            if isinstance(node.op, ast.Sub): return left - right
            if isinstance(node.op, ast.Mult): return left * right
            # Division/modulo semantics (negative operands and zero) need an
            # explicitly selected policy; do not silently adopt Z3's semantics.
        if isinstance(node, ast.Compare):
            left, conditions = self.expression(node.left), []
            for op, n in zip(node.ops, node.comparators):
                right = self.expression(n)
                if isinstance(op, (ast.Is, ast.IsNot)):
                    if not (z.is_bool(left) or type(left) is bool) or type(right) is not bool:
                        raise UnsupportedConstraint("Identity is only supported for Boolean assertions")
                    condition = left == right if isinstance(op, ast.Is) else left != right
                elif isinstance(op, ast.Eq): condition = left == right
                elif isinstance(op, ast.NotEq): condition = left != right
                elif isinstance(op, ast.Lt): condition = left < right
                elif isinstance(op, ast.LtE): condition = left <= right
                elif isinstance(op, ast.Gt): condition = left > right
                elif isinstance(op, ast.GtE): condition = left >= right
                elif isinstance(op, (ast.In, ast.NotIn)) and isinstance(right, list):
                    condition = z.Or(*(left == item for item in right))
                    if isinstance(op, ast.NotIn): condition = z.Not(condition)
                else: raise UnsupportedConstraint("Unsupported comparison")
                conditions.append(condition)
                left = right
            return z.And(*conditions)
        raise UnsupportedConstraint("Unsupported expression: " + ast.dump(node, include_attributes=False))

    def parse(self, text: str) -> Any:
        tree = ast.parse(text)
        if len(tree.body) != 1 or not isinstance(tree.body[0], (ast.Assert, ast.Expr)):
            raise UnsupportedConstraint("Expected one assert or expression")
        statement = tree.body[0]
        try:
            value = self.expression(statement.test if isinstance(statement, ast.Assert) else statement.value)
        except (TypeError, self.z3.Z3Exception) as exc:
            raise UnsupportedConstraint("Invalid operand type: " + str(exc)) from exc
        if type(value) is bool: return self.z3.BoolVal(value)
        if not self.z3.is_bool(value): raise UnsupportedConstraint("Constraint is not boolean")
        return value

    def validate_constraint(self, text: str) -> bool:
        try:
            self.parse(text)
            return True
        except (UnsupportedConstraint, SyntaxError, TypeError, self.z3.Z3Exception):
            return False

    def solve(self, constraints: list[str]) -> Solution:
        z = self.z3
        solver = z.Solver()
        solver.set(timeout=self.timeout_ms)
        solver.add(*(self.parse(text) for text in constraints))
        status = solver.check()
        if status == z.unsat: return Solution("unsat", {})
        if status != z.sat: return Solution("unknown", {}, solver.reason_unknown())
        model, values = solver.model(), {}
        for name, var in self.variables.items():
            value = model.eval(var, model_completion=True)
            if z.is_int_value(value): values[name] = value.as_long()
            elif z.is_rational_value(value):
                values[name] = {"numerator": value.numerator_as_long(), "denominator": value.denominator_as_long()}
            elif z.is_bool(value): values[name] = z.is_true(value)
            elif z.is_string_value(value): values[name] = value.as_string()
            else: return Solution("unsupported_model", {}, str(value))
        return Solution("sat", values)


def invariant_constraints(samples: list[dict[str, Any]]) -> list[str]:
    """Properties shared by *all* validated observations, never one selected seed."""
    if not samples: raise ValueError("Need validated input observations")
    if any(set(s) != set(samples[0]) for s in samples):
        raise ValueError("Every observation must contain the same arguments")
    rows = []
    for sample in samples:
        properties: dict[str, Any] = {}
        for name, value in sample.items():
            if not name.isidentifier(): raise ValueError("Invalid argument name")
            if isinstance(value, np.ndarray):
                properties.update({name + ".ndims": value.ndim, name + ".dtype": str(value.dtype), name + ".num_element": value.size})
                properties.update({f"{name}.shape[{i}]": int(dim) for i, dim in enumerate(value.shape)})
            elif type(value) in (int, bool, str) or (type(value) is float and math.isfinite(value)):
                properties[name] = value
        rows.append(properties)
    return [f"assert ({key} == {rows[0][key]!r}) is True" for key in sorted(rows[0])
            if all(key in row and type(row[key]) is type(rows[0][key]) and row[key] == rows[0][key] for row in rows)]


class PropertyMutator:
    """Table 3 candidates; the caller must execute the source API to retain validity.

    Local choices: seeded NumPy RNG, finite num_element cap, flattened resize
    to preserve/repeat seed values when the requested shape changes.
    """
    def __init__(self, *, seed: int, num_element_limit: int):
        if type(num_element_limit) is not int or num_element_limit < 5:
            raise ValueError("Explicit num_element_limit >= 5 is required")
        self.rng = np.random.default_rng(seed)
        self.limit = num_element_limit

    def mutate(self, value: Any) -> list[tuple[str, Any]]:
        if type(value) is bool: return [("value", x) for x in (False, True)]
        if type(value) is int: return [("value", x) for x in range(-5, 6)]
        if type(value) is float: return [("value", float(x)) for x in self.rng.uniform(-100, 100, 5)]
        if not isinstance(value, np.ndarray): return []  # Table 3 excludes string/other mutation.
        if value.size > self.limit:
            raise ValueError("Seed tensor exceeds the explicit element limit")
        result: list[tuple[str, Any]] = []
        for ndim in range(6):
            shape = tuple(int(x) for x in self.rng.integers(1, 6, ndim))
            if math.prod(shape) <= self.limit: result.append(("ndims", np.resize(value, shape)))
        for axis in range(value.ndim):
            for size in range(1, 6):
                shape = list(value.shape); shape[axis] = size
                if math.prod(shape) <= self.limit: result.append((f"shape[{axis}]", np.resize(value, shape)))
        family = value.dtype.kind
        dtypes = {"i": TENSOR_DTYPES[:2], "u": TENSOR_DTYPES[:2], "f": TENSOR_DTYPES[2:5], "c": TENSOR_DTYPES[5:]}.get(family, ())
        result.extend(("dtype", value.astype(dtype)) for dtype in dtypes)
        # Table 3 does not bound num_element. This finite sampling policy is
        # recorded as a local implementation choice, not an author parameter.
        for size in self.rng.choice(self.limit, size=5, replace=False) + 1:
            result.append(("num_element", np.resize(value, (int(size),))))
        return result
