"""TensorScope §3.2–3.4 constraint machinery, reimplemented for this experiment.

This is an explicit bounded model, not the authors' missing constraint database.
Profiles and supported assertion predicates retain their provenance. Unsupported
predicates remain visible and can block a required constraint set. No eval of
source expressions is used. Shape relations, including negative indices, are
joint SMT constraints rather than independent random dimensions.
"""
from __future__ import annotations

import ast
import math
from numbers import Integral
import re
from dataclasses import asdict, dataclass, field
from typing import Any

DTYPES = ('bool', 'uint8', 'int8', 'uint16', 'int16', 'int32', 'int64', 'float16',
          'bfloat16', 'float32', 'float64', 'complex64', 'complex128', 'string', 'uint32', 'uint64')
KINDS = ('tensor', 'int', 'float', 'bool', 'list', 'tuple', 'string')
DTYPE_ID = {v: i for i, v in enumerate(DTYPES)}
KIND_ID = {v: i for i, v in enumerate(KINDS)}


class UnsupportedConstraint(ValueError):
    pass


@dataclass
class ParameterDomain:
    name: str
    kinds: tuple[str, ...] = ('tensor',)
    dtypes: tuple[str, ...] = DTYPES
    rank: tuple[int, int] = (0, 32)
    dimension: tuple[int, int] = (0, 1000000)
    shape: tuple[int | None, ...] | None = None
    value: tuple[int | float, int | float] | None = None
    provenance: str = ''


@dataclass
class ConstraintSet:
    parameters: list[ParameterDomain]
    predicates: list[dict[str, str]] = field(default_factory=list)
    unsupported: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


class JointConstraints:
    """Intersection and directional differences share the same symbolic inputs."""
    def __init__(self, source: ConstraintSet, target: ConstraintSet, max_rank=None):
        import z3
        max_rank = max_rank or max([32] + [max(p.rank[1], len(p.shape or ())) for p in source.parameters + target.parameters])
        self.z3, self.source, self.target, self.max_rank = z3, source, target, max_rank
        names = {p.name for p in source.parameters} | {p.name for p in target.parameters}
        self.symbols = {name: dict(kind=z3.Int(name + '.kind'), dtype=z3.Int(name + '.dtype'),
                                  rank=z3.Int(name + '.rank'), shape=z3.Array(name + '.shape', z3.IntSort(), z3.IntSort()),
                                  value=z3.Real(name + '.value'), minimum=z3.Real(name + '.minimum'),
                                  maximum=z3.Real(name + '.maximum')) for name in names}
        self.bounds = []
        for symbols in self.symbols.values():
            self.bounds += [symbols['rank'] >= 0, symbols['rank'] <= max_rank,
                            symbols['kind'] >= 0, symbols['kind'] < len(KINDS),
                            symbols['dtype'] >= 0, symbols['dtype'] < len(DTYPES),
                            symbols['minimum'] <= symbols['value'],
                            symbols['value'] <= symbols['maximum']]
            integer_dtype = z3.Or(*[symbols['dtype'] == DTYPE_ID[d] for d in DTYPES
                                   if d.startswith(('int', 'uint')) or d == 'bool'])
            self.bounds.append(z3.Implies(integer_dtype, z3.And(*[
                z3.IsInt(symbols[field]) for field in ('value', 'minimum', 'maximum')])))
            # A scalar or singleton tensor has the same value and both extrema.
            singleton = z3.And(*[z3.Or(symbols['rank'] <= i,
                                      z3.Select(symbols['shape'], i) == 1)
                                 for i in range(max_rank)])
            self.bounds.append(z3.Implies(singleton, z3.And(
                symbols['minimum'] == symbols['value'], symbols['maximum'] == symbols['value'])))
            for dtype in DTYPES:
                if dtype == 'bool':
                    low, high = 0, 1
                elif dtype.startswith(('int', 'uint')):
                    unsigned = dtype.startswith('uint')
                    bits = int(dtype[4:] if unsigned else dtype[3:])
                    low, high = (0, 2**bits-1) if unsigned else (-2**(bits-1), 2**(bits-1)-1)
                else:
                    continue
                self.bounds.append(z3.Implies(symbols['dtype'] == DTYPE_ID[dtype], z3.And(
                    symbols['minimum'] >= low, symbols['maximum'] <= high)))
        self.a = self._compile(source)
        self.b = self._compile(target)

    def expression(self, expression: str):
        return self._expression(ast.parse(expression, mode='eval').body)

    def _expression(self, node):
        z3 = self.z3
        if isinstance(node, ast.Constant) and type(node.value) in (int, float, bool):
            return node.value
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value in DTYPE_ID:
                return DTYPE_ID[node.value]
            if node.value in KIND_ID:
                return KIND_ID[node.value]
            raise UnsupportedConstraint('Unknown categorical literal: ' + node.value)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            return self.symbols[node.value.id][node.attr]
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) and node.value.attr == 'shape':
            name = node.value.value.id
            index = self._expression(node.slice)
            return z3.Select(self.symbols[name]['shape'], self.symbols[name]['rank'] + index if isinstance(index, int) and index < 0 else index)
        if isinstance(node, ast.UnaryOp):
            value = self._expression(node.operand)
            if isinstance(node.op, ast.Not):
                return z3.Not(value)
            if isinstance(node.op, ast.USub):
                return -value
        if isinstance(node, ast.BoolOp):
            return (z3.And if isinstance(node.op, ast.And) else z3.Or)(*[self._expression(v) for v in node.values])
        if isinstance(node, ast.BinOp):
            left, right = self._expression(node.left), self._expression(node.right)
            if isinstance(node.op, ast.Add): return left + right
            if isinstance(node.op, ast.Sub): return left - right
            if isinstance(node.op, ast.Mult): return left * right
            if isinstance(node.op, ast.Mod): return left % right
        if isinstance(node, ast.Compare):
            left, terms = self._expression(node.left), []
            for op, raw_right in zip(node.ops, node.comparators):
                right = self._expression(raw_right)
                if isinstance(op, ast.Eq): terms.append(left == right)
                elif isinstance(op, ast.NotEq): terms.append(left != right)
                elif isinstance(op, ast.Lt): terms.append(left < right)
                elif isinstance(op, ast.LtE): terms.append(left <= right)
                elif isinstance(op, ast.Gt): terms.append(left > right)
                elif isinstance(op, ast.GtE): terms.append(left >= right)
                else: raise UnsupportedConstraint('Unsupported comparison')
                left = right
            return z3.And(*terms)
        raise UnsupportedConstraint(ast.dump(node))

    def _compile(self, constraints):
        z3, terms = self.z3, []
        for domain in constraints.parameters:
            if domain.name not in self.symbols: raise UnsupportedConstraint(domain.name)
            v = self.symbols[domain.name]
            try:
                terms += [z3.Or(*[v['kind'] == KIND_ID[k] for k in domain.kinds]),
                          z3.Or(*[v['dtype'] == DTYPE_ID[d] for d in domain.dtypes])]
            except KeyError as exc: raise UnsupportedConstraint(str(exc)) from exc
            terms += [v['rank'] >= domain.rank[0], v['rank'] <= domain.rank[1]]
            for i in range(self.max_rank):
                dim = z3.Select(v['shape'], i)
                terms.append(z3.Implies(i < v['rank'], z3.And(dim >= domain.dimension[0], dim <= domain.dimension[1])))
            if domain.shape is not None:
                terms.append(v['rank'] == len(domain.shape))
                terms.extend(z3.Select(v['shape'], i) == n for i, n in enumerate(domain.shape) if n is not None)
            if domain.value:
                lo, hi = domain.value
                terms += [v['value'] >= lo, v['value'] <= hi, v['minimum'] >= lo, v['maximum'] <= hi]
        for predicate in constraints.predicates:
            try: terms.append(self.expression(predicate['expression']))
            except (KeyError, SyntaxError, UnsupportedConstraint) as exc:
                raise UnsupportedConstraint(f"{predicate}: {exc}") from exc
        return z3.And(*terms)

    def solver(self, region='intersection', require_complete=True):
        z3 = self.z3
        if require_complete and (self.source.unsupported or self.target.unsupported):
            raise UnsupportedConstraint('Required predicates remain unsupported')
        selection = {'intersection': z3.And(self.a, self.b), 'source_only': z3.And(self.a, z3.Not(self.b)),
                     'target_only': z3.And(self.b, z3.Not(self.a))}
        if region not in selection: raise ValueError(region)
        solver = z3.Solver()
        solver.set(timeout=5000)
        solver.add(*self.bounds, selection[region])
        return solver

    def check_observations(self, observations: dict, require_complete=True, region='intersection'):
        solver = self.solver(region, require_complete=require_complete)
        z3 = self.z3
        if set(observations) != set(self.symbols):
            return {'satisfiable': False, 'solver_status': 'unknown_incomplete_input_observation'}
        for name, obs in observations.items():
            required = set()
            if any(p.name == name and p.value is not None for p in self.source.parameters + self.target.parameters):
                required.update(('minimum', 'maximum'))
            for predicate in self.source.predicates + self.target.predicates:
                required.update(re.findall(r'\b' + re.escape(name) + r'\.(value|minimum|maximum)\b', predicate['expression']))
            if required:
                if obs.get('nonfinite_count', 0) or any(not math.isfinite(float(obs[k])) for k in ('minimum', 'maximum', 'value') if k in obs):
                    return {'satisfiable': False, 'solver_status': 'unknown_nonfinite_value_constraint'}
                if not required <= set(obs):
                    return {'satisfiable': False, 'solver_status': 'unknown_missing_or_empty_value_observation'}
                if 'value' in required and math.prod(obs['shape']) != 1:
                    return {'satisfiable': False, 'solver_status': 'unknown_multielement_value_predicate'}
            v = self.symbols[name]
            solver.add(v['kind'] == KIND_ID[obs.get('kind', 'tensor')], v['dtype'] == DTYPE_ID[obs['dtype']], v['rank'] == len(obs['shape']))
            solver.add(*[z3.Select(v['shape'], i) == n for i, n in enumerate(obs['shape'])])
            for key in ('value', 'minimum', 'maximum'):
                if key in obs and math.isfinite(float(obs[key])):
                    # Converting an int64 boundary to float first changes values
                    # above 2**53 and can turn an invalid seed into a SAT seed.
                    value = int(obs[key]) if isinstance(obs[key], Integral) else obs[key]
                    solver.add(v[key] == z3.RealVal(str(value)))
        answer = solver.check()
        return {'satisfiable': answer == z3.sat, 'solver_status': str(answer)}

    def solutions(self, region='intersection', limit=5, require_complete=True, restrictions=None):
        z3, results = self.z3, []
        solver = self.solver(region, require_complete)
        for name, restriction in (restrictions or {}).items():
            v = self.symbols[name]
            if 'shape' in restriction:
                solver.add(v['rank'] == len(restriction['shape']))
                solver.add(*[z3.Select(v['shape'], i) == n for i, n in enumerate(restriction['shape'])])
            if 'dtype' in restriction: solver.add(v['dtype'] == DTYPE_ID[restriction['dtype']])
        for _ in range(limit):
            if solver.check() != z3.sat: break
            model, item, blockers = solver.model(), {}, []
            for name, v in self.symbols.items():
                rank = model.eval(v['rank'], model_completion=True).as_long()
                dtype = model.eval(v['dtype'], model_completion=True).as_long()
                shape = [model.eval(z3.Select(v['shape'], i), model_completion=True).as_long() for i in range(rank)]
                kind = model.eval(v['kind'], model_completion=True).as_long()
                item[name] = {'kind': KINDS[kind], 'dtype': DTYPES[dtype], 'shape': shape}
                item[name]['numeric_exact'] = {}
                for field in ('value', 'minimum', 'maximum'):
                    evaluated = model.eval(v[field], model_completion=True)
                    if not z3.is_rational_value(evaluated):
                        raise UnsupportedConstraint('Non-rational numeric solution requires a different sampler')
                    fraction = evaluated.as_fraction()
                    item[name][field] = int(fraction) if fraction.denominator == 1 else float(fraction)
                    item[name]['numeric_exact'][field] = str(fraction)
                    blockers.append(v[field] != evaluated)
                blockers += [v['rank'] != rank, v['dtype'] != dtype, v['kind'] != kind]
                blockers += [z3.Select(v['shape'], i) != n for i, n in enumerate(shape)]
            results.append(item)
            solver.add(z3.Or(*blockers))
        return results


def normalize_predicate(expression):
    text = expression.strip().replace('&&', ' and ').replace('||', ' or ')
    text = re.sub(r'!(?!=)', ' not ', text)
    text = re.sub(r'\b(true|false)\b', lambda m: m[0].title(), text)
    text = re.sub(r'([A-Za-z_]\w*)\.(?:dim|ndimension)\(\)', r'\1.rank', text)
    text = re.sub(r'([A-Za-z_]\w*)\.size\((-?\d+)\)', r'\1.shape[\2]', text)
    text = re.sub(r'([A-Za-z_]\w*)\.ndim\b', r'\1.rank', text)
    return text.strip()


def extract_python_assertions(text, names):
    """Extract assert and if/raise predicates; unsupported expressions are explicit."""
    tree, predicates, unsupported = ast.parse(text), [], []
    dummy = ConstraintSet([ParameterDomain(name) for name in names])
    compiler = JointConstraints(dummy, dummy)
    for node in ast.walk(tree):
        raw = node.test if isinstance(node, ast.Assert) else None
        if isinstance(node, ast.If) and any(isinstance(s, ast.Raise) for s in node.body):
            raw = ast.UnaryOp(op=ast.Not(), operand=node.test)
        if raw is None: continue
        involved = {n.id for n in ast.walk(raw) if isinstance(n, ast.Name)}
        if not (involved & set(names)): continue
        item = {'expression': normalize_predicate(ast.unparse(raw)), 'provenance': f'python:line{node.lineno}'}
        try: compiler.expression(item['expression']); predicates.append(item)
        except (KeyError, SyntaxError, UnsupportedConstraint): unsupported.append(item)
    return predicates, unsupported


def extract_cpp_assertions(text, names):
    """Balanced macro extraction for common TORCH_CHECK / OP_REQUIRES predicates."""
    predicates, unsupported = [], []
    dummy = ConstraintSet([ParameterDomain(name) for name in names])
    compiler = JointConstraints(dummy, dummy)
    for match in re.finditer(r'\b(TORCH_CHECK|TORCH_INTERNAL_ASSERT|OP_REQUIRES)\s*\(', text):
        i, level, start, args, quote = match.end(), 0, match.end(), [], None
        while i < len(text):
            char = text[i]
            if quote:
                if char == quote and text[i-1] != '\\': quote = None
            elif char in ('"', "'"): quote = char
            elif char in '([{': level += 1
            elif char in ')]}':
                if level == 0: args.append(text[start:i]); break
                level -= 1
            elif char == ',' and level == 0: args.append(text[start:i]); start = i+1
            i += 1
        index = 1 if match[1] == 'OP_REQUIRES' else 0
        if len(args) <= index: continue
        expr = normalize_predicate(args[index])
        if not any(re.search(r'\b' + re.escape(n) + r'\b', expr) for n in names): continue
        item = {'expression': expr, 'provenance': f'cpp:offset{match.start()}:{match[1]}'}
        try: compiler.expression(expr); predicates.append(item)
        except (KeyError, SyntaxError, UnsupportedConstraint): unsupported.append(item)
    return predicates, unsupported


def error_constraints(message, parameter_names):
    """Runtime message -> predicate, without modifying any frozen source arrays."""
    names = list(parameter_names)
    patterns = [
        (r'input #(?P<index>\d+).*expected to be a (?P<dtype>\w+) tensor', 'dtype'),
        (r'(?P<name>\w+) must be (?:a |an )?(?P<dtype>float16|float32|float64|int32|int64|bool)', 'dtype'),
        (r'(?P<name>\w+) must (?:have|be of) rank (?P<rank>\d+)', 'rank'),
        (r'(?P<name>\w+) must be (?:greater than or equal to|>=) (?P<minimum>-?\d+)', 'minimum'),
    ]
    for pattern, kind in patterns:
        found = re.search(pattern, message, re.I)
        if not found: continue
        values = found.groupdict()
        name = values.get('name')
        if 'index' in values:
            index = int(values['index'])
            if index >= len(names): continue
            name = names[index]
        if name not in names: continue
        if kind == 'dtype':
            dtype = {'float': 'float32', 'double': 'float64', 'half': 'float16'}.get(values['dtype'], values['dtype'])
            if dtype not in DTYPE_ID: continue
            expr = f"{name}.dtype == {dtype!r}"
        elif kind == 'rank': expr = f"{name}.rank == {int(values['rank'])}"
        else: expr = f"{name}.minimum >= {int(values['minimum'])}"
        return [{'expression': expr, 'provenance': 'runtime_error:' + message[:300]}]
    return []


class RangeExtension:
    """§3.4 stagnation schedule for NEW descendants, never original seed success."""
    def __init__(self, threshold=1000):
        self.threshold, self.stagnant, self.seen = threshold, 0, set()

    def observe(self, covered_lines):
        current = set(covered_lines)
        if current - self.seen: self.seen |= current; self.stagnant = 0
        else: self.stagnant += 1
        if self.stagnant < self.threshold: return False
        self.stagnant = 0
        self.threshold *= 2
        return True

    @staticmethod
    def expand(low, high, allowed_low, allowed_high):
        if not allowed_low <= low <= high <= allowed_high:
            raise ValueError('Sampling interval lies outside the allowed domain')
        if all(isinstance(value, Integral) for value in (low, high, allowed_low, allowed_high)):
            # Preserve boundary tests such as int64 max; a float midpoint can
            # round both endpoints to the same number or outside the dtype.
            mid = max(1, (high-low)//2)
            while mid and (low-mid < allowed_low or high+mid > allowed_high):
                mid //= 2
            return int(low-mid), int(high+mid)
        mid = (high-low)/2
        if mid == 0: mid = 0.5
        while low-mid < allowed_low or high+mid > allowed_high:
            mid /= 2
            if mid < 1e-12: return (low, high)
        return low-mid, high+mid
