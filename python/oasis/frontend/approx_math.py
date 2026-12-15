# Copyright (c) 2026 Md Mahfuzul Haque Gazi
# SPDX-License-Identifier: MIT

"""Frontend-only scalar f32 exponential approximation and HardFloat square root hand-off.

Evaluate the degree-10 Taylor polynomial at x/128 using Horner's rule, then
square seven times. Range reduction keeps the polynomial argument in
[-104/128, 89/128]. Values below -104 round to zero in f32; values above
89 overflow. NaNs propagate through arithmetic, and infinities are selected
explicitly. This is an approximation, not a correctly rounded libm exp.

Also fold constant f64-to-f32 truncation (e.g. attention's scale), including
inexact conversions that upstream canonicalization leaves in place.

Root operations use a private function declaration. No LLVM ABI, integer/float conversions,
or backend linkage to torch-mlir. Unsupported types deliberately fail.
"""

from math import factorial

PASS_NAME = "oasis-approx-math"


def approximate_math(module) -> None:
    from torch_mlir import ir
    from torch_mlir.dialects import arith, func

    sqrt_decl = None

    def visit(operation):
        nonlocal sqrt_decl
        for region in operation.regions:
            for block in region.blocks:
                _guard_embedding_loads(block, ir, arith)
                for child in list(block.operations):
                    visit(child.operation)
        if operation.name == "arith.truncf" and operation.results[0].type == ir.F32Type.get():
            source = operation.operands[0].owner
            if isinstance(source, ir.OpView):
                source = source.operation
            if isinstance(source, ir.Operation) and source.name == "arith.constant":
                attr = source.attributes["value"]
                if operation.operands[0].type == ir.F64Type.get():
                    with ir.InsertionPoint(operation), operation.location:
                        value = ir.FloatAttr(attr).value
                        replacement = arith.ConstantOp(
                            ir.F32Type.get(), ir.FloatAttr.get(ir.F32Type.get(), value)
                        ).result
                        operation.results[0].replace_all_uses_with(replacement)
                    operation.erase()
            return
        if operation.name in ("math.sqrt", "math.rsqrt"):
            if operation.results[0].type != ir.F32Type.get():
                raise ValueError(f"oasis-approx-math supports only scalar f32 {operation.name}")
            with ir.InsertionPoint(operation), operation.location:
                f32 = ir.F32Type.get()
                if sqrt_decl is None:
                    with ir.InsertionPoint(module.body):
                        sqrt_decl = func.FuncOp(
                            "__oasis_sqrt_f32", ([f32], [f32]), visibility="private"
                        )
                        sqrt_decl.attributes["oasis.hardfloat_sqrt"] = ir.UnitAttr.get()
                        ir.SymbolTable(module.operation).insert(sqrt_decl.operation)
                replacement = func.CallOp(sqrt_decl, [operation.operands[0]]).result
                if operation.name == "math.rsqrt":
                    one = arith.ConstantOp(f32, ir.FloatAttr.get(f32, 1.0)).result
                    replacement = arith.DivFOp(one, replacement).result
                operation.results[0].replace_all_uses_with(replacement)
            operation.erase()
            return
        if operation.name not in ("math.exp", "math.erf"):
            return
        if operation.results[0].type != ir.F32Type.get():
            raise ValueError(f"oasis-approx-math supports only scalar f32 {operation.name}")
        with ir.InsertionPoint(operation), operation.location:
            f32 = ir.F32Type.get()

            def constant(value):
                return arith.ConstantOp(f32, ir.FloatAttr.get(f32, value)).result

            x = operation.operands[0]
            if operation.name == "math.erf":
                # Abramowitz and Stegun 7.1.28, evaluated on the absolute value.
                zero, one = constant(0.0), constant(1.0)
                neg = arith.CmpFOp(arith.CmpFPredicate.OLT, x, zero).result
                z = arith.SelectOp(neg, arith.SubFOp(zero, x).result, x).result
                p = constant(0.0000430638)
                for c in (
                    0.0002765672,
                    0.0001520143,
                    0.0092705272,
                    0.0422820123,
                    0.0705230784,
                    1.0,
                ):
                    p = arith.AddFOp(arith.MulFOp(p, z).result, constant(c)).result
                inv = arith.DivFOp(one, p).result
                for _ in range(4):
                    inv = arith.MulFOp(inv, inv).result
                magnitude = arith.SubFOp(one, inv).result
                result = arith.SelectOp(neg, arith.SubFOp(zero, magnitude).result, magnitude).result
                is_zero = arith.CmpFOp(arith.CmpFPredicate.OEQ, x, zero).result
                operation.results[0].replace_all_uses_with(
                    arith.SelectOp(is_zero, x, result).result
                )
                operation.erase()
                return
            low = arith.CmpFOp(arith.CmpFPredicate.OLT, x, constant(-104.0)).result
            high = arith.CmpFOp(arith.CmpFPredicate.OGT, x, constant(89.0)).result
            # Keep intermediate arithmetic finite for +/-infinity and huge inputs.
            bounded = arith.SelectOp(low, constant(-104.0), x).result
            bounded = arith.SelectOp(high, constant(89.0), bounded).result
            r = arith.MulFOp(bounded, constant(1.0 / 128)).result
            p = constant(1.0 / factorial(10))
            for degree in range(9, -1, -1):
                p = arith.AddFOp(
                    arith.MulFOp(p, r).result, constant(1.0 / factorial(degree))
                ).result
            for _ in range(7):
                p = arith.MulFOp(p, p).result
            p = arith.SelectOp(low, constant(0.0), p).result
            p = arith.SelectOp(high, constant(float("inf")), p).result
            operation.results[0].replace_all_uses_with(p)
        operation.erase()

    visit(module.operation)
    module.operation.verify()


def _guard_embedding_loads(block, ir, arith):
    """Recognize the pinned exporter's checked rank-two gather and guard its row address."""
    ops = [op.operation for op in block.operations]
    for i, load in enumerate(ops):
        if load.name != "memref.load" or len(load.operands) != 3 or i < 4:
            continue
        upper, hi_assert, lower, lo_assert = ops[i - 4 : i]
        if [op.name for op in (upper, hi_assert, lower, lo_assert)] != [
            "arith.cmpi",
            "cf.assert",
            "arith.cmpi",
            "cf.assert",
        ]:
            continue
        row = load.operands[1]
        cast = row.owner
        if isinstance(cast, ir.OpView):
            cast = cast.operation
        if not isinstance(cast, ir.Operation) or cast.name != "arith.index_cast":
            continue
        if not (
            upper.operands[0] == row
            and lower.operands[0] == cast.operands[0]
            and hi_assert.operands[0] == upper.results[0]
            and lo_assert.operands[0] == lower.results[0]
            and ir.StringAttr(hi_assert.attributes["msg"]).value
            == "index must be smaller than dim size"
            and ir.StringAttr(lo_assert.attributes["msg"]).value
            == "index must be larger or equal to 0"
            and ir.IntegerAttr(upper.attributes["predicate"]).value == arith.CmpIPredicate.slt.value
            and ir.IntegerAttr(lower.attributes["predicate"]).value == arith.CmpIPredicate.sge.value
        ):
            continue

        def integer_constant(value):
            owner = value.owner
            if isinstance(owner, ir.OpView):
                owner = owner.operation
            if isinstance(owner, ir.Operation) and owner.name == "arith.constant":
                return ir.IntegerAttr(owner.attributes["value"]).value
            return None

        rows = ir.MemRefType(load.operands[0].type).shape[0]
        if (
            rows <= 0
            or integer_constant(upper.operands[1]) != rows
            or integer_constant(lower.operands[1]) != 0
        ):
            continue
        with ir.InsertionPoint(load), load.location:
            # Compare before index_cast to keep the guard valid on narrow hardware addresses.
            token = cast.operands[0]
            limit = arith.ConstantOp(token.type, ir.IntegerAttr.get(token.type, rows)).result
            valid = arith.CmpIOp(arith.CmpIPredicate.ult, token, limit).result
            zero = arith.ConstantOp(row.type, ir.IntegerAttr.get(row.type, 0)).result
            load.operands[1] = arith.SelectOp(valid, row, zero).result
        hi_assert.erase()
        lo_assert.erase()
