/*
 * Copyright (c) 2026 Md Mahfuzul Haque Gazi
 *
 * SPDX-License-Identifier: MIT
 * See LICENSE at the repository root.
 */

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include <limits>

using namespace mlir;

namespace {
Value constant(OpBuilder &b, Location loc, double value) {
  return b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(value));
}

Value lowerExp(OpBuilder &b, Location loc, Value x) {
  auto low = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OLT, x,
                                     constant(b, loc, -104));
  auto high = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OGT, x,
                                      constant(b, loc, 89));
  Value bounded =
      b.create<arith::SelectOp>(loc, low, constant(b, loc, -104), x);
  bounded = b.create<arith::SelectOp>(loc, high, constant(b, loc, 89), bounded);
  Value r = b.create<arith::MulFOp>(loc, bounded, constant(b, loc, 1.0 / 128));
  // Degree-ten Taylor polynomial at x/128, followed by seven squarings.
  constexpr int factorial[] = {1,   1,    2,     6,      24,     120,
                               720, 5040, 40320, 362880, 3628800};
  Value p = constant(b, loc, 1.0 / factorial[10]);
  for (int degree = 9; degree >= 0; --degree)
    p = b.create<arith::AddFOp>(loc, b.create<arith::MulFOp>(loc, p, r),
                                constant(b, loc, 1.0 / factorial[degree]));
  for (int i = 0; i < 7; ++i)
    p = b.create<arith::MulFOp>(loc, p, p);
  p = b.create<arith::SelectOp>(loc, low, constant(b, loc, 0), p);
  return b.create<arith::SelectOp>(
      loc, high, constant(b, loc, std::numeric_limits<float>::infinity()), p);
}

Value lowerErf(OpBuilder &b, Location loc, Value x) {
  // Abramowitz–Stegun 7.1.28, with the sign restored after evaluation.
  Value zero = constant(b, loc, 0), one = constant(b, loc, 1);
  auto neg = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OLT, x, zero);
  Value z = b.create<arith::SelectOp>(loc, neg,
                                      b.create<arith::SubFOp>(loc, zero, x), x);
  Value p = constant(b, loc, 0.0000430638);
  for (double c : {0.0002765672, 0.0001520143, 0.0092705272, 0.0422820123,
                   0.0705230784, 1.0})
    p = b.create<arith::AddFOp>(loc, b.create<arith::MulFOp>(loc, p, z),
                                constant(b, loc, c));
  Value inv = b.create<arith::DivFOp>(loc, one, p);
  for (int i = 0; i < 4; ++i)
    inv = b.create<arith::MulFOp>(loc, inv, inv);
  Value mag = b.create<arith::SubFOp>(loc, one, inv);
  Value result = b.create<arith::SelectOp>(
      loc, neg, b.create<arith::SubFOp>(loc, zero, mag), mag);
  auto isZero =
      b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ, x, zero);
  return b.create<arith::SelectOp>(loc, isZero, x, result);
}

bool equalsInteger(Value value, int64_t expected) {
  auto c = value.getDefiningOp<arith::ConstantOp>();
  auto attr = c ? dyn_cast<IntegerAttr>(c.getValue()) : IntegerAttr{};
  return attr && attr.getValue().getSExtValue() == expected;
}

void guardEmbeddingLoad(memref::LoadOp load) {
  auto indices = load.getIndices();
  if (indices.size() != 2)
    return;
  auto cast = indices.front().getDefiningOp<arith::IndexCastOp>();
  if (!cast)
    return;
  auto lowerAssert = dyn_cast_or_null<cf::AssertOp>(load->getPrevNode());
  if (!lowerAssert ||
      lowerAssert.getMsg() != "index must be larger or equal to 0")
    return;
  auto lower = lowerAssert.getArg().getDefiningOp<arith::CmpIOp>();
  if (!lower || lower.getOperation() != lowerAssert->getPrevNode() ||
      lower.getPredicate() != arith::CmpIPredicate::sge ||
      lower.getLhs() != cast.getIn() || !equalsInteger(lower.getRhs(), 0))
    return;
  auto upperAssert = dyn_cast_or_null<cf::AssertOp>(lower->getPrevNode());
  if (!upperAssert ||
      upperAssert.getMsg() != "index must be smaller than dim size")
    return;
  auto upper = upperAssert.getArg().getDefiningOp<arith::CmpIOp>();
  int64_t rows = load.getMemRefType().getDimSize(0);
  if (!upper || upper.getOperation() != upperAssert->getPrevNode() ||
      rows <= 0 || upper.getPredicate() != arith::CmpIPredicate::slt ||
      upper.getLhs() != indices.front() || !equalsInteger(upper.getRhs(), rows))
    return;
  OpBuilder b(load);
  auto loc = load.getLoc();
  Value token = cast.getIn();
  // Compare before index_cast to preserve the full-width token bounds.
  Value limit =
      b.create<arith::ConstantOp>(loc, b.getIntegerAttr(token.getType(), rows));
  Value valid =
      b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult, token, limit);
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  load->setOperand(
      1, b.create<arith::SelectOp>(loc, valid, indices.front(), zero));
  upperAssert.erase();
  lowerAssert.erase();
}

struct ApproxMathPass : PassWrapper<ApproxMathPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ApproxMathPass)
  StringRef getArgument() const override { return "oasis-approx-math"; }
  StringRef getDescription() const override {
    return "Legalize scalar f32 math and embedding gathers";
  }

  void runOnOperation() override {
    auto module = getOperation();
    SmallVector<memref::LoadOp> loads;
    SmallVector<Operation *> rewrites;
    module.walk([&](Operation *op) {
      if (auto load = dyn_cast<memref::LoadOp>(op))
        loads.push_back(load);
      if (isa<arith::TruncFOp, math::ExpOp, math::ErfOp, math::SqrtOp,
              math::RsqrtOp>(op))
        rewrites.push_back(op);
    });
    for (auto load : loads)
      guardEmbeddingLoad(load);

    func::FuncOp sqrtDecl;
    for (Operation *op : rewrites) {
      OpBuilder b(op);
      auto loc = op->getLoc();
      Value input = op->getOperand(0);
      Value result;
      if (isa<arith::TruncFOp>(op)) {
        auto c = input.getDefiningOp<arith::ConstantOp>();
        if (!c || !input.getType().isF64() ||
            !op->getResult(0).getType().isF32())
          continue;
        result =
            constant(b, loc, cast<FloatAttr>(c.getValue()).getValueAsDouble());
      } else {
        if (!op->getResult(0).getType().isF32()) {
          op->emitError("oasis-approx-math supports only scalar f32 ")
              << op->getName().getStringRef();
          return signalPassFailure();
        }
        if (isa<math::ExpOp>(op))
          result = lowerExp(b, loc, input);
        else if (isa<math::ErfOp>(op))
          result = lowerErf(b, loc, input);
        else {
          if (!sqrtDecl) {
            auto f32 = b.getF32Type();
            sqrtDecl = func::FuncOp::create(loc, "__oasis_sqrt_f32",
                                            b.getFunctionType({f32}, {f32}));
            sqrtDecl.setPrivate();
            sqrtDecl->setAttr("oasis.hardfloat_sqrt", b.getUnitAttr());
            SymbolTable(module).insert(sqrtDecl);
          }
          result = b.create<func::CallOp>(loc, sqrtDecl, ValueRange{input})
                       .getResult(0);
          if (isa<math::RsqrtOp>(op))
            result = b.create<arith::DivFOp>(loc, constant(b, loc, 1), result);
        }
      }
      op->getResult(0).replaceAllUsesWith(result);
      op->erase();
    }
  }
};
} // namespace

int main(int argc, char **argv) {
  DialectRegistry registry;
  registry
      .insert<arith::ArithDialect, cf::ControlFlowDialect, func::FuncDialect,
              math::MathDialect, memref::MemRefDialect, scf::SCFDialect>();
  PassRegistration<ApproxMathPass>();
  return asMainReturnCode(
      MlirOptMain(argc, argv, "OASIS frontend optimizer\n", registry));
}
