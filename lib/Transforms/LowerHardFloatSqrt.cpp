/*
 * Copyright (c) 2026 Md Mahfuzul Haque Gazi
 *
 * SPDX-License-Identifier: MIT
 * See LICENSE at the repository root.
 */

// Restore marked scalar f32 square-root calls as math.sqrt for CIRCT.

#include "oasis/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/Builders.h"

namespace oasis {
#define GEN_PASS_DEF_LOWERHARDFLOATSQRT
#include "oasis/Transforms/Passes.h.inc"
} // namespace oasis

using namespace mlir;

namespace {
struct LowerHardFloatSqrtPass
    : oasis::impl::LowerHardFloatSqrtBase<LowerHardFloatSqrtPass> {
  void runOnOperation() override {
    auto module = getOperation();
    SmallVector<func::FuncOp> declarations;
    for (auto fn : module.getOps<func::FuncOp>())
      if (fn->hasAttr("oasis.hardfloat_sqrt"))
        declarations.push_back(fn);

    for (auto fn : declarations) {
      OpBuilder builder(fn);
      auto f32 = builder.getF32Type();
      if (!fn.isDeclaration() || !fn.isPrivate() ||
          fn.getFunctionType() != builder.getFunctionType({f32}, {f32})) {
        fn.emitError("expected private scalar f32 square root declaration");
        return signalPassFailure();
      }
      SmallVector<func::CallOp> calls;
      module.walk([&](func::CallOp call) {
        if (call.getCallee() == fn.getSymName())
          calls.push_back(call);
      });
      for (auto call : calls) {
        builder.setInsertionPoint(call);
        auto root = math::SqrtOp::create(builder, call.getLoc(), call.getOperand(0));
        call.getResult(0).replaceAllUsesWith(root.getResult());
        call.erase();
      }
      fn.erase();
    }
  }
};
} // namespace
