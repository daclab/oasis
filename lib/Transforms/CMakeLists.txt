# Copyright (c) 2026 Md Mahfuzul Haque Gazi
# SPDX-License-Identifier: MIT

add_mlir_library(OASISTransforms
  ApproxMath.cpp
  FlattenMemref.cpp
  LowerMemrefCopy.cpp

  DEPENDS
  OASISTransformsIncGen

  LINK_LIBS PUBLIC
  MLIRAffineDialect
  MLIRArithDialect
  MLIRFuncDialect
  MLIRFuncTransforms
  MLIRControlFlowDialect
  MLIRMathDialect
  MLIRSCFDialect
  MLIRIR
  MLIRMemRefDialect
  MLIRPass
  MLIRTransformUtils
  )
