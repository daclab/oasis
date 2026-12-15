add_mlir_library(OASISTransforms
  LowerHardFloatSqrt.cpp
  FlattenMemref.cpp
  LowerMemrefCopy.cpp

  DEPENDS
  OASISTransformsIncGen

  LINK_LIBS PUBLIC
  MLIRAffineDialect
  MLIRArithDialect
  MLIRFuncDialect
  MLIRFuncTransforms
  MLIRMathDialect
  MLIRIR
  MLIRMemRefDialect
  MLIRPass
  MLIRTransformUtils
  )
