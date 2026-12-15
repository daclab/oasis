# Copyright (c) 2026 Md Mahfuzul Haque Gazi
# SPDX-License-Identifier: MIT

# Configure separately with MLIR_DIR from the torch-mlir-pinned LLVM build.
cmake_minimum_required(VERSION 3.20)
project(OASISFrontend LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(MLIR REQUIRED CONFIG)
add_executable(oasis-frontend-opt oasis-frontend-opt.cpp)
target_include_directories(oasis-frontend-opt SYSTEM PRIVATE ${MLIR_INCLUDE_DIRS} ${LLVM_INCLUDE_DIRS})
target_link_libraries(oasis-frontend-opt PRIVATE MLIROptLib MLIRArithDialect
  MLIRControlFlowDialect MLIRFuncDialect MLIRMathDialect MLIRMemRefDialect MLIRSCFDialect)
if(NOT LLVM_ENABLE_RTTI)
  target_compile_options(oasis-frontend-opt PRIVATE -fno-rtti)
endif()
