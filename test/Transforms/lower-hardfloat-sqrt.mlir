// Copyright (c) 2026 Md Mahfuzul Haque Gazi
// SPDX-License-Identifier: MIT

// RUN: oasis-opt %s --oasis-lower-hardfloat-sqrt | FileCheck %s

func.func private @root(f32) -> f32 attributes {oasis.hardfloat_sqrt}
// CHECK-NOT: func.func private @root
// CHECK-LABEL: func.func @normalize
// CHECK: %[[ROOT:.*]] = math.sqrt %arg0 : f32
// CHECK: arith.divf %{{.*}}, %[[ROOT]] : f32
func.func @normalize(%x: f32) -> f32 {
  %one = arith.constant 1.0 : f32
  %r = func.call @root(%x) : (f32) -> f32
  %inv = arith.divf %one, %r : f32
  return %inv : f32
}
