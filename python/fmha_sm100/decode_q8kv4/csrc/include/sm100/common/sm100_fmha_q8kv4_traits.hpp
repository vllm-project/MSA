// SPDX-FileCopyrightText: Copyright (c) 2026 MiniMax
// SPDX-License-Identifier: MIT

#pragma once

#include "cutlass/cutlass.h"
#include "fmha_fusion.hpp"
#include <cstdint>

namespace cutlass::fmha::collective {

template <int HeadGroup = 16> struct Sm100FmhaQ8Kv4BaseTraits {
  static_assert(HeadGroup == 8 || HeadGroup == 16, "Q8KV4 decode supports GQA 8 or 16.");
  static constexpr int kTileQ = HeadGroup;
  static constexpr int kTileKv = 128;
  static constexpr int kSplitPlanTileQ = 128;
  static constexpr int kSplitPlanTileKv = 256;
  static constexpr int kHeadDim = 128;
  static constexpr int kPageSize = 128;
  static constexpr int kHeadGroup = HeadGroup;
  static constexpr int kScaleGroupSize = 16;
#ifndef MINIMAX_MSA_Q8KV4_BLOCK_SCALE_SHIFT
#error "The Q8KV4 JIT must define MINIMAX_MSA_Q8KV4_BLOCK_SCALE_SHIFT"
#endif
  // Block-scale staging: the dequant divides each E4M3 block scale by 2^kBlockScaleShift before
  // forming code x scale, so caches whose block scales use the full E4M3 range (products up to
  // 6 x 448) fit the E4M3 requant; the softmax and output scales fold the factor back. 0 for
  // caches whose products already fit, 3 for the vLLM / TransformerEngine convention.
  static constexpr int kBlockScaleShift = MINIMAX_MSA_Q8KV4_BLOCK_SCALE_SHIFT;
  static_assert(kBlockScaleShift >= 0 && kBlockScaleShift <= 7,
                "the block-scale shift is an E4M3 exponent offset.");
#ifndef MINIMAX_MSA_Q8KV4_OUTPUT_MXFP8
#error "The Q8KV4 JIT must define MINIMAX_MSA_Q8KV4_OUTPUT_MXFP8"
#endif
  // A separate variant, so a BF16-only caller runs a kernel without the MXFP8 epilogue.
  static constexpr bool kOutputMxfp8 = MINIMAX_MSA_Q8KV4_OUTPUT_MXFP8 != 0;

  static constexpr int kNumThreads = 512;
  static constexpr int kNumWarps = kNumThreads / cutlass::NumThreadsPerWarp;

  static constexpr int kNumLoadWarps = 1;
  static constexpr int kNumPageOffsetsWarps = 1;
  static constexpr int kNumMmaWarps = 1;
  static constexpr int kNumPaddingWarps = 1;
  static constexpr int kNumSoftmaxWarps = 4;
  static constexpr int kNumCorrectionWarps = 4;
  static constexpr int kNumTransformKvWarps = 4;

  static constexpr int kSoftmaxWarpStart = 0;
  static constexpr int kCorrectionWarpStart = 4;
  static constexpr int kMmaWarpStart = 8;
  static constexpr int kPageOffsetsWarpStart = 9;
  static constexpr int kPaddingWarpStart = 10;
  static constexpr int kSchedulerWarpStart = kPaddingWarpStart;
  static constexpr int kLoadWarpStart = 11;
  static constexpr int kTransformKvWarpStart = 12;

  static constexpr int kLoadMaxRegisters = 56;
  static constexpr int kPageOffsetsMaxRegisters = 56;
  static constexpr int kMmaMaxRegisters = 56;
  static constexpr int kPaddingMaxRegisters = 56;
  static constexpr int kSoftmaxMaxRegisters = 184;
  static constexpr int kCorrectionMaxRegisters = 128;
  static constexpr int kTransformKvMaxRegisters = 144;

#ifndef MINIMAX_MSA_Q8KV4_F16_MMA
#error "The Q8KV4 JIT must define MINIMAX_MSA_Q8KV4_F16_MMA"
#endif
  // FP16 operands: K and V are dequantized to FP16, where code x block scale is exact, and the QK
  // and PV MMAs take FP16 operands. K is stored thread = token onto the token's TMEM lane; V is
  // stored token-major to shared memory, the PV MMA's MN-major A operand; Q is converted from E4M3
  // once per item and P is stored as FP16. The layout is larger than the standard shared-memory
  // limit and takes the oversized configuration (see set_smem_attribute()). Otherwise K and V are
  // requantized to E4M3 into TMEM and the MMAs take FP8 operands.
  static constexpr bool kF16Mma = MINIMAX_MSA_Q8KV4_F16_MMA != 0;

  static constexpr int kNumStagesQ = 2;
  // Raw (TMA-landed) KV ring depth in half-tile stages.
  static constexpr int kNumStagesRawKv = 8;
  // Transformed ring depth in half-tile stages (K even, V odd). FP8 operands: twelve TMEM stages.
  // FP16 operands: a K stage takes its own TMEM columns and those of the V stage behind it, and
  // every V stage is one shared-memory stage.
  static constexpr int kNumStagesTransform = kF16Mma ? 8 : 12;
  static constexpr int kV16StageBytes = kTileKv * kHeadDim * 2;
  static constexpr int kNumStagesV16 = kF16Mma ? kNumStagesTransform / 2 : 0;
  static constexpr int kNumTmemCols = 512;

  static constexpr int kSmemQBytesPerStage = kTileQ * kHeadDim;
  // Raw stage data: the cache packs two E2M1 codes per byte. The FP8 V path has the TMA unpack
  // them to one byte per code for its transposing loads; the FP16 path reads K and V packed.
  static constexpr int kRawKvDataBytesPerStage =
      kF16Mma ? kTileKv * kHeadDim / 2 : kTileKv * kHeadDim;
  static constexpr int kRawKvScaleBytesPerStage = kTileKv * (kHeadDim / kScaleGroupSize);
  // Scale layout in the cache. K: byte token * 8 + group (one 8-byte row per token). V: byte
  // (token / 4) * 32 + group * 4 + token % 4, so each aligned 4-byte word holds the scales of four
  // consecutive tokens for one head-dim group, the order the V converters consume (a converted V
  // word covers four tokens at one dim; a K word covers four dims of one token).
  // FP16 fallback: a prepare pass converts each stage's V scales to F16 pairs (2x scratch) so the
  // V loop needs no scale conversions. The QMUL4 and FP16-operand paths consume the E4M3 words in
  // place.
  static constexpr bool kF16VScaleScratch = !MINIMAX_MSA_Q8KV4_HAS_QMUL4 && !kF16Mma;
  static constexpr int kRawKvScaleScratchBytesPerStage =
      kF16VScaleScratch ? 2 * kRawKvScaleBytesPerStage : 0;
  static constexpr int kRawKvStageBytes =
      kRawKvDataBytesPerStage + kRawKvScaleBytesPerStage + kRawKvScaleScratchBytesPerStage;
  static constexpr int kRawKvTmaBytes = kTileKv * (kHeadDim / 2) + kRawKvScaleBytesPerStage;

  static constexpr int kNumPageOffsetStages = 6;
  static constexpr int kPageOffsetsPerStage = 32;
  // Per-item selection records (page count, tail mask) published by the page-offsets warp and
  // read by every other working warp; the depth bounds how far the producer runs ahead.
  static constexpr int kNumSelectionStages = 4;
  static constexpr int kSelectionConsumerWarps = kNumLoadWarps + kNumMmaWarps + kNumSoftmaxWarps +
                                                 kNumCorrectionWarps + kNumTransformKvWarps;
  static constexpr int kSmemPBytesPerStage = (kF16Mma ? 2 : 1) * kSmemQBytesPerStage;
  static constexpr int kSmemPBytes = kNumStagesQ * kSmemPBytesPerStage;
  static constexpr int kSmemOBytes = kHeadGroup * kHeadDim * 2;
  // Balanced-schedule merge: a segment's workspace slot is one block of 16 rows x 256 B bf16
  // partial O followed by the 16 row LSEs, so the last arriving segment of an item fetches each
  // slot with one bulk copy into shared memory before folding. The planner cuts an item into at
  // most kMergeMaxSlots segments.
  static constexpr int kMergeMaxSlots = 8;
  static constexpr int kMergeSlotOBytes = kHeadGroup * kHeadDim * 2;
  static constexpr int kMergeSlotLseBytes = kHeadGroup * 4;
  static constexpr int kMergeSlotBytes = kMergeSlotOBytes + kMergeSlotLseBytes;
  static constexpr int kWarpGroupReductionFloats = 64;
  static constexpr int kTmemSwStateBytes = 16;
  static constexpr int kNumBarrierSlots = 128;
  static constexpr int kBarrierStorageBytes = kNumBarrierSlots * 8;
  static constexpr bool kPagedOnly = true;
  static constexpr bool kSingleTokenQ = true;
  static constexpr bool kSupportsSplitKv = false;
  static constexpr bool kEnableSplitKvPath = false;
  static constexpr bool kEnableStaticPath = true;

  static_assert(!kF16Mma || !MINIMAX_MSA_Q8KV4_HAS_QMUL4,
                "QMUL4 produces E4M3 operands; the FP16 operand path does not use it.");
  static_assert(kTransformKvWarpStart + kNumTransformKvWarps == kNumWarps,
                "FMHA forward decode uses all 16 warps in the q8kv4 task layout.");
  static_assert(kSmemQBytesPerStage == kHeadGroup * 128,
                "q8kv4 FMHA forward Q stage should match the expected SmemQ tile.");
  static_assert(kRawKvDataBytesPerStage == (kF16Mma ? 8192 : 16384),
                "q8kv4 FMHA forward raw KV stage stores one unpacked byte per fp4, or the packed "
                "nibbles on the FP16 operand path.");
  static_assert(kRawKvScaleBytesPerStage == 1024,
                "q8kv4 FMHA forward scale stage stores one E4M3 byte per 16 values.");
  static_assert(kRawKvScaleScratchBytesPerStage == (kF16VScaleScratch ? 2048 : 0),
                "q8kv4 FMHA forward scale scratch holds one F16 scale tile on the fallback path "
                "and nothing when the converters read the E4M3 words in place.");
  static_assert(kRawKvStageBytes ==
                    kRawKvDataBytesPerStage + 1024 + kRawKvScaleScratchBytesPerStage,
                "raw KV stage size must match the transformed-KV path.");
  static_assert(kRawKvTmaBytes == 9216,
                "raw KV TMA transaction bytes must match the SmemKv pipeline.");
  static_assert(kSplitPlanTileKv % kTileKv == 0,
                "split plan KV tile must map to FMHA forward decode KV tiles.");
  static_assert(kSplitPlanTileQ % kTileQ == 0,
                "split plan Q tile must map to FMHA forward decode Q tiles.");
};

template <int MaxTopK, bool EnableSplitKv, int HeadGroup = 16>
struct Sm100FmhaQ8Kv4SparseTraits : Sm100FmhaQ8Kv4BaseTraits<HeadGroup> {
  // Widest TopK list accepted at run time; the per-item tail mask holds one bit per page.
  static constexpr int kMaxSparseTopK = MaxTopK;
  static constexpr bool kEnableSplitKvPath = EnableSplitKv;
  static constexpr bool kEnableStaticPath = true;
  static_assert(MaxTopK > 0 && MaxTopK <= 64, "the selection tail mask holds at most 64 pages.");
};

template <bool IsSplitKV, SparseAttnMode kSparseAttnMode, bool IsQ8KV4, int SparseTopK = 16,
          int FixedQTokensPerBatch = 0, int HeadGroup = 16>
struct Sm100FmhaQ8Kv4TraitSelector {
  static_assert(IsQ8KV4, "this SM100 forward decode path is specialized for Q8KV4.");
  static_assert(kSparseAttnMode == SparseAttnMode::Sparse,
                "Q8KV4 decode only supports sparse attention.");
  static_assert(FixedQTokensPerBatch == 0, "Q8KV4 decode query length remains a runtime scalar.");
  using type = Sm100FmhaQ8Kv4SparseTraits<SparseTopK, IsSplitKV, HeadGroup>;
};

} // namespace cutlass::fmha::collective
