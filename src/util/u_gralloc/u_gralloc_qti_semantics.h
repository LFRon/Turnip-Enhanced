/*
 * Mesa 3-D graphics library
 *
 * Copyright (C) 2026
 * SPDX-License-Identifier: MIT
 */

#ifndef U_GRALLOC_QTI_SEMANTICS_H
#define U_GRALLOC_QTI_SEMANTICS_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stdbool.h>
#include <stdint.h>

#include "drm-uapi/drm_fourcc.h"

/* Qualcomm repurposes the low 56 bits of its vendor DRM modifier as flags
 * (display/drm/sde_drm.h), so they combine with the generic QCOM COMPRESSED
 * and TILED tokens gralloc reports:
 *
 *   0x1   COMPRESSED  UBWC, compressed
 *   0x2   DX          ten-bit variant of the base format
 *   0x4   TIGHT       ten-bit, 4/3 packed ("TP10")
 *   0x8   TILE        UBWC, compression disabled
 *   0x10  ALPHA_SWAP  alpha ordering reversed
 *   0x20  LOSSY_8_5   lossy UBWC, 8:5 compression
 *   0x200 LOSSY_2_1   lossy UBWC, 2:1 compression
 *
 * The vendor byte must be masked off before testing a flag:
 * fourcc_mod_code(QCOM, flag) carries the vendor byte as well, so ANDing a
 * modifier with it yields a non-zero vendor byte for *every* QCOM modifier
 * and the test would always succeed.
 */
#define U_GRALLOC_QTI_MOD_COMPRESSED (UINT64_C(1) << 0)
#define U_GRALLOC_QTI_MOD_DX         (UINT64_C(1) << 1)
#define U_GRALLOC_QTI_MOD_TIGHT      (UINT64_C(1) << 2)
#define U_GRALLOC_QTI_MOD_TILE       (UINT64_C(1) << 3)
#define U_GRALLOC_QTI_MOD_ALPHA_SWAP (UINT64_C(1) << 4)
#define U_GRALLOC_QTI_MOD_LOSSY_8_5  (UINT64_C(1) << 5)
#define U_GRALLOC_QTI_MOD_LOSSY_2_1  (UINT64_C(1) << 9)
#define U_GRALLOC_QTI_MOD_FLAGS_MASK (UINT64_C(0x00ffffffffffffff))

/* Every flag combination that describes an UBWC-shaped allocation.  A QCOM
 * modifier without these flags (notably DX alone for linear P010) is a
 * linear variant and keeps its verbatim vendor plane geometry.
 */
#define U_GRALLOC_QTI_MOD_UBWC_FLAGS \
   (U_GRALLOC_QTI_MOD_COMPRESSED | U_GRALLOC_QTI_MOD_TILE | \
    U_GRALLOC_QTI_MOD_TIGHT | U_GRALLOC_QTI_MOD_LOSSY_8_5 | \
    U_GRALLOC_QTI_MOD_LOSSY_2_1)
#define U_GRALLOC_QTI_MOD_LOSSY_FLAGS \
   (U_GRALLOC_QTI_MOD_LOSSY_8_5 | U_GRALLOC_QTI_MOD_LOSSY_2_1)

/* Flags carried by a QTI vendor modifier, or 0 for any other modifier. */
static inline uint64_t
u_gralloc_qti_modifier_flags(uint64_t modifier)
{
   return fourcc_mod_is_vendor(modifier, QCOM)
             ? (modifier & U_GRALLOC_QTI_MOD_FLAGS_MASK)
             : 0;
}

static inline bool
u_gralloc_qti_modifier_is_ubwc(uint64_t modifier)
{
   return (u_gralloc_qti_modifier_flags(modifier) &
           U_GRALLOC_QTI_MOD_UBWC_FLAGS) != 0;
}

static inline bool
u_gralloc_qti_modifier_is_linear(uint64_t modifier)
{
   return fourcc_mod_is_vendor(modifier, QCOM) &&
          !u_gralloc_qti_modifier_is_ubwc(modifier);
}

static inline bool
u_gralloc_qti_modifier_is_lossy(uint64_t modifier)
{
   return (u_gralloc_qti_modifier_flags(modifier) &
           U_GRALLOC_QTI_MOD_LOSSY_FLAGS) != 0;
}

/* QTI layout variants without a definition in the driver: NV12 4R UBWC
 * (MMM_COLOR_FMT_NV124R_UBWC, different plane geometry) and lossy UBWC
 * (LOSSY_2_1 halves scanlines).  Imports must fail closed instead of
 * decoding them as ordinary NV12/RGBA UBWC.
 */
#define U_GRALLOC_QTI_HAL_PIXEL_FORMAT_YCbCr_420_SP_4R_UBWC 0x7fa30c07u
#define U_GRALLOC_QTI_USAGE_ALLOC_UBWC_4R (UINT64_C(1) << 55)
#define U_GRALLOC_QTI_USAGE_UBWC_L_2_TO_1 (UINT64_C(1) << 57)
#define U_GRALLOC_QTI_USAGE_UBWC_L_8_TO_5 (UINT64_C(1) << 59)
#define U_GRALLOC_QTI_USAGE_UNSUPPORTED_FLAGS \
   (U_GRALLOC_QTI_USAGE_ALLOC_UBWC_4R | \
    U_GRALLOC_QTI_USAGE_UBWC_L_2_TO_1 | \
    U_GRALLOC_QTI_USAGE_UBWC_L_8_TO_5)

static inline bool
u_gralloc_qti_hal_format_unsupported(uint32_t hal_format)
{
   return hal_format == U_GRALLOC_QTI_HAL_PIXEL_FORMAT_YCbCr_420_SP_4R_UBWC;
}

static inline bool
u_gralloc_qti_usage_unsupported(uint64_t usage)
{
   return (usage & U_GRALLOC_QTI_USAGE_UNSUPPORTED_FLAGS) != 0;
}

/* Ten-bit YUV packing that has no DRM fourcc.  TP10 is carried under the
 * DRM_FORMAT_NV12 identity and must keep that identity for the external
 * format query, but its UBWC layout and sampler format differ from NV12.
 * P010 does have a native fourcc and is resolved separately, so it is not
 * represented here.
 */
enum u_gralloc_qti_yuv10_mode {
   U_GRALLOC_QTI_YUV10_NONE = 0,
   U_GRALLOC_QTI_YUV10_TIGHT,
};

enum u_gralloc_qti_yuv10_mode
u_gralloc_qti_get_yuv10_mode(uint32_t hal_format, uint32_t drm_fourcc,
                             uint64_t modifier);

/* Legacy (gralloc1-era, pre-gralloc4) Qualcomm HAL format codes and the DRM
 * identity of the buffers they describe.  That HAL generation has no
 * DRM-format reporting at all, so the identity comes from the public vendor
 * format definitions (QtiGrallocDefs.h) and the vendor plane-info rules
 * (gr_utils.cpp GetYUVPlaneInfo).  Only the legacy backends consult this
 * table; the standard transports never resolve formats through it.
 */
struct u_gralloc_qti_legacy_format {
   uint32_t hal_format; /* QTI HAL_PIXEL_FORMAT_* code */
   uint32_t drm_fourcc; /* DRM_FORMAT_* identity */
};

/* Returns NULL when the HAL format is not a legacy Qualcomm format. */
const struct u_gralloc_qti_legacy_format *
u_gralloc_qti_legacy_format_of(uint32_t hal_format);

#ifdef __cplusplus
}
#endif

#endif
