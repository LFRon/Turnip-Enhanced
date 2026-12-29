/*
 * Copyright 2026 Igalia S.L.
 * SPDX-License-Identifier: MIT
 */

#include "ir3_nir.h"

/*
 * isam goes through the texture processor (TP). With ldib, the shader
 * processor (SP) sends the load to UCHE itself, without the TP. If all fibers
 * of a wave load from the same address, isam still does the work once for each
 * fiber.
 *
 * This pass moves read-only vector loads with a uniform address to ldib, by
 * adding ACCESS_BYPASS_TP_HINT_IR3. Scalar loads stay on isam.
 *
 * ldib time / isam time on A725, A740 and A750, uniform address:
 * vec2 to vec4: 0.47-0.67, scalar: 1.2-3.5.
 */

static bool
is_uniform_vector_load(nir_intrinsic_instr *intr)
{
   if (intr->intrinsic != nir_intrinsic_load_ssbo_ir3)
      return false;

   enum gl_access_qualifier access = nir_intrinsic_access(intr);
   if (!(access & ACCESS_CAN_REORDER) || (access & ACCESS_BYPASS_TP_HINT_IR3))
      return false;

   if (intr->def.num_components < 2)
      return false;

   for (unsigned i = 0; i < 3; i++) {
      if (nir_src_is_divergent(&intr->src[i]))
         return false;
   }

   return true;
}

static bool
opt_uniform_ssbo_loads_impl(nir_function_impl *impl)
{
   bool progress = false;

   nir_metadata_require(impl, nir_metadata_divergence);

   /* Skip the preamble, because it runs in one fiber. */
   ir3_nir_foreach_main_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (!is_uniform_vector_load(intr))
            continue;

         nir_intrinsic_set_access(
            intr, nir_intrinsic_access(intr) | ACCESS_BYPASS_TP_HINT_IR3);
         progress = true;
      }
   }

   return nir_progress(progress, impl, nir_metadata_all);
}

bool
ir3_nir_opt_uniform_ssbo_loads(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl (impl, shader)
      progress |= opt_uniform_ssbo_loads_impl(impl);

   return progress;
}
