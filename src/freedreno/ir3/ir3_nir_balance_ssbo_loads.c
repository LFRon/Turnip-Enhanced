/*
 * Copyright 2026 Igalia S.L.
 * SPDX-License-Identifier: MIT
 */

#include "ir3_nir.h"

/*
 * The backend has two instructions for a read-only SSBO load. isam goes
 * through the texture processor (TP), like texture samples. With ldib, the
 * shader processor (SP) sends the load to UCHE itself, without the TP. isam is
 * used by default. If a shader has many buffer loads and texture
 * instructions, the TP is the bottleneck, while the SP could send more loads.
 *
 * This pass moves loads to ldib, by adding ACCESS_BYPASS_TP_HINT_IR3, until
 * the moved loads are LDIB_SHARE_PCT of the TP instructions. It moves whole
 * buffers, the buffers with the fewest loads first. If the next buffer does
 * not fit, it moves only the first loads of that buffer, in program order. A
 * load in a loop counts once for each iteration. Keeping loads from the same
 * buffer together helps preserve cache locality.
 */

#define LDIB_SHARE_PCT 30

#define MAX_BUFFERS 32

/* With fewer loads, the TP is not busy enough. */
#define MIN_LOADS 8

/* Weight of one loop level when the trip count is not known. */
#define LOOP_WEIGHT 8

/* Maximum weight of one instruction. This prevents an overflow. */
#define MAX_WEIGHT 4096

/* Loads with the same key use the same buffer. */
struct buffer_key {
   /* Constant buffer index, or SSA index of a non-constant buffer index. */
   unsigned index;
   unsigned is_const : 1;
   unsigned bindless : 1;
   /* Descriptor set of a bindless descriptor. */
   unsigned set : 3;
};

struct ssbo_buffer {
   struct buffer_key key;
   unsigned num_loads;
   bool use_ldib;
};

struct balance_state {
   const struct ir3_compiler *compiler;
   struct ssbo_buffer buffers[MAX_BUFFERS];
   unsigned num_buffers;
   unsigned num_loads;
   unsigned num_tex;
   bool overflow;

   /* Buffer that is only partially moved to ldib: its first loads move until
    * their weight reaches partial_budget.
    */
   struct ssbo_buffer *partial;
   unsigned partial_budget;
   unsigned partial_limit;
};

/* Loads from the same descriptor get the same key, also if the descriptor
 * index is not a constant.
 */
static struct buffer_key
get_buffer_key(nir_intrinsic_instr *intr)
{
   struct buffer_key key = {0};
   nir_src *index = &intr->src[0];

   nir_intrinsic_instr *res = ir3_bindless_resource(intr->src[0]);
   if (res) {
      key.bindless = true;
      key.set = nir_intrinsic_desc_set(res);
      index = &res->src[0];
   }

   key.is_const = nir_src_is_const(*index);
   key.index = key.is_const ? nir_src_as_uint(*index) : index->ssa->index;
   return key;
}

static bool
buffer_key_equal(struct buffer_key a, struct buffer_key b)
{
   return a.index == b.index && a.is_const == b.is_const &&
          a.bindless == b.bindless && a.set == b.set;
}

static struct ssbo_buffer *
get_buffer(struct balance_state *state, struct buffer_key key, bool create)
{
   for (unsigned i = 0; i < state->num_buffers; i++) {
      if (buffer_key_equal(state->buffers[i].key, key))
         return &state->buffers[i];
   }

   if (!create)
      return NULL;

   if (state->num_buffers == MAX_BUFFERS) {
      state->overflow = true;
      return NULL;
   }

   struct ssbo_buffer *buf = &state->buffers[state->num_buffers++];
   *buf = (struct ssbo_buffer){.key = key};
   return buf;
}

/* Get how often the instructions in a block run, relative to the start of
 * the function. Multiply the trip counts of all the loops that contain the
 * block.
 */
static unsigned
get_block_weight(nir_block *block)
{
   unsigned weight = 1;

   for (nir_cf_node *node = block->cf_node.parent; node; node = node->parent) {
      if (node->type != nir_cf_node_loop)
         continue;

      nir_loop *loop = nir_cf_node_as_loop(node);
      unsigned trip_count = LOOP_WEIGHT;
      if (loop->info && loop->info->max_trip_count)
         trip_count = loop->info->max_trip_count;
      else if (loop->info && loop->info->guessed_trip_count)
         trip_count = loop->info->guessed_trip_count;

      weight = MIN2((uint64_t)weight * trip_count, MAX_WEIGHT);
   }

   return weight;
}

/* Count the loads and texture instructions that use the TP. */
static void
count_loads(nir_shader *shader, struct balance_state *state)
{
   nir_foreach_function_impl (impl, shader) {
      nir_metadata_require(impl, nir_metadata_loop_analysis,
                           shader->options->force_indirect_unrolling,
                           shader->options->force_indirect_unrolling_sampler);

      /* Skip the preamble, because it runs in one fiber. */
      ir3_nir_foreach_main_block (block, impl) {
         unsigned weight = get_block_weight(block);

         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_tex) {
               state->num_tex += weight;
               continue;
            }

            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (!ir3_nir_is_isam_ssbo_load(intr, state->compiler))
               continue;

            struct ssbo_buffer *buf =
               get_buffer(state, get_buffer_key(intr), true);
            if (!buf)
               return;

            buf->num_loads += weight;
            state->num_loads += weight;
         }
      }
   }
}

/* Select the buffers to move to ldib, the buffer with the fewest loads first.
 * Move whole buffers while they fit into LDIB_SHARE_PCT of the TP
 * instructions. Of the next buffer, move only as many loads as still fit.
 */
static bool
select_ldib_buffers(struct balance_state *state)
{
   uint64_t total = (uint64_t)state->num_loads + state->num_tex;
   unsigned budget = total * LDIB_SHARE_PCT / 100;
   bool progress = false;

   for (unsigned n = 0; n < state->num_buffers && budget > 0; n++) {
      struct ssbo_buffer *smallest = NULL;
      for (unsigned i = 0; i < state->num_buffers; i++) {
         struct ssbo_buffer *buf = &state->buffers[i];
         if (!buf->use_ldib &&
             (!smallest || buf->num_loads < smallest->num_loads))
            smallest = buf;
      }

      /* Keep at least half of the loads of the last buffer on isam. */
      unsigned max = smallest->num_loads;
      if (n == state->num_buffers - 1)
         max /= 2;

      if (max < smallest->num_loads || budget < smallest->num_loads) {
         state->partial = smallest;
         state->partial_budget = MIN2(budget, max);
         state->partial_limit = max;
         return progress || state->partial_budget > 0;
      }

      smallest->use_ldib = true;
      budget -= smallest->num_loads;
      progress = true;
   }

   return progress;
}

static bool
move_loads_to_ldib(nir_function_impl *impl, struct balance_state *state)
{
   bool progress = false;

   ir3_nir_foreach_main_block (block, impl) {
      unsigned weight = get_block_weight(block);

      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (!ir3_nir_is_isam_ssbo_load(intr, state->compiler))
            continue;

         struct ssbo_buffer *buf =
            get_buffer(state, get_buffer_key(intr), false);
         if (!buf)
            continue;

         if (buf == state->partial) {
            /* Allow rounding to the nearest load, but never move more
             * than half of the last buffer.
             */
            if (weight > state->partial_limit ||
                weight >= 2 * state->partial_budget)
               continue;
            state->partial_limit -= weight;
            state->partial_budget -= MIN2(weight, state->partial_budget);
         } else if (!buf->use_ldib) {
            continue;
         }

         nir_intrinsic_set_access(
            intr, nir_intrinsic_access(intr) | ACCESS_BYPASS_TP_HINT_IR3);
         progress = true;
      }
   }

   return nir_progress(progress, impl, nir_metadata_all);
}

bool
ir3_nir_balance_ssbo_loads(nir_shader *shader, const struct ir3_compiler *compiler)
{
   struct balance_state state = {.compiler = compiler};

   count_loads(shader, &state);

   if (state.overflow || state.num_loads < MIN_LOADS)
      return false;

   if (!select_ldib_buffers(&state))
      return false;

   bool progress = false;
   nir_foreach_function_impl (impl, shader)
      progress |= move_loads_to_ldib(impl, &state);

   return progress;
}
