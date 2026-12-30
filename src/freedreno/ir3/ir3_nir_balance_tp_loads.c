/*
 * Copyright 2026 Igalia S.L.
 * SPDX-License-Identifier: MIT
 */

#include "ir3_nir.h"

/*
 * The backend has two instructions for a read-only SSBO or image load. isam
 * goes through the texture processor (TP), like texture samples. With ldib,
 * the shader processor (SP) sends the load to UCHE itself, without the TP.
 * isam is used by default for read-only SSBO and image loads. If a shader has
 * many such loads and texture instructions, the TP is the bottleneck, while
 * the SP could send more loads.
 *
 * This pass moves loads to ldib, by adding ACCESS_BYPASS_TP_HINT_IR3, until
 * the moved loads are LDIB_SHARE_PCT of the TP instructions. It moves whole
 * buffers and images, the ones with the fewest loads first. If the next buffer
 * or image does not fit, it moves only the first loads of that one, in program
 * order. A load in a loop counts once for each iteration. Keeping loads from
 * the same buffer or image together helps preserve cache locality.
 */

#define LDIB_SHARE_PCT 30

#define MAX_GROUPS 64

/* With fewer loads, the TP is not busy enough. */
#define MIN_LOADS 8

/* Weight of one loop level when the trip count is not known. */
#define LOOP_WEIGHT 8

/* Maximum weight of one instruction. This prevents an overflow. */
#define MAX_WEIGHT 4096

/* Loads with the same key use the same buffer or image. */
struct load_key {
   /* Constant buffer/image index, or SSA index of a non-constant index. */
   unsigned index;
   unsigned is_const : 1;
   unsigned bindless : 1;
   unsigned is_image : 1;
   /* Descriptor set of a bindless descriptor. */
   unsigned set : 3;
};

struct load_group {
   struct load_key key;
   unsigned num_loads;
   bool use_ldib;
};

struct balance_state {
   const struct ir3_compiler *compiler;
   struct load_group groups[MAX_GROUPS];
   unsigned num_groups;
   unsigned num_loads;
   unsigned num_tex;
   bool overflow;

   /* Group that is only partially moved to ldib: its first loads move until
    * their weight reaches partial_budget.
    */
   struct load_group *partial;
   unsigned partial_budget;
   unsigned partial_limit;
};

static bool
is_balanceable_tp_load(nir_intrinsic_instr *intr,
                       const struct ir3_compiler *compiler)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_ssbo_ir3:
      return ir3_nir_is_isam_ssbo_load(intr, compiler);
   case nir_intrinsic_image_load:
   case nir_intrinsic_bindless_image_load:
      return ir3_nir_is_isam_image_load(intr);
   default:
      return false;
   }
}

/* Loads from the same descriptor get the same key, also if the descriptor
 * index is not a constant.
 */
static struct load_key
get_load_key(nir_intrinsic_instr *intr)
{
   struct load_key key = {0};
   key.is_image = intr->intrinsic == nir_intrinsic_image_load ||
                  intr->intrinsic == nir_intrinsic_bindless_image_load;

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
load_key_equal(struct load_key a, struct load_key b)
{
   return a.index == b.index && a.is_const == b.is_const &&
          a.bindless == b.bindless && a.is_image == b.is_image &&
          a.set == b.set;
}

static struct load_group *
get_group(struct balance_state *state, struct load_key key, bool create)
{
   for (unsigned i = 0; i < state->num_groups; i++) {
      if (load_key_equal(state->groups[i].key, key))
         return &state->groups[i];
   }

   if (!create)
      return NULL;

   if (state->num_groups == MAX_GROUPS) {
      state->overflow = true;
      return NULL;
   }

   struct load_group *group = &state->groups[state->num_groups++];
   *group = (struct load_group){.key = key};
   return group;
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
            if (!is_balanceable_tp_load(intr, state->compiler))
               continue;

            struct load_group *group =
               get_group(state, get_load_key(intr), true);
            if (!group)
               return;

            group->num_loads += weight;
            state->num_loads += weight;
         }
      }
   }
}

/* Select the groups to move to ldib, the one with the fewest loads first.
 * Move whole groups while they fit into LDIB_SHARE_PCT of the TP
 * instructions. Of the next group, move only as many loads as still fit.
 */
static bool
select_ldib_groups(struct balance_state *state)
{
   uint64_t total = (uint64_t)state->num_loads + state->num_tex;
   unsigned budget = total * LDIB_SHARE_PCT / 100;
   bool progress = false;

   for (unsigned n = 0; n < state->num_groups && budget > 0; n++) {
      struct load_group *smallest = NULL;
      for (unsigned i = 0; i < state->num_groups; i++) {
         struct load_group *group = &state->groups[i];
         if (!group->use_ldib &&
             (!smallest || group->num_loads < smallest->num_loads))
            smallest = group;
      }

      /* Keep at least half of the loads of the last group on isam. */
      unsigned max = smallest->num_loads;
      if (n == state->num_groups - 1)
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
         if (!is_balanceable_tp_load(intr, state->compiler))
            continue;

         struct load_group *group =
            get_group(state, get_load_key(intr), false);
         if (!group)
            continue;

         if (group == state->partial) {
            /* Allow rounding to the nearest load, but never move more
             * than half of the last group.
             */
            if (weight > state->partial_limit ||
                weight >= 2 * state->partial_budget)
               continue;
            state->partial_limit -= weight;
            state->partial_budget -= MIN2(weight, state->partial_budget);
         } else if (!group->use_ldib) {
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
ir3_nir_balance_tp_loads(nir_shader *shader, const struct ir3_compiler *compiler)
{
   struct balance_state state = {.compiler = compiler};

   count_loads(shader, &state);

   if (state.overflow || state.num_loads < MIN_LOADS)
      return false;

   if (!select_ldib_groups(&state))
      return false;

   bool progress = false;
   nir_foreach_function_impl (impl, shader)
      progress |= move_loads_to_ldib(impl, &state);

   return progress;
}
