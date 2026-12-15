#[derive(Clone, Debug)]
enum FlowOnlyExclusion {
    Local(Vec<bool>),
    Vars(BTreeSet<i64>),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum FallbackMetric {
    Selected,
    Variance,
}

#[derive(Clone, Debug)]
struct FlowOnlyCandidate {
    flow: f64,
    node_id: i64,
    child_idx: usize,
    exclusion: FlowOnlyExclusion,
}

#[derive(Clone, Debug)]
struct FlowOnlyQueueItem {
    flow: f64,
    order: usize,
    candidate_idx: usize,
}

impl PartialEq for FlowOnlyQueueItem {
    fn eq(&self, other: &Self) -> bool {
        self.flow.to_bits() == other.flow.to_bits()
            && self.order == other.order
            && self.candidate_idx == other.candidate_idx
    }
}

impl Eq for FlowOnlyQueueItem {}

impl PartialOrd for FlowOnlyQueueItem {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for FlowOnlyQueueItem {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.flow
            .total_cmp(&other.flow)
            .then_with(|| other.order.cmp(&self.order))
            .then_with(|| other.candidate_idx.cmp(&self.candidate_idx))
    }
}

#[derive(Clone, Debug, Default)]
struct FlowOnlyCandidateQueue {
    candidates: Vec<FlowOnlyCandidate>,
    heap: std::collections::BinaryHeap<FlowOnlyQueueItem>,
    order: usize,
}

impl FlowOnlyCandidateQueue {
    #[inline]
    fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }

    #[inline]
    fn push(
        &mut self,
        flow: f64,
        node_id: i64,
        child_idx: usize,
        exclusion: FlowOnlyExclusion,
    ) {
        let candidate_idx = self.candidates.len();
        let candidate_order = self.order;
        self.order += 1;
        self.candidates.push(FlowOnlyCandidate {
            flow,
            node_id,
            child_idx,
            exclusion,
        });
        self.heap.push(FlowOnlyQueueItem {
            flow,
            order: candidate_order,
            candidate_idx,
        });
    }
}

#[derive(Clone, Debug, Default)]
struct InputBitsetCache {
    words_per_col: usize,
    rows: usize,
    cols: usize,
    bits: Vec<u64>,
    row_true_offsets: Vec<usize>,
    row_true_cols: Vec<usize>,
}

impl InputBitsetCache {
    fn from_input(x: &InputBatch, words_per_col: usize) -> Self {
        let mut cache = Self::default();
        cache.reset_from_input(x, words_per_col);
        cache
    }

    fn reset_from_input(&mut self, x: &InputBatch, words_per_col: usize) {
        self.words_per_col = words_per_col;
        self.rows = x.rows();
        self.cols = x.cols();
        self.bits.resize(x.cols() * words_per_col, 0);
        self.bits.fill(0);
        self.row_true_offsets.clear();
        self.row_true_offsets.reserve(x.rows() + 1);
        self.row_true_cols.clear();

        let row_width = x.cols();
        let data_ptr = x.as_ptr();

        self.row_true_offsets.push(0);
        for row in 0..x.rows() {
            let word = row >> 6;
            let mask = 1u64 << (row & 63);
            // SAFETY: `row` is within the batch and `row_width` is the
            // contiguous input stride validated when the InputBatch was built.
            let row_ptr = unsafe { data_ptr.add(row * row_width) };
            for col in 0..row_width {
                // SAFETY: `col` is in 0..row_width.
                if unsafe { *row_ptr.add(col) } != 0 {
                    self.bits[col * words_per_col + word] |= mask;
                    self.row_true_cols.push(col);
                }
            }
            self.row_true_offsets.push(self.row_true_cols.len());
        }
    }

    #[inline(always)]
    fn col_bits(&self, col: usize) -> &[u64] {
        let base = col * self.words_per_col;
        &self.bits[base..(base + self.words_per_col)]
    }

    #[inline(always)]
    fn rows(&self) -> usize {
        self.rows
    }

    #[inline(always)]
    fn cols(&self) -> usize {
        self.cols
    }

    #[inline(always)]
    fn row_true_cols(&self, row: usize) -> &[usize] {
        let start = self.row_true_offsets[row];
        let end = self.row_true_offsets[row + 1];
        &self.row_true_cols[start..end]
    }

    #[inline(always)]
    fn avg_true_cols_per_row(&self) -> f64 {
        if self.rows == 0 {
            0.0
        } else {
            self.row_true_cols.len() as f64 / self.rows as f64
        }
    }
}

#[derive(Clone, Debug)]
struct FlowOnlyPendingBatch {
    node_slot_dense: Vec<usize>,
    child_slots: Vec<Vec<usize>>,
    flow_cache_bits: Vec<u64>,
    downflow_bits: Vec<u64>,
    input_bits: InputBitsetCache,
    flow_words_per_slot: usize,
    applied_edges: HashSet<(i64, usize)>,
}

struct MaterializedFlowOnlyStats {
    scope: Vec<i64>,
    mask_mi_matrix: Vec<Vec<i64>>,
    stats_count: f64,
    marginal_count: Vec<f64>,
    joint_count: Vec<Vec<f64>>,
}

impl FlowOnlyPendingBatch {
    #[inline]
    fn slot_for_node(&self, node_id: i64) -> Option<usize> {
        if node_id < 0 {
            return None;
        }
        self.node_slot_dense
            .get(node_id as usize)
            .copied()
            .filter(|slot| *slot != usize::MAX)
    }
}

#[inline]
fn count_intersection2(a: &[u64], b: &[u64]) -> usize {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x & y).count_ones() as usize)
        .sum()
}

#[inline]
fn count_intersection3(a: &[u64], b: &[u64], c: &[u64]) -> usize {
    a.iter()
        .zip(b.iter())
        .zip(c.iter())
        .map(|((x, y), z)| (x & y & z).count_ones() as usize)
        .sum()
}

#[inline]
fn count_flow_words(words: &[u64]) -> usize {
    words.iter().map(|word| word.count_ones() as usize).sum()
}

#[inline(always)]
fn lower_tri_len(n: usize) -> usize {
    n * (n + 1) / 2
}

#[inline(always)]
fn lower_tri_index(i: usize, j: usize) -> usize {
    if i >= j {
        i * (i + 1) / 2 + j
    } else {
        j * (j + 1) / 2 + i
    }
}

#[inline]
fn count_intersection_masked(a: &[u64], b: &[u64]) -> usize {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x & y).count_ones() as usize)
        .sum()
}

fn should_use_sparse_joint_kernel(
    edge_active_count: usize,
    scope_len: usize,
    words_per_slot: usize,
    input_bits: &InputBitsetCache,
) -> bool {
    if edge_active_count == 0 || scope_len < 4 || input_bits.cols() == 0 {
        return false;
    }

    let avg_scope_true =
        input_bits.avg_true_cols_per_row() * (scope_len as f64 / input_bits.cols() as f64);
    let sparse_pair_work =
        edge_active_count as f64 * avg_scope_true * (avg_scope_true + 1.0) * 0.5;
    let bitset_pair_work = lower_tri_len(scope_len) as f64 * words_per_slot as f64;

    sparse_pair_work * 3.0 < bitset_pair_work
}

fn joint_deltas_bitset_masked(
    edge_bits: &[u64],
    input_bits: &InputBitsetCache,
    scope_cols: &[usize],
    marginal_delta: &mut [usize],
    joint_tri_delta: &mut [usize],
    masked_cols: &mut Vec<u64>,
) {
    let scope_len = scope_cols.len();
    let words_per_col = edge_bits.len();
    marginal_delta.fill(0);
    joint_tri_delta.fill(0);
    masked_cols.resize(scope_len * words_per_col, 0);

    for (i, &col_i) in scope_cols.iter().enumerate() {
        let col_i_bits = input_bits.col_bits(col_i);
        let base = i * words_per_col;
        let mut count = 0usize;
        for word_idx in 0..words_per_col {
            let bits = edge_bits[word_idx] & col_i_bits[word_idx];
            masked_cols[base + word_idx] = bits;
            count += bits.count_ones() as usize;
        }
        marginal_delta[i] = count;
        joint_tri_delta[lower_tri_index(i, i)] = count;
    }

    for i in 0..scope_len {
        let i_base = i * words_per_col;
        let i_bits = &masked_cols[i_base..(i_base + words_per_col)];
        for j in (i + 1)..scope_len {
            let j_base = j * words_per_col;
            let j_bits = &masked_cols[j_base..(j_base + words_per_col)];
            joint_tri_delta[lower_tri_index(i, j)] = count_intersection_masked(i_bits, j_bits);
        }
    }
}

fn joint_deltas_sparse_rows(
    edge_bits: &[u64],
    input_bits: &InputBitsetCache,
    scope_index_by_col: &[usize],
    marginal_delta: &mut [usize],
    joint_tri_delta: &mut [usize],
    local_true_cols: &mut Vec<usize>,
) {
    marginal_delta.fill(0);
    joint_tri_delta.fill(0);

    for (word_idx, word) in edge_bits.iter().copied().enumerate() {
        let mut bits = word;
        while bits != 0 {
            let bit_idx = bits.trailing_zeros() as usize;
            let row = word_idx * 64 + bit_idx;
            bits &= bits - 1;
            if row >= input_bits.rows() {
                continue;
            }

            local_true_cols.clear();
            for &col in input_bits.row_true_cols(row) {
                let local_idx = scope_index_by_col
                    .get(col)
                    .copied()
                    .unwrap_or(usize::MAX);
                if local_idx != usize::MAX {
                    local_true_cols.push(local_idx);
                }
            }

            for &i in local_true_cols.iter() {
                marginal_delta[i] += 1;
            }
            for left in 0..local_true_cols.len() {
                let i = local_true_cols[left];
                for &j in local_true_cols.iter().skip(left) {
                    joint_tri_delta[lower_tri_index(i, j)] += 1;
                }
            }
        }
    }
}

fn joint_deltas_adaptive(
    edge_bits: &[u64],
    edge_active_count: usize,
    input_bits: &InputBitsetCache,
    scope_cols: &[usize],
    scope_index_by_col: &[usize],
    marginal_delta: &mut [usize],
    joint_tri_delta: &mut [usize],
    masked_cols: &mut Vec<u64>,
    local_true_cols: &mut Vec<usize>,
) {
    if should_use_sparse_joint_kernel(
        edge_active_count,
        scope_cols.len(),
        edge_bits.len(),
        input_bits,
    ) {
        joint_deltas_sparse_rows(
            edge_bits,
            input_bits,
            scope_index_by_col,
            marginal_delta,
            joint_tri_delta,
            local_true_cols,
        );
    } else {
        joint_deltas_bitset_masked(
            edge_bits,
            input_bits,
            scope_cols,
            marginal_delta,
            joint_tri_delta,
            masked_cols,
        );
    }
}

#[inline]
fn is_flow_only_selection(edge_selection: &str) -> bool {
    matches!(edge_selection, "flow_only" | "flow_only_strudel")
}

#[inline]
fn is_strudel_flow_only_selection(edge_selection: &str) -> bool {
    edge_selection == "flow_only_strudel"
}

impl RustCircuitCore {
    fn remember_flow_only_pending_batch(
        &mut self,
        plan: &TraversalPlanCache,
        flow_cache_bits: &[u64],
        downflow_bits: &[u64],
        flow_words_per_slot: usize,
        x: &InputBatch,
    ) {
        self.flow_only_pending_batches.push(FlowOnlyPendingBatch {
            node_slot_dense: plan.node_slot_dense.clone(),
            child_slots: plan.child_slots.clone(),
            flow_cache_bits: flow_cache_bits.to_vec(),
            downflow_bits: downflow_bits.to_vec(),
            input_bits: InputBitsetCache::from_input(x, flow_words_per_slot),
            flow_words_per_slot,
            applied_edges: HashSet::new(),
        });
    }

    fn increment_hot_path_from_flow_cache_bits(
        &mut self,
        plan: &TraversalPlanCache,
        flow_cache_bits: &[u64],
        downflow_bits: &[u64],
        flow_words_per_slot: usize,
        x: &InputBatch,
        record_metric_stats: bool,
    ) -> PyResult<()> {
        let input_bits = if record_metric_stats {
            Some(InputBitsetCache::from_input(x, flow_words_per_slot))
        } else {
            None
        };

        for node_slot in 0..plan.node_order.len() {
            let base = node_slot * flow_words_per_slot;
            let node_downflow = &downflow_bits[base..(base + flow_words_per_slot)];
            let num_active = count_flow_words(node_downflow);
            if num_active == 0 {
                continue;
            }

            if record_metric_stats && plan.node_is_sum[node_slot] {
                let node_id = plan.node_order[node_slot];
                self.ensure_sum_all_statistics_shape(node_id)?;

                let scope_cols = plan
                    .sum_scope_cols
                    .get(node_slot)
                    .ok_or_else(|| PyRuntimeError::new_err("Missing sum_scope_cols slot"))?;
                let scope_len = scope_cols.len();
                if scope_len > 0 {
                    self.update_sum_stats_from_flow_bits(
                        plan,
                        node_slot,
                        num_active,
                        node_downflow,
                        input_bits
                            .as_ref()
                            .ok_or_else(|| PyRuntimeError::new_err("Missing input bitset cache"))?,
                    )?;
                }
            }

            {
                let node = self.get_node_by_slot_mut(plan, node_slot)?;
                node.tot_flows += num_active as f64;
            }

            if plan.node_is_sum[node_slot] {
                let child_slots = plan.child_slots[node_slot].clone();
                let mut edge_bits = vec![0u64; flow_words_per_slot];
                let mut flow_deltas = vec![0.0; child_slots.len()];

                for (edge_idx, child_slot) in child_slots.iter().enumerate() {
                    let child_base = *child_slot * flow_words_per_slot;
                    let mut edge_active_count = 0usize;
                    for word_idx in 0..flow_words_per_slot {
                        let bits =
                            node_downflow[word_idx] & flow_cache_bits[child_base + word_idx];
                        edge_bits[word_idx] = bits;
                        edge_active_count += bits.count_ones() as usize;
                    }

                    if edge_active_count == 0 {
                        continue;
                    }

                    flow_deltas[edge_idx] = edge_active_count as f64;
                    if record_metric_stats {
                        self.update_sum_edge_stats_from_flow_bits(
                            plan,
                            node_slot,
                            edge_idx,
                            edge_active_count,
                            &edge_bits,
                            input_bits.as_ref().ok_or_else(|| {
                                PyRuntimeError::new_err("Missing input bitset cache")
                            })?,
                        )?;
                    }
                }

                {
                    let node = self.get_node_by_slot_mut(plan, node_slot)?;
                    if let NodeKind::Sum { flows, .. } = &mut node.kind {
                        let n = flows.len().min(flow_deltas.len());
                        for i in 0..n {
                            flows[i] += flow_deltas[i];
                        }
                    }
                }
                if record_metric_stats {
                    self.sync_sum_flows_from_edge_statistics(plan.node_order[node_slot])?;
                }

                #[cfg(debug_assertions)]
                {
                    let node = self.get_node_by_slot(plan, node_slot)?;
                    if let NodeKind::Sum { flows, .. } = &node.kind {
                        let sum_flows: f64 = flows.iter().sum();
                        if (node.tot_flows - sum_flows).abs() >= 1e-7 {
                            return Err(PyRuntimeError::new_err(format!(
                                "Sum flow invariant violated: node {} tot={} sum(flows)={}",
                                node.id, node.tot_flows, sum_flows
                            )));
                        }
                    }
                }
            }
        }

        Ok(())
    }

    fn update_sum_stats_from_flow_bits(
        &mut self,
        plan: &TraversalPlanCache,
        node_slot: usize,
        num_active: usize,
        row_bits: &[u64],
        input_bits: &InputBitsetCache,
    ) -> PyResult<()> {
        if num_active == 0 {
            return Ok(());
        }

        let scope_cols = plan
            .sum_scope_cols
            .get(node_slot)
            .ok_or_else(|| PyRuntimeError::new_err("Missing sum_scope_cols slot"))?;
        let scope_len = scope_cols.len();
        if scope_len == 0 {
            return Ok(());
        }
        let node_id = *plan
            .node_order
            .get(node_slot)
            .ok_or_else(|| PyRuntimeError::new_err("Missing node id slot"))?;
        self.ensure_sum_node_statistics_shape(node_id)?;
        let node = self.get_node_by_slot_mut(plan, node_slot)?;
        if let NodeKind::Sum {
            stats_count,
            marginal_count,
            joint_count,
            ..
        } = &mut node.kind
        {
            *stats_count += num_active as f64;
            for (i, &col_i) in scope_cols.iter().enumerate() {
                let col_i_bits = input_bits.col_bits(col_i);
                marginal_count[i] += count_intersection2(row_bits, col_i_bits) as f64;
            }

            for (i, &col_i) in scope_cols.iter().enumerate() {
                let col_i_bits = input_bits.col_bits(col_i);
                for (j, &col_j) in scope_cols.iter().enumerate().skip(i) {
                    let delta =
                        count_intersection3(row_bits, col_i_bits, input_bits.col_bits(col_j))
                            as f64;
                    joint_count[i][j] += delta;
                    if i != j {
                        joint_count[j][i] += delta;
                    }
                }
            }
        }

        Ok(())
    }

    fn update_sum_edge_stats_from_flow_bits(
        &mut self,
        plan: &TraversalPlanCache,
        node_slot: usize,
        edge_idx: usize,
        edge_num_active: usize,
        row_bits: &[u64],
        input_bits: &InputBitsetCache,
    ) -> PyResult<()> {
        // Paper Section 3.2, equations for a(i,j;D), m_u(i,j;D), and
        // J_{u,v}(i,j;D). Bit intersections are batched indicator sums.
        if edge_num_active == 0 {
            return Ok(());
        }

        let scope_cols = plan
            .sum_scope_cols
            .get(node_slot)
            .ok_or_else(|| PyRuntimeError::new_err("Missing sum_scope_cols slot"))?;
        let scope_len = scope_cols.len();
        if scope_len == 0 {
            return Ok(());
        }

        let node_id = *plan
            .node_order
            .get(node_slot)
            .ok_or_else(|| PyRuntimeError::new_err("Missing node id slot"))?;
        self.ensure_sum_edge_statistics_shape(node_id)?;

        let prior_probs = {
            let node = self.get_node_by_slot(plan, node_slot)?;
            if let NodeKind::Sum {
                edge_stats_count,
                edge_marginal_count,
                ..
            } = &node.kind
            {
                if edge_idx >= edge_stats_count.len() {
                    return Err(PyRuntimeError::new_err("edge stats index out of bounds"));
                }
                let prior_count = edge_stats_count[edge_idx];
                if prior_count > 0.0 {
                    edge_marginal_count[edge_idx]
                        .iter()
                        .map(|v| *v / prior_count)
                        .collect::<Vec<f64>>()
                } else {
                    vec![0.5; scope_len]
                }
            } else {
                return Err(PyTypeError::new_err("edge stats update expects sum node"));
            }
        };

        let node = self.get_node_by_slot_mut(plan, node_slot)?;
        if let NodeKind::Sum {
            edge_stats_count,
            edge_marginal_count,
            edge_joint_count,
            edge_var_error_sum,
            edge_var_error_count,
            ..
        } = &mut node.kind
        {
            if edge_idx >= edge_stats_count.len() {
                return Err(PyRuntimeError::new_err("edge stats index out of bounds"));
            }
            edge_var_error_count[edge_idx] += edge_num_active as f64;
            edge_stats_count[edge_idx] += edge_num_active as f64;

            for (i, &col_i) in scope_cols.iter().enumerate() {
                let col_i_bits = input_bits.col_bits(col_i);
                let marginal_delta = count_intersection2(row_bits, col_i_bits) as f64;
                edge_marginal_count[edge_idx][i] += marginal_delta;

                let p = prior_probs[i];
                let count0 = (edge_num_active as f64 - marginal_delta).max(0.0);
                edge_var_error_sum[edge_idx][i] +=
                    marginal_delta * (1.0 - p) * (1.0 - p) + count0 * p * p;
            }

            for (i, &col_i) in scope_cols.iter().enumerate() {
                let col_i_bits = input_bits.col_bits(col_i);
                for (j, &col_j) in scope_cols.iter().enumerate().skip(i) {
                    let delta =
                        count_intersection3(row_bits, col_i_bits, input_bits.col_bits(col_j))
                            as f64;
                    edge_joint_count[edge_idx][i][j] += delta;
                    if i != j {
                        edge_joint_count[edge_idx][j][i] += delta;
                    }
                }
            }
        }

        Ok(())
    }

    fn update_weights_no_mi(&mut self) -> PyResult<()> {
        if self.weight_pseudocount > 0.0 {
            return self.update_weights(
                self.root,
                &mut HashSet::new(),
                &BTreeSet::new(),
                &ConditionMask::default(),
                false,
                "flow_only",
                None,
            );
        }

        let plan = self.get_traversal_plan_cached()?;
        let condition_cache = self.get_condition_cache_slots_cached(plan.as_ref())?;
        let sum_slots = plan.sum_slots.clone();

        for slot in sum_slots {
            let node_id = plan.node_order[slot];
            if self.flow_only_pending_batches.is_empty() {
                self.sync_sum_flows_from_edge_statistics(node_id)?;
            }
            self.refresh_sum_weights_from_flows(
                node_id,
                None,
                Some(&condition_cache[slot]),
            )?;
        }

        Ok(())
    }

    fn update_weights(
        &mut self,
        node_id: i64,
        visited: &mut HashSet<i64>,
        conditioned_on: &BTreeSet<i64>,
        conditioned_on_valued: &ConditionMask,
        compute_mi: bool,
        edge_selection: &str,
        mut flow_only_queue: Option<&mut FlowOnlyCandidateQueue>,
    ) -> PyResult<()> {
        if visited.contains(&node_id) {
            return Ok(());
        }
        visited.insert(node_id);

        let is_product = self.get_node(node_id)?.is_product();
        let is_sum = self.get_node(node_id)?.is_sum();

        if is_product {
            let mut next_conditioned_on = conditioned_on.clone();
            let mut next_conditioned_on_valued = conditioned_on_valued.clone();
            if let NodeKind::Product {
                conditioned_on,
                conditioned_on_valued,
                ..
            } = &self.get_node(node_id)?.kind {
                for v in conditioned_on {
                    next_conditioned_on.insert(*v);
                }
                next_conditioned_on_valued.extend_from(&ConditionMask::from(
                    conditioned_on_valued,
                ));
            }
            let children = self.get_node(node_id)?.children.clone();
            for child in children {
                self.update_weights(
                    child,
                    visited,
                    &next_conditioned_on,
                    &next_conditioned_on_valued,
                    compute_mi,
                    edge_selection,
                    flow_only_queue.as_deref_mut(),
                )?;
            }
        } else if is_sum {
            if self.flow_only_pending_batches.is_empty() {
                self.sync_sum_flows_from_edge_statistics(node_id)?;
            }
            let node_scope_vec = self.get_node(node_id)?.scope.clone();
            let vars_available_to_split: Option<BTreeSet<i64>> =
                if compute_mi && self.capability_constraints {
                    let scope: BTreeSet<i64> = node_scope_vec.iter().copied().collect();
                    Some(scope.difference(conditioned_on).copied().collect())
                } else {
                    None
                };
            let conditioned_excluded_local = if compute_mi && !self.capability_constraints {
                Some(
                    node_scope_vec
                        .iter()
                        .map(|var| conditioned_on.contains(var))
                        .collect::<Vec<_>>(),
                )
            } else {
                None
            };

            let children = self.get_node(node_id)?.children.clone();
            let sum_is_splittable = self.is_sum_splittable(node_id)?;
            if compute_mi && sum_is_splittable {
                self.ensure_sum_edge_statistics_shape(node_id)?;
            }
            self.refresh_sum_weights_from_flows(
                node_id,
                None,
                Some(conditioned_on_valued),
            )?;

            for (i, child_id) in children.iter().enumerate() {
                let node_flow = {
                    let node = self.get_node(node_id)?;
                    if let NodeKind::Sum { flows, .. } = &node.kind {
                        *flows.get(i).ok_or_else(|| {
                            PyRuntimeError::new_err("Sum flow index out of bounds")
                        })?
                    } else {
                        0.0
                    }
                };

                if compute_mi && is_flow_only_selection(edge_selection) {
                    let child_is_literal = self.get_node(*child_id)?.is_literal();
                    if !child_is_literal && sum_is_splittable {
                        if !self.capability_constraints {
                            let mut excluded_local =
                                conditioned_excluded_local.clone().unwrap_or_default();
                            if let NodeKind::Product { conditioned_on, .. } =
                                &self.get_node(*child_id)?.kind
                            {
                                for var in conditioned_on {
                                    if let Some(local_idx) = node_scope_vec
                                        .iter()
                                        .position(|scope_var| scope_var == var)
                                    {
                                        excluded_local[local_idx] = true;
                                    }
                                }
                            }
                            let child_children = self.get_node(*child_id)?.children.clone();
                            for gc in child_children {
                                let gcn = self.get_node(gc)?;
                                if gcn.is_conditional() {
                                    if let Some(v) = gcn.scope.first() {
                                        if let Some(local_idx) =
                                            node_scope_vec.iter().position(|scope_var| scope_var == v)
                                        {
                                            excluded_local[local_idx] = true;
                                        }
                                    }
                                }
                            }

                            if excluded_local.iter().any(|excluded| !*excluded) {
                                if let Some(queue) = flow_only_queue.as_deref_mut() {
                                    queue.push(
                                        node_flow,
                                        node_id,
                                        i,
                                        FlowOnlyExclusion::Local(excluded_local),
                                    );
                                }
                            }
                        } else {
                            let mut vars_available_to_split_for_child = vars_available_to_split
                                .as_ref()
                                .cloned()
                                .unwrap_or_default();

                            if let NodeKind::Product { conditioned_on, .. } =
                                &self.get_node(*child_id)?.kind
                            {
                                for var in conditioned_on {
                                    vars_available_to_split_for_child.remove(var);
                                }
                            }

                            let child_children = self.get_node(*child_id)?.children.clone();
                            for gc in child_children {
                                let gcn = self.get_node(gc)?;
                                if gcn.is_conditional() {
                                    if let Some(v) = gcn.scope.first() {
                                        vars_available_to_split_for_child.remove(v);
                                    }
                                }
                            }

                            let vars_available_to_split_for_child =
                                self.splittable_variables_filter(&vars_available_to_split_for_child)?;

                            if !vars_available_to_split_for_child.is_empty() {
                                let excluded_vars: BTreeSet<i64> = node_scope_vec
                                    .iter()
                                    .copied()
                                    .filter(|s| !vars_available_to_split_for_child.contains(s))
                                    .collect();
                                if let Some(queue) = flow_only_queue.as_deref_mut() {
                                    queue.push(
                                        node_flow,
                                        node_id,
                                        i,
                                        FlowOnlyExclusion::Vars(excluded_vars),
                                    );
                                }
                            }
                        }
                    }
                } else if compute_mi {
                    let child_is_literal = self.get_node(*child_id)?.is_literal();
                    if !child_is_literal && sum_is_splittable && !self.capability_constraints {
                        let mut excluded_local =
                            conditioned_excluded_local.clone().unwrap_or_default();
                        if let NodeKind::Product { conditioned_on, .. } =
                            &self.get_node(*child_id)?.kind
                        {
                            for var in conditioned_on {
                                if let Some(local_idx) = node_scope_vec
                                    .iter()
                                    .position(|scope_var| scope_var == var)
                                {
                                    excluded_local[local_idx] = true;
                                }
                            }
                        }
                        let child_children = self.get_node(*child_id)?.children.clone();
                        for gc in child_children {
                            let gcn = self.get_node(gc)?;
                            if gcn.is_conditional() {
                                if let Some(v) = gcn.scope.first() {
                                    if let Some(local_idx) =
                                        node_scope_vec.iter().position(|scope_var| scope_var == v)
                                    {
                                        excluded_local[local_idx] = true;
                                    }
                                }
                            }
                        }

                        if excluded_local.iter().any(|excluded| !*excluded) {
                            let (var_to_split, mi_val) = if edge_selection
                                == "flow_and_gini_impurity_gain"
                            {
                                self.find_variable_with_max_gini_impurity_gain_for_edge_excluded_local(
                                    node_id,
                                    i,
                                    &excluded_local,
                                    true,
                                )?
                            } else {
                                self.find_variable_with_max_mi_for_edge_excluded_local(
                                    node_id,
                                    i,
                                    &excluded_local,
                                    true,
                                )?
                            };

                            if var_to_split != -1 {
                                let candidate_score = match edge_selection {
                                    "flow_only" => node_flow,
                                    "flow_and_mi" | "flow_and_gini_impurity_gain" => {
                                        node_flow * mi_val
                                    }
                                    other => {
                                        return Err(PyValueError::new_err(format!(
                                            "Invalid edge selection method: {other}. Choose 'flow_only', 'flow_and_mi', or 'flow_and_gini_impurity_gain'."
                                        )));
                                    }
                                };
                                let update_max_flow = self
                                    .max_flow
                                    .as_ref()
                                    .map(|m| {
                                        let current_score = match edge_selection {
                                            "flow_only" => m.flow,
                                            "flow_and_mi" | "flow_and_gini_impurity_gain" => {
                                                m.flow * m.mi_val
                                            }
                                            _ => f64::NEG_INFINITY,
                                        };
                                        candidate_score > current_score
                                    })
                                    .unwrap_or(true);

                                if update_max_flow {
                                    self.max_flow = Some(MaxFlow {
                                        flow: node_flow,
                                        node_id,
                                        child_idx: i,
                                        var_to_split,
                                        mi_val,
                                    });
                                }
                            }
                        }
                    } else {
                        let mut vars_available_to_split_for_child = vars_available_to_split
                            .as_ref()
                            .cloned()
                            .unwrap_or_default();

                        if let NodeKind::Product { conditioned_on, .. } =
                            &self.get_node(*child_id)?.kind
                        {
                            for var in conditioned_on {
                                vars_available_to_split_for_child.remove(var);
                            }
                        }

                        let child_children = self.get_node(*child_id)?.children.clone();
                        for gc in child_children {
                            let gcn = self.get_node(gc)?;
                            if gcn.is_conditional() {
                                if let Some(v) = gcn.scope.first() {
                                    vars_available_to_split_for_child.remove(v);
                                }
                            }
                        }

                        let vars_available_to_split_for_child =
                            self.splittable_variables_filter(&vars_available_to_split_for_child)?;

                        if !child_is_literal
                            && sum_is_splittable
                            && !vars_available_to_split_for_child.is_empty()
                        {
                            let excluded_vars: BTreeSet<i64> = node_scope_vec
                                .iter()
                                .copied()
                                .filter(|s| !vars_available_to_split_for_child.contains(s))
                                .collect();

                            let (var_to_split, mi_val) = if edge_selection
                                == "flow_and_gini_impurity_gain"
                            {
                                self.find_variable_with_max_gini_impurity_gain_for_edge(
                                    node_id,
                                    i,
                                    &excluded_vars,
                                    true,
                                )?
                            } else {
                                self.find_variable_with_max_mi_for_edge(
                                    node_id,
                                    i,
                                    &excluded_vars,
                                    true,
                                )?
                            };

                            if var_to_split != -1 {
                                let candidate_score = match edge_selection {
                                    "flow_only" => node_flow,
                                    "flow_and_mi" | "flow_and_gini_impurity_gain" => {
                                        node_flow * mi_val
                                    }
                                    other => {
                                        return Err(PyValueError::new_err(format!(
                                            "Invalid edge selection method: {other}. Choose 'flow_only', 'flow_and_mi', or 'flow_and_gini_impurity_gain'."
                                        )));
                                    }
                                };
                                let update_max_flow = self
                                    .max_flow
                                    .as_ref()
                                    .map(|m| {
                                        let current_score = match edge_selection {
                                            "flow_only" => m.flow,
                                            "flow_and_mi" | "flow_and_gini_impurity_gain" => {
                                                m.flow * m.mi_val
                                            }
                                            _ => f64::NEG_INFINITY,
                                        };
                                        candidate_score > current_score
                                    })
                                    .unwrap_or(true);

                                if update_max_flow {
                                    self.max_flow = Some(MaxFlow {
                                        flow: node_flow,
                                        node_id,
                                        child_idx: i,
                                        var_to_split,
                                        mi_val,
                                    });
                                }
                            }
                        }
                    }
                }

                self.update_weights(
                    *child_id,
                    visited,
                    conditioned_on,
                    conditioned_on_valued,
                    compute_mi,
                    edge_selection,
                    flow_only_queue.as_deref_mut(),
                )?;
            }

            #[cfg(debug_assertions)]
            {
                let node = self.get_node(node_id)?;
                if let NodeKind::Sum { flows, .. } = &node.kind {
                    let sum_flows: f64 = flows.iter().sum();
                    if (node.tot_flows - sum_flows).abs() >= 1e-7 {
                        return Err(PyRuntimeError::new_err(
                            "Sum invariant violated after update_weights",
                        ));
                    }
                }
            }
        }

        Ok(())
    }

    fn select_edge_metric_fallback_split(
        &mut self,
        edge_selection: &str,
        use_child_scope_mask: bool,
    ) -> PyResult<Option<MaxFlow>> {
        let mut visited = HashSet::new();
        let mut best: Option<MaxFlow> = None;
        let mut best_score = f64::NEG_INFINITY;
        self.select_edge_metric_fallback_split_helper(
            self.root,
            &mut visited,
            &BTreeSet::new(),
            edge_selection,
            use_child_scope_mask,
            FallbackMetric::Selected,
            &mut best,
            &mut best_score,
        )?;
        Ok(best)
    }

    fn select_edge_variance_fallback_split(
        &mut self,
        edge_selection: &str,
    ) -> PyResult<Option<MaxFlow>> {
        let mut visited = HashSet::new();
        let mut best: Option<MaxFlow> = None;
        let mut best_score = f64::NEG_INFINITY;
        self.select_edge_metric_fallback_split_helper(
            self.root,
            &mut visited,
            &BTreeSet::new(),
            edge_selection,
            false,
            FallbackMetric::Variance,
            &mut best,
            &mut best_score,
        )?;
        Ok(best)
    }

    fn select_flow_only_best_split_from_bits(
        &mut self,
        plan: &TraversalPlanCache,
        use_child_scope_mask: bool,
        queue: &mut FlowOnlyCandidateQueue,
    ) -> PyResult<Option<MaxFlow>> {
        // Paper Algorithm 1, line 4, and Section 3.3: visit candidate edges in
        // descending aggregate flow and accept the first edge with a valid
        // maximum-MI conditioning variable.
        if queue.is_empty() {
            let mut visited = HashSet::new();
            self.collect_flow_only_candidates(
                self.root,
                &mut visited,
                &BTreeSet::new(),
                queue,
            )?;
        }

        while let Some(item) = queue.heap.pop() {
            let candidate = queue.candidates.get(item.candidate_idx).ok_or_else(|| {
                PyRuntimeError::new_err("flow_only candidate index out of bounds")
            })?;
            let node_slot = plan.slot_for_node(candidate.node_id).ok_or_else(|| {
                PyRuntimeError::new_err("flow_only candidate node missing from traversal plan")
            })?;
            let (var_to_split, metric) = self.materialize_flow_only_candidate_stats(
                plan,
                node_slot,
                candidate,
                use_child_scope_mask,
            )?;

            if var_to_split != -1 {
                return Ok(Some(MaxFlow {
                    flow: candidate.flow,
                    node_id: candidate.node_id,
                    child_idx: candidate.child_idx,
                    var_to_split,
                    mi_val: metric,
                }));
            }
        }

        Ok(None)
    }

    fn select_strudel_flow_only_best_split_from_bits(
        &mut self,
        plan: &TraversalPlanCache,
        flow_cache_bits: &[u64],
        downflow_bits: &[u64],
        flow_words_per_slot: usize,
        x: &InputBatch,
        use_child_scope_mask: bool,
        queue: &mut FlowOnlyCandidateQueue,
    ) -> PyResult<Option<MaxFlow>> {
        if queue.is_empty() {
            let mut visited = HashSet::new();
            self.collect_flow_only_candidates(
                self.root,
                &mut visited,
                &BTreeSet::new(),
                queue,
            )?;
        }
        let input_bits = InputBitsetCache::from_input(x, flow_words_per_slot);

        while let Some(item) = queue.heap.pop() {
            let candidate = queue.candidates.get(item.candidate_idx).ok_or_else(|| {
                PyRuntimeError::new_err("flow_only candidate index out of bounds")
            })?;
            let node_slot = plan.slot_for_node(candidate.node_id).ok_or_else(|| {
                PyRuntimeError::new_err("flow_only candidate node missing from traversal plan")
            })?;
            let child_id = {
                let node = self.get_node(candidate.node_id)?;
                *node.children.get(candidate.child_idx).ok_or_else(|| {
                    PyRuntimeError::new_err("flow_only candidate child index out of bounds")
                })?
            };
            let child_slot = plan.slot_for_node(child_id).ok_or_else(|| {
                PyRuntimeError::new_err("flow_only candidate child missing from traversal plan")
            })?;

            let node_base = node_slot * flow_words_per_slot;
            let child_base = child_slot * flow_words_per_slot;
            let mut edge_bits = vec![0u64; flow_words_per_slot];
            let mut edge_active_count = 0usize;
            for word_idx in 0..flow_words_per_slot {
                let bits =
                    downflow_bits[node_base + word_idx] & flow_cache_bits[child_base + word_idx];
                edge_bits[word_idx] = bits;
                edge_active_count += bits.count_ones() as usize;
            }
            if edge_active_count == 0 {
                continue;
            }

            let (var_to_split, metric) = self.find_strudel_batch_variable_for_edge_bits(
                plan,
                node_slot,
                candidate,
                edge_active_count,
                &edge_bits,
                &input_bits,
                use_child_scope_mask,
            )?;
            if var_to_split != -1 {
                return Ok(Some(MaxFlow {
                    flow: candidate.flow,
                    node_id: candidate.node_id,
                    child_idx: candidate.child_idx,
                    var_to_split,
                    mi_val: metric,
                }));
            }
        }

        Ok(None)
    }

    fn find_strudel_batch_variable_for_edge_bits(
        &mut self,
        plan: &TraversalPlanCache,
        node_slot: usize,
        candidate: &FlowOnlyCandidate,
        edge_active_count: usize,
        edge_bits: &[u64],
        input_bits: &InputBitsetCache,
        use_child_scope_mask: bool,
    ) -> PyResult<(i64, f64)> {
        if edge_active_count == 0 {
            return Ok((-1, 0.0));
        }

        self.ensure_sum_mask_mi_matrix_shape(candidate.node_id)?;
        let (scope, mask_mi_matrix) = {
            let node = self.get_node(candidate.node_id)?;
            if let NodeKind::Sum { mask_mi_matrix, .. } = &node.kind {
                (node.scope.clone(), mask_mi_matrix.clone())
            } else {
                return Ok((-1, 0.0));
            }
        };
        let scope_cols = plan
            .sum_scope_cols
            .get(node_slot)
            .ok_or_else(|| PyRuntimeError::new_err("Missing sum_scope_cols slot"))?;
        let scope_len = scope_cols.len();
        if scope_len < 2 {
            return Ok((-1, 0.0));
        }

        let mut excluded_local = match &candidate.exclusion {
            FlowOnlyExclusion::Local(local) => local.clone(),
            FlowOnlyExclusion::Vars(excluded_vars) => {
                let mut local = vec![false; scope_len];
                for global_var in excluded_vars {
                    if let Some(idx) = scope.iter().position(|s| s == global_var) {
                        local[idx] = true;
                    }
                }
                local
            }
        };
        if excluded_local.len() < scope_len {
            excluded_local.resize(scope_len, false);
        }

        let mut marginal_count = vec![0.0; scope_len];
        let mut joint_count = vec![vec![0.0; scope_len]; scope_len];
        for (i, &col_i) in scope_cols.iter().enumerate() {
            let col_i_bits = input_bits.col_bits(col_i);
            marginal_count[i] = count_intersection2(edge_bits, col_i_bits) as f64;
            for (j, &col_j) in scope_cols.iter().enumerate().skip(i) {
                let delta =
                    count_intersection3(edge_bits, col_i_bits, input_bits.col_bits(col_j)) as f64;
                joint_count[i][j] = delta;
                if i != j {
                    joint_count[j][i] = delta;
                }
            }
        }

        Self::find_variable_with_max_mi_from_counts_excluded_local(
            &scope,
            edge_active_count as f64,
            &marginal_count,
            &joint_count,
            &mask_mi_matrix,
            &excluded_local[..scope_len],
            use_child_scope_mask,
        )
    }

    fn materialize_flow_only_edge_stats(
        &mut self,
        plan: &TraversalPlanCache,
        node_slot: usize,
        node_id: i64,
        child_idx: usize,
    ) -> PyResult<Option<MaterializedFlowOnlyStats>> {
        self.ensure_sum_edge_statistics_shape(node_id)?;
        self.ensure_sum_node_statistics_shape(node_id)?;
        self.ensure_sum_mask_mi_matrix_shape(node_id)?;
        let (
            scope,
            mask_mi_matrix,
            prior_stats_count,
            prior_marginal_count,
            prior_joint_count,
        ) = {
            let node = self.get_node(node_id)?;
            if let NodeKind::Sum {
                edge_stats_count,
                edge_marginal_count,
                edge_joint_count,
                mask_mi_matrix,
                ..
            } = &node.kind
            {
                if child_idx >= edge_stats_count.len() {
                    return Err(PyRuntimeError::new_err(
                        "flow_only candidate edge stats index out of bounds",
                    ));
                }
                (
                    node.scope.clone(),
                    mask_mi_matrix.clone(),
                    edge_stats_count[child_idx],
                    edge_marginal_count[child_idx].clone(),
                    edge_joint_count[child_idx].clone(),
                )
            } else {
                return Ok(None);
            }
        };
        let scope_cols = plan
            .sum_scope_cols
            .get(node_slot)
            .ok_or_else(|| PyRuntimeError::new_err("Missing sum_scope_cols slot"))?;
        let scope_len = scope_cols.len();
        if scope_len == 0 {
            return Ok(Some(MaterializedFlowOnlyStats {
                scope,
                mask_mi_matrix,
                stats_count: prior_stats_count,
                marginal_count: prior_marginal_count,
                joint_count: prior_joint_count,
            }));
        }

        let child_id = {
            let node = self.get_node(node_id)?;
            *node.children.get(child_idx).ok_or_else(|| {
                PyRuntimeError::new_err("flow_only candidate child index out of bounds")
            })?
        };

        let mut combined_stats_count = prior_stats_count;
        let mut combined_marginal = prior_marginal_count.clone();
        if combined_marginal.len() < scope_len {
            combined_marginal.resize(scope_len, 0.0);
        }
        let mut combined_joint = prior_joint_count.clone();
        if combined_joint.len() < scope_len {
            combined_joint.resize_with(scope_len, || vec![0.0; scope_len]);
        }
        for row in combined_joint.iter_mut() {
            if row.len() < scope_len {
                row.resize(scope_len, 0.0);
            }
        }

        let mut total_var_error_delta = vec![0.0; scope_len];
        let mut total_edge_active_count = 0usize;
        let use_legacy_joint_scalar = scope_len <= 1
            || std::env::var("RUPCCL_LEGACY_JOINT_SCALAR")
            .ok()
            .as_deref()
                == Some("1");
        let mut scope_index_by_col = Vec::new();
        if !use_legacy_joint_scalar && !self.flow_only_pending_batches.is_empty() {
            let map_len = self
                .flow_only_pending_batches
                .iter()
                .map(|batch| batch.input_bits.cols())
                .max()
                .unwrap_or(0);
            scope_index_by_col = vec![usize::MAX; map_len];
            for (local_idx, &col) in scope_cols.iter().enumerate() {
                if col >= scope_index_by_col.len() {
                    return Err(PyRuntimeError::new_err(
                        "flow_only edge materialization scope column out of input bounds",
                    ));
                }
                scope_index_by_col[col] = local_idx;
            }
        }
        let joint_tri_len = lower_tri_len(scope_len);
        let mut marginal_delta_counts = vec![0usize; scope_len];
        let mut joint_tri_delta = vec![0usize; joint_tri_len];
        let mut masked_cols = Vec::new();
        let mut local_true_cols = Vec::new();

        for batch in self.flow_only_pending_batches.iter_mut() {
            if batch.applied_edges.contains(&(node_id, child_idx)) {
                continue;
            }

            let Some(batch_node_slot) = batch.slot_for_node(node_id) else {
                continue;
            };
            let Some(batch_child_slot) = batch.slot_for_node(child_id) else {
                continue;
            };
            if batch
                .child_slots
                .get(batch_node_slot)
                .and_then(|slots| slots.get(child_idx))
                .copied()
                != Some(batch_child_slot)
            {
                continue;
            }

            let node_base = batch_node_slot * batch.flow_words_per_slot;
            let child_base = batch_child_slot * batch.flow_words_per_slot;
            let mut edge_bits = vec![0u64; batch.flow_words_per_slot];
            let mut edge_active_count = 0usize;
            for word_idx in 0..batch.flow_words_per_slot {
                let bits = batch.downflow_bits[node_base + word_idx]
                    & batch.flow_cache_bits[child_base + word_idx];
                edge_bits[word_idx] = bits;
                edge_active_count += bits.count_ones() as usize;
            }

            batch.applied_edges.insert((node_id, child_idx));

            if edge_active_count == 0 {
                continue;
            }

            let prior_probs = if combined_stats_count > 0.0 {
                combined_marginal
                    .iter()
                    .map(|v| *v / combined_stats_count)
                    .collect::<Vec<f64>>()
            } else {
                vec![0.5; scope_len]
            };

            combined_stats_count += edge_active_count as f64;
            total_edge_active_count += edge_active_count;

            if use_legacy_joint_scalar {
                for (i, &col_i) in scope_cols.iter().enumerate() {
                    let col_i_bits = batch.input_bits.col_bits(col_i);
                    let marginal_delta = count_intersection2(&edge_bits, col_i_bits) as f64;
                    combined_marginal[i] += marginal_delta;

                    let p = prior_probs.get(i).copied().unwrap_or(0.5);
                    let count0 = (edge_active_count as f64 - marginal_delta).max(0.0);
                    total_var_error_delta[i] +=
                        marginal_delta * (1.0 - p) * (1.0 - p) + count0 * p * p;
                }

                for (i, &col_i) in scope_cols.iter().enumerate() {
                    let col_i_bits = batch.input_bits.col_bits(col_i);
                    for (j, &col_j) in scope_cols.iter().enumerate().skip(i) {
                        let delta = count_intersection3(
                            &edge_bits,
                            col_i_bits,
                            batch.input_bits.col_bits(col_j),
                        ) as f64;
                        combined_joint[i][j] += delta;
                        if i != j {
                            combined_joint[j][i] += delta;
                        }
                    }
                }
            } else {
                joint_deltas_adaptive(
                    &edge_bits,
                    edge_active_count,
                    &batch.input_bits,
                    scope_cols,
                    &scope_index_by_col,
                    &mut marginal_delta_counts,
                    &mut joint_tri_delta,
                    &mut masked_cols,
                    &mut local_true_cols,
                );

                for i in 0..scope_len {
                    let marginal_delta = marginal_delta_counts[i] as f64;
                    combined_marginal[i] += marginal_delta;

                    let p = prior_probs.get(i).copied().unwrap_or(0.5);
                    let count0 = (edge_active_count as f64 - marginal_delta).max(0.0);
                    total_var_error_delta[i] +=
                        marginal_delta * (1.0 - p) * (1.0 - p) + count0 * p * p;
                }

                for i in 0..scope_len {
                    for j in i..scope_len {
                        let delta = joint_tri_delta[lower_tri_index(i, j)] as f64;
                        combined_joint[i][j] += delta;
                        if i != j {
                            combined_joint[j][i] += delta;
                        }
                    }
                }
            }
        }

        {
            let node = self.get_node_mut(node_id)?;
            if let NodeKind::Sum {
                edge_stats_count,
                stats_count,
                marginal_count,
                joint_count,
                edge_marginal_count,
                edge_joint_count,
                edge_var_error_sum,
                edge_var_error_count,
                ..
            } = &mut node.kind
            {
                if child_idx >= edge_stats_count.len() {
                    return Err(PyRuntimeError::new_err(
                        "flow_only candidate edge stats index out of bounds",
                    ));
                }

                edge_stats_count[child_idx] = combined_stats_count;
                *stats_count += combined_stats_count - prior_stats_count;
                edge_var_error_count[child_idx] += total_edge_active_count as f64;
                for i in 0..scope_len {
                    marginal_count[i] += combined_marginal[i]
                        - prior_marginal_count.get(i).copied().unwrap_or(0.0);
                    edge_marginal_count[child_idx][i] = combined_marginal[i];
                    edge_var_error_sum[child_idx][i] += total_var_error_delta[i];
                    for j in 0..scope_len {
                        let prior_joint = prior_joint_count
                            .get(i)
                            .and_then(|row| row.get(j))
                            .copied()
                            .unwrap_or(0.0);
                        joint_count[i][j] += combined_joint[i][j] - prior_joint;
                        edge_joint_count[child_idx][i][j] = combined_joint[i][j];
                    }
                }
            } else {
                return Ok(None);
            }
        }

        Ok(Some(MaterializedFlowOnlyStats {
            scope,
            mask_mi_matrix,
            stats_count: combined_stats_count,
            marginal_count: combined_marginal,
            joint_count: combined_joint,
        }))
    }

    fn materialize_flow_only_edge_stats_with_plan(
        &mut self,
        plan: &TraversalPlanCache,
        node_id: i64,
        child_idx: usize,
    ) -> PyResult<()> {
        if self.flow_only_pending_batches.is_empty() {
            return Ok(());
        }
        let Some(node_slot) = plan.slot_for_node(node_id) else {
            return Ok(());
        };
        let _ = self.materialize_flow_only_edge_stats(plan, node_slot, node_id, child_idx)?;
        Ok(())
    }

    fn materialize_flow_only_sum_edges_with_plan(
        &mut self,
        plan: &TraversalPlanCache,
        node_id: i64,
    ) -> PyResult<()> {
        if self.flow_only_pending_batches.is_empty() {
            return Ok(());
        }
        if !self.get_node(node_id)?.is_sum() {
            return Ok(());
        }
        let child_count = self.get_node(node_id)?.children.len();
        for child_idx in 0..child_count {
            self.materialize_flow_only_edge_stats_with_plan(plan, node_id, child_idx)?;
        }
        Ok(())
    }

    fn materialize_flow_only_candidate_stats(
        &mut self,
        plan: &TraversalPlanCache,
        node_slot: usize,
        candidate: &FlowOnlyCandidate,
        use_child_scope_mask: bool,
    ) -> PyResult<(i64, f64)> {
        let Some(stats) = self.materialize_flow_only_edge_stats(
            plan,
            node_slot,
            candidate.node_id,
            candidate.child_idx,
        )?
        else {
            return Ok((-1, 0.0));
        };
        let scope_len = stats.scope.len();
        if scope_len < 2 {
            return Ok((-1, 0.0));
        }

        let mut excluded_local = match &candidate.exclusion {
            FlowOnlyExclusion::Local(local) => local.clone(),
            FlowOnlyExclusion::Vars(excluded_vars) => {
                let mut local = vec![false; scope_len];
                for global_var in excluded_vars {
                    if let Some(idx) = stats.scope.iter().position(|s| s == global_var) {
                        local[idx] = true;
                    }
                }
                local
            }
        };
        if excluded_local.len() < scope_len {
            excluded_local.resize(scope_len, false);
        }

        Self::find_variable_with_max_mi_from_counts_excluded_local(
            &stats.scope,
            stats.stats_count,
            &stats.marginal_count,
            &stats.joint_count,
            &stats.mask_mi_matrix,
            &excluded_local[..scope_len],
            use_child_scope_mask,
        )
    }

    fn materialize_all_flow_only_pending_batches(&mut self) -> PyResult<()> {
        if self.flow_only_pending_batches.is_empty() {
            return Ok(());
        }
        if std::env::var("RUPCCL_INPLACE_FLOW_ONLY_FULL_FLUSH")
            .ok()
            .as_deref()
            != Some("1")
        {
            return self.materialize_all_flow_only_pending_batches_generic();
        }

        let plan = self.get_traversal_plan_cached()?;
        for node_slot in 0..plan.node_order.len() {
            if !plan.node_is_sum[node_slot] {
                continue;
            }
            let node_id = plan.node_order[node_slot];
            self.ensure_sum_edge_statistics_shape(node_id)?;
            self.ensure_sum_mask_mi_matrix_shape(node_id)?;

            let scope_cols = plan
                .sum_scope_cols
                .get(node_slot)
                .ok_or_else(|| PyRuntimeError::new_err("Missing sum_scope_cols slot"))?;
            let scope_len = scope_cols.len();
            let child_ids = self.get_node(node_id)?.children.clone();
            let child_count = child_ids.len();
            if scope_len == 0 {
                self.sync_sum_flows_from_edge_statistics(node_id)?;
                continue;
            }
            let map_len = self
                .flow_only_pending_batches
                .iter()
                .map(|batch| batch.input_bits.cols())
                .max()
                .unwrap_or(0);
            let mut scope_index_by_col = vec![usize::MAX; map_len];
            for (local_idx, &col) in scope_cols.iter().enumerate() {
                if col >= scope_index_by_col.len() {
                    return Err(PyRuntimeError::new_err(
                        "flow_only full flush scope column out of input bounds",
                    ));
                }
                scope_index_by_col[col] = local_idx;
            }
            let joint_tri_len = lower_tri_len(scope_len);
            for child_idx in 0..child_count {
                let child_id = child_ids[child_idx];
                let mut edge_bits = Vec::new();
                let mut marginal_delta = vec![0usize; scope_len];
                let mut joint_tri_delta = vec![0usize; joint_tri_len];
                let mut masked_cols = Vec::new();
                let mut local_true_cols = Vec::new();
                let mut total_var_error_delta = vec![0.0; scope_len];
                let mut total_edge_active_count = 0usize;
                let pending_batches = &self.flow_only_pending_batches;
                let node_index = *plan.node_indices.get(node_slot).ok_or_else(|| {
                    PyRuntimeError::new_err("Missing node index in traversal plan")
                })?;
                let node = self
                    .nodes
                    .get_index_mut(node_index)
                    .map(|(_, node)| node)
                    .ok_or_else(|| PyRuntimeError::new_err("Traversal plan node index out of bounds"))?;
                let NodeKind::Sum {
                    edge_stats_count,
                    edge_marginal_count,
                    edge_joint_count,
                    edge_var_error_sum,
                    edge_var_error_count,
                    ..
                } = &mut node.kind
                else {
                    continue;
                };
                if child_idx >= edge_stats_count.len() {
                    return Err(PyRuntimeError::new_err(
                        "flow_only full flush edge stats index out of bounds",
                    ));
                }
                for batch in pending_batches.iter() {
                    if batch.applied_edges.contains(&(node_id, child_idx)) {
                        continue;
                    }

                    let Some(batch_node_slot) = batch.slot_for_node(node_id) else {
                        continue;
                    };
                    let Some(batch_child_slot) = batch.slot_for_node(child_id) else {
                        continue;
                    };
                    if batch
                        .child_slots
                        .get(batch_node_slot)
                        .and_then(|slots| slots.get(child_idx))
                        .copied()
                        != Some(batch_child_slot)
                    {
                        continue;
                    }

                    let node_base = batch_node_slot * batch.flow_words_per_slot;
                    let child_base = batch_child_slot * batch.flow_words_per_slot;
                    edge_bits.resize(batch.flow_words_per_slot, 0);
                    let mut edge_active_count = 0usize;
                    for word_idx in 0..batch.flow_words_per_slot {
                        let bits = batch.downflow_bits[node_base + word_idx]
                            & batch.flow_cache_bits[child_base + word_idx];
                        edge_bits[word_idx] = bits;
                        edge_active_count += bits.count_ones() as usize;
                    }

                    if edge_active_count == 0 {
                        continue;
                    }

                    let prior_stats_count = edge_stats_count[child_idx];
                    let prior_probs = if prior_stats_count > 0.0 {
                        edge_marginal_count[child_idx]
                            .iter()
                            .map(|v| *v / prior_stats_count)
                            .collect::<Vec<f64>>()
                    } else {
                        vec![0.5; scope_len]
                    };

                    joint_deltas_adaptive(
                        &edge_bits,
                        edge_active_count,
                        &batch.input_bits,
                        scope_cols,
                        &scope_index_by_col,
                        &mut marginal_delta,
                        &mut joint_tri_delta,
                        &mut masked_cols,
                        &mut local_true_cols,
                    );

                    edge_stats_count[child_idx] += edge_active_count as f64;
                    total_edge_active_count += edge_active_count;

                    for i in 0..scope_len {
                        let marginal_delta_f = marginal_delta[i] as f64;
                        edge_marginal_count[child_idx][i] += marginal_delta_f;

                        let p = prior_probs.get(i).copied().unwrap_or(0.5);
                        let count0 = (edge_active_count as f64 - marginal_delta_f).max(0.0);
                        total_var_error_delta[i] += marginal_delta_f * (1.0 - p) * (1.0 - p)
                            + count0 * p * p;
                    }

                    for i in 0..scope_len {
                        for j in i..scope_len {
                            let delta = joint_tri_delta[lower_tri_index(i, j)] as f64;
                            edge_joint_count[child_idx][i][j] += delta;
                            if i != j {
                                edge_joint_count[child_idx][j][i] += delta;
                            }
                        }
                    }
                }

                edge_var_error_count[child_idx] += total_edge_active_count as f64;
                for i in 0..scope_len {
                    edge_var_error_sum[child_idx][i] += total_var_error_delta[i];
                }
            }
            self.sync_sum_flows_from_edge_statistics(node_id)?;
        }
        self.flow_only_pending_batches.clear();
        Ok(())
    }

    fn materialize_all_flow_only_pending_batches_generic(&mut self) -> PyResult<()> {
        let plan = self.get_traversal_plan_cached()?;
        for node_slot in 0..plan.node_order.len() {
            if !plan.node_is_sum[node_slot] {
                continue;
            }
            let node_id = plan.node_order[node_slot];
            let child_count = self.get_node(node_id)?.children.len();
            for child_idx in 0..child_count {
                let _ = self.materialize_flow_only_edge_stats(
                    plan.as_ref(),
                    node_slot,
                    node_id,
                    child_idx,
                )?;
            }
        }
        self.flow_only_pending_batches.clear();
        Ok(())
    }

    fn collect_flow_only_candidates(
        &mut self,
        node_id: i64,
        visited: &mut HashSet<i64>,
        conditioned_on: &BTreeSet<i64>,
        queue: &mut FlowOnlyCandidateQueue,
    ) -> PyResult<()> {
        if visited.contains(&node_id) {
            return Ok(());
        }
        visited.insert(node_id);

        if self.get_node(node_id)?.is_product() {
            let mut next_conditioned_on = conditioned_on.clone();
            if let NodeKind::Product { conditioned_on, .. } = &self.get_node(node_id)?.kind {
                for v in conditioned_on {
                    next_conditioned_on.insert(*v);
                }
            }
            let children = self.get_node(node_id)?.children.clone();
            for child in children {
                self.collect_flow_only_candidates(
                    child,
                    visited,
                    &next_conditioned_on,
                    queue,
                )?;
            }
            return Ok(());
        }

        if !self.get_node(node_id)?.is_sum() {
            return Ok(());
        }

        let children = self.get_node(node_id)?.children.clone();
        let node_scope_vec = self.get_node(node_id)?.scope.clone();
        let sum_is_splittable = self.is_sum_splittable(node_id)?;

        let conditioned_excluded_local = if !self.capability_constraints {
            Some(
                node_scope_vec
                    .iter()
                    .map(|var| conditioned_on.contains(var))
                    .collect::<Vec<_>>(),
            )
        } else {
            None
        };
        let vars_available_to_split: Option<BTreeSet<i64>> = if self.capability_constraints {
            let scope: BTreeSet<i64> = node_scope_vec.iter().copied().collect();
            Some(scope.difference(conditioned_on).copied().collect())
        } else {
            None
        };

        for (i, child_id) in children.iter().enumerate() {
            let child_is_literal = self.get_node(*child_id)?.is_literal();
            if !child_is_literal && sum_is_splittable {
                let edge_flow = if let NodeKind::Sum { flows, .. } =
                    &self.get_node(node_id)?.kind
                {
                    flows.get(i).copied().unwrap_or(0.0)
                } else {
                    0.0
                };

                if !self.capability_constraints {
                    let mut excluded_local =
                        conditioned_excluded_local.clone().unwrap_or_default();
                    if let NodeKind::Product { conditioned_on, .. } =
                        &self.get_node(*child_id)?.kind
                    {
                        for var in conditioned_on {
                            if let Some(local_idx) =
                                node_scope_vec.iter().position(|scope_var| scope_var == var)
                            {
                                excluded_local[local_idx] = true;
                            }
                        }
                    }
                    let child_children = self.get_node(*child_id)?.children.clone();
                    for gc in child_children {
                        let gcn = self.get_node(gc)?;
                        if gcn.is_conditional() {
                            if let Some(v) = gcn.scope.first() {
                                if let Some(local_idx) =
                                    node_scope_vec.iter().position(|scope_var| scope_var == v)
                                {
                                    excluded_local[local_idx] = true;
                                }
                            }
                        }
                    }

                    if excluded_local.iter().any(|excluded| !*excluded) {
                        queue.push(
                            edge_flow,
                            node_id,
                            i,
                            FlowOnlyExclusion::Local(excluded_local),
                        );
                    }
                } else {
                    let mut vars_available_to_split_for_child = vars_available_to_split
                        .as_ref()
                        .cloned()
                        .unwrap_or_default();
                    if let NodeKind::Product { conditioned_on, .. } =
                        &self.get_node(*child_id)?.kind
                    {
                        for var in conditioned_on {
                            vars_available_to_split_for_child.remove(var);
                        }
                    }
                    let child_children = self.get_node(*child_id)?.children.clone();
                    for gc in child_children {
                        let gcn = self.get_node(gc)?;
                        if gcn.is_conditional() {
                            if let Some(v) = gcn.scope.first() {
                                vars_available_to_split_for_child.remove(v);
                            }
                        }
                    }
                    let vars_available_to_split_for_child =
                        self.splittable_variables_filter(&vars_available_to_split_for_child)?;

                    if !vars_available_to_split_for_child.is_empty() {
                        let excluded_vars: BTreeSet<i64> = node_scope_vec
                            .iter()
                            .copied()
                            .filter(|s| !vars_available_to_split_for_child.contains(s))
                            .collect();
                        queue.push(
                            edge_flow,
                            node_id,
                            i,
                            FlowOnlyExclusion::Vars(excluded_vars),
                        );
                    }
                }
            }

            self.collect_flow_only_candidates(
                *child_id,
                visited,
                conditioned_on,
                queue,
            )?;
        }

        Ok(())
    }

    fn select_edge_metric_fallback_split_helper(
        &mut self,
        node_id: i64,
        visited: &mut HashSet<i64>,
        conditioned_on: &BTreeSet<i64>,
        edge_selection: &str,
        use_child_scope_mask: bool,
        fallback_metric: FallbackMetric,
        best: &mut Option<MaxFlow>,
        best_score: &mut f64,
    ) -> PyResult<()> {
        if visited.contains(&node_id) {
            return Ok(());
        }
        visited.insert(node_id);

        if self.get_node(node_id)?.is_product() {
            let mut next_conditioned_on = conditioned_on.clone();
            if let NodeKind::Product { conditioned_on, .. } = &self.get_node(node_id)?.kind {
                for v in conditioned_on {
                    next_conditioned_on.insert(*v);
                }
            }
            let children = self.get_node(node_id)?.children.clone();
            for child in children {
                self.select_edge_metric_fallback_split_helper(
                    child,
                    visited,
                    &next_conditioned_on,
                    edge_selection,
                    use_child_scope_mask,
                    fallback_metric,
                    best,
                    best_score,
                )?;
            }
            return Ok(());
        }

        if !self.get_node(node_id)?.is_sum() {
            return Ok(());
        }
        self.sync_sum_flows_from_edge_statistics(node_id)?;

        let scope: BTreeSet<i64> = self.get_node(node_id)?.scope.iter().copied().collect();
        let vars_available_to_split: BTreeSet<i64> =
            scope.difference(conditioned_on).copied().collect();
        let children = self.get_node(node_id)?.children.clone();

        for (i, child_id) in children.iter().enumerate() {
            if !self.get_node(*child_id)?.is_literal() && self.is_sum_splittable(node_id)? {
                let mut vars_available_to_split_for_child = vars_available_to_split.clone();
                if let NodeKind::Product { conditioned_on, .. } =
                    &self.get_node(*child_id)?.kind
                {
                    for var in conditioned_on {
                        vars_available_to_split_for_child.remove(var);
                    }
                }
                let child_children = self.get_node(*child_id)?.children.clone();
                for gc in child_children {
                    let gcn = self.get_node(gc)?;
                    if gcn.is_conditional() {
                        if let Some(v) = gcn.scope.first() {
                            vars_available_to_split_for_child.remove(v);
                        }
                    }
                }
                let vars_available_to_split_for_child =
                    self.splittable_variables_filter(&vars_available_to_split_for_child)?;

                if !vars_available_to_split_for_child.is_empty() {
                    let node_scope = self.get_node(node_id)?.scope.clone();
                    let excluded_vars: BTreeSet<i64> = node_scope
                        .iter()
                        .copied()
                        .filter(|s| !vars_available_to_split_for_child.contains(s))
                        .collect();
                    let (var_to_split, metric) = if fallback_metric == FallbackMetric::Variance {
                        self.find_variable_with_max_variance_for_edge(
                            node_id,
                            i,
                            &excluded_vars,
                        )?
                    } else if edge_selection == "flow_and_gini_impurity_gain" {
                        self.find_variable_with_max_gini_impurity_gain_for_edge(
                            node_id,
                            i,
                            &excluded_vars,
                            use_child_scope_mask,
                        )?
                    } else {
                        self.find_variable_with_max_mi_for_edge(
                            node_id,
                            i,
                            &excluded_vars,
                            use_child_scope_mask,
                        )?
                    };

                    if var_to_split != -1 {
                        let edge_flow = if let NodeKind::Sum {
                            edge_stats_count, ..
                        } = &self.get_node(node_id)?.kind
                        {
                            edge_stats_count.get(i).copied().unwrap_or(0.0)
                        } else {
                            0.0
                        };
                        let score = match edge_selection {
                            "flow_only" | "flow_only_strudel" => edge_flow,
                            "flow_and_mi" | "flow_and_gini_impurity_gain" => edge_flow * metric,
                            other => {
                                return Err(PyValueError::new_err(format!(
                                    "Invalid edge selection method: {other}. Choose 'flow_only', 'flow_and_mi', or 'flow_and_gini_impurity_gain'."
                                )));
                            }
                        };
                        if best.is_none() || score > *best_score {
                            *best_score = score;
                            *best = Some(MaxFlow {
                                flow: edge_flow,
                                node_id,
                                child_idx: i,
                                var_to_split,
                                mi_val: metric,
                            });
                        }
                    }
                }
            }

            self.select_edge_metric_fallback_split_helper(
                *child_id,
                visited,
                conditioned_on,
                edge_selection,
                use_child_scope_mask,
                fallback_metric,
                best,
                best_score,
            )?;
        }

        Ok(())
    }

    fn splittable_variables_filter(&self, vars: &BTreeSet<i64>) -> PyResult<BTreeSet<i64>> {
        if !self.capability_constraints {
            return Ok(vars.clone());
        }

        let k = (self.get_node(self.root)?.scope.len() / 2) as i64;
        let mut out = BTreeSet::new();
        for x in vars {
            if *x < k || !vars.contains(&(x - k)) {
                out.insert(*x);
            }
        }
        Ok(out)
    }

    fn mergeable_pairs_filter(&self, diff_list: &[i64]) -> PyResult<bool> {
        if !self.capability_constraints {
            return Ok(true);
        }
        if diff_list.is_empty() {
            return Ok(false);
        }
        let k = (self.get_node(self.root)?.scope.len() / 2) as i64;
        Ok(diff_list[0].abs() > k)
    }

    fn is_sum_splittable(&self, node_id: i64) -> PyResult<bool> {
        let n = self.get_node(node_id)?;
        if let NodeKind::Sum {
            merged_at_iteration,
            ..
        } = &n.kind
        {
            Ok(*merged_at_iteration
                < (self.iteration - self.minimum_iterations_until_repeat_split) as f64)
        } else {
            Ok(false)
        }
    }
}
