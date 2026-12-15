#[derive(Default)]
struct JdScratch {
    div_cache: HashMap<(i64, i64, i64), f64>,
    mar_cache: HashMap<(i64, i64, i64), f64>,
    flat_sum_cache: HashMap<i64, Arc<(Vec<i64>, Vec<f64>)>>,
    non_conditional_children_cache: HashMap<i64, Arc<Vec<i64>>>,
}

#[derive(Clone, Copy, Debug)]
struct MergeCandidateScore {
    node_id: i64,
    pair_index: usize,
    normalized_jd: f64,
    n1: i64,
    n2: i64,
    var: i64,
}

#[derive(Clone, Copy, Debug)]
struct MergeBranchPlan {
    positive_weight: f64,
    negative_weight: f64,
    keep: i64,
    keep_idx: usize,
    remove_idx: usize,
    keep_condition_value: i64,
}

#[derive(Clone, Debug)]
struct ScopedStatisticsSnapshot {
    scope: Vec<i64>,
    stats_count: f64,
    marginal_count: Vec<f64>,
    joint_count: Vec<Vec<f64>>,
    var_error_sum: Vec<f64>,
    var_error_count: f64,
}

impl ScopedStatisticsSnapshot {
    fn restrict_to_scope(&self, target_scope: &[i64]) -> Self {
        let source_indices = target_scope
            .iter()
            .map(|var| self.scope.iter().position(|source_var| source_var == var))
            .collect::<Vec<_>>();
        let n_scope = target_scope.len();
        let mut marginal_count = vec![0.0; n_scope];
        let mut joint_count = vec![vec![0.0; n_scope]; n_scope];
        let mut var_error_sum = vec![0.0; n_scope];

        for (target_idx, source_idx) in source_indices.iter().enumerate() {
            if let Some(source_idx) = source_idx {
                marginal_count[target_idx] = self
                    .marginal_count
                    .get(*source_idx)
                    .copied()
                    .unwrap_or(0.0);
                var_error_sum[target_idx] =
                    self.var_error_sum.get(*source_idx).copied().unwrap_or(0.0);
            }
        }

        for i in 0..n_scope {
            let Some(source_i) = source_indices[i] else {
                continue;
            };
            for j in 0..n_scope {
                let Some(source_j) = source_indices[j] else {
                    continue;
                };
                joint_count[i][j] = self
                    .joint_count
                    .get(source_i)
                    .and_then(|row| row.get(source_j))
                    .copied()
                    .unwrap_or(0.0);
            }
        }

        Self {
            scope: target_scope.to_vec(),
            stats_count: self.stats_count,
            marginal_count,
            joint_count,
            var_error_sum,
            var_error_count: self.var_error_count,
        }
    }

    fn scaled(&self, scale: f64) -> Self {
        if scale <= 0.0 || self.stats_count <= 0.0 {
            let n_scope = self.scope.len();
            return Self {
                scope: self.scope.clone(),
                stats_count: 0.0,
                marginal_count: vec![0.0; n_scope],
                joint_count: vec![vec![0.0; n_scope]; n_scope],
                var_error_sum: vec![0.0; n_scope],
                var_error_count: 0.0,
            };
        }

        Self {
            scope: self.scope.clone(),
            stats_count: self.stats_count * scale,
            marginal_count: self
                .marginal_count
                .iter()
                .map(|value| *value * scale)
                .collect(),
            joint_count: self
                .joint_count
                .iter()
                .map(|row| row.iter().map(|value| *value * scale).collect())
                .collect(),
            var_error_sum: self
                .var_error_sum
                .iter()
                .map(|value| *value * scale)
                .collect(),
            var_error_count: self.var_error_count * scale,
        }
    }

    fn active_count_for_value(&self, value: i64) -> f64 {
        let var = value.abs() - 1;
        let marginal = self
            .scope
            .iter()
            .position(|scope_var| *scope_var == var)
            .and_then(|idx| self.marginal_count.get(idx).copied())
            .unwrap_or(self.stats_count)
            .max(0.0)
            .min(self.stats_count);
        if value > 0 {
            marginal
        } else {
            (self.stats_count - marginal).max(0.0)
        }
    }
}

impl RustCircuitCore {
    fn attempt_merging(&mut self) -> PyResult<i64> {
        // Paper Algorithm 3, line 1. The trainer owns the size threshold; once
        // it requests a merge, this applies the eligible sibling pair with the
        // lowest normalized Jeffreys divergence (JD).
        if self.max_merges_per_merge == 0 {
            return Ok(0);
        }
        if !self.has_any_mergeable_product()? {
            return Ok(0);
        }

        let mut visited = HashSet::new();
        let mut jd_scratch = JdScratch::default();
        let best_candidate =
            self.best_split_merge_candidate_in_subgraph(self.root, &mut visited, &mut jd_scratch)?;

        let Some(best) = best_candidate else {
            return Ok(0);
        };
        let apply_start = Instant::now();
        self.merge_pair(best.node_id, best.n1, best.n2, best.var)?;
        self.transform_timing.merge_apply_s += apply_start.elapsed().as_secs_f64();
        Ok(1)
    }

    fn best_split_merge_candidate_in_subgraph(
        &mut self,
        node_id: i64,
        visited: &mut HashSet<i64>,
        jd_scratch: &mut JdScratch,
    ) -> PyResult<Option<MergeCandidateScore>> {
        if visited.contains(&node_id) {
            return Ok(None);
        }
        visited.insert(node_id);

        let (is_sum, is_product, children) = {
            let node = self.get_node(node_id)?;
            (node.is_sum(), node.is_product(), node.children.clone())
        };
        let mut best = None;
        if is_sum {
            let scan_start = Instant::now();
            let pairs = self.construct_mergeable_pairs(node_id)?;
            self.transform_timing.merge_scan_s += scan_start.elapsed().as_secs_f64();

            let jd_start = Instant::now();
            best = self.best_merge_candidate_for_pairs(node_id, &pairs, jd_scratch)?;
            self.transform_timing.merge_jd_s += jd_start.elapsed().as_secs_f64();
        }

        if is_sum || is_product {
            for child in children {
                let child_best =
                    self.best_split_merge_candidate_in_subgraph(child, visited, jd_scratch)?;
                best = Self::better_merge_candidate(best, child_best);
            }
        }

        Ok(best)
    }

    fn best_merge_candidate_for_pairs(
        &self,
        node_id: i64,
        pairs: &[(i64, i64, i64)],
        jd_scratch: &mut JdScratch,
    ) -> PyResult<Option<MergeCandidateScore>> {
        if pairs.is_empty() {
            return Ok(None);
        }

        let mut best: Option<MergeCandidateScore> = None;
        for (pair_index, &(n1, n2, var)) in pairs.iter().enumerate() {
            if !(self.is_product_mergeable(n1)? && self.is_product_mergeable(n2)?) {
                continue;
            }
            // A compact structural conjoin can expose either a provenance-
            // marked Bernoulli literal (which is exactly invertible) or an
            // originally hard CLT prime.  Never delete both branches when
            // neither side contains an invertible representation of X: doing
            // so would turn the retained hard prime into an unintended support
            // restriction.  One restorable side is sufficient because branch
            // selection below will retain it.
            if !(self.conjoined_branch_is_restorable_for_var(
                n1,
                var,
                &mut HashSet::new(),
            )? || self.conjoined_branch_is_restorable_for_var(
                n2,
                var,
                &mut HashSet::new(),
            )?) {
                continue;
            }
            let _branch_plan = self.select_merge_branch_plan(node_id, n1, n2, var)?;
            // The experiment baseline permits split-undo candidates even when
            // their estimated parameter delta is zero or positive. This is a
            // fixed polished-core behavior, not a public configuration knob.

            let jd = self.compute_jd_var(n1, n2, var, jd_scratch)?;
            let normalized_jd = self.normalized_merge_jd(n1, n2, var, jd)?;
            best = Self::better_merge_candidate(
                best,
                Some(MergeCandidateScore {
                    node_id,
                    pair_index,
                    normalized_jd,
                    n1,
                    n2,
                    var,
                }),
            );
        }
        Ok(best)
    }

    fn better_merge_candidate(
        left: Option<MergeCandidateScore>,
        right: Option<MergeCandidateScore>,
    ) -> Option<MergeCandidateScore> {
        match (left, right) {
            (None, candidate) | (candidate, None) => candidate,
            (Some(a), Some(b)) => {
                if b.normalized_jd < a.normalized_jd
                    || (b.normalized_jd == a.normalized_jd
                        && (b.node_id, b.pair_index) < (a.node_id, a.pair_index))
                {
                    Some(b)
                } else {
                    Some(a)
                }
            }
        }
    }

    fn has_any_mergeable_product(&mut self) -> PyResult<bool> {
        let plan = self.get_traversal_plan_cached()?;
        for slot in &plan.product_slots {
            if self.minimum_iterations_until_merge
                <= (self.iteration as f64 - plan.product_created_at[*slot]) as i64
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn is_product_mergeable(&self, node_id: i64) -> PyResult<bool> {
        let n = self.get_node(node_id)?;
        if let NodeKind::Product {
            created_at_iteration,
            ..
        } = &n.kind
        {
            Ok(self.minimum_iterations_until_merge
                <= (self.iteration as f64 - *created_at_iteration) as i64)
        } else {
            Ok(false)
        }
    }

    fn select_merge_branch_plan(
        &self,
        node_id: i64,
        n1: i64,
        n2: i64,
        var: i64,
    ) -> PyResult<MergeBranchPlan> {
        // Paper Algorithm 3, lines 2--3. Choose the retained branch that
        // produces the greatest parameter reduction; break ties by retaining
        // the branch with fewer parameters.
        let children = self.get_node(node_id)?.children.clone();
        let idx_1 = children
            .iter()
            .position(|c| *c == n1)
            .ok_or_else(|| {
                PyRuntimeError::new_err(format!(
                    "merge_pair n1 not child of sum: sum={node_id} n1={n1} children={children:?}"
                ))
            })?;
        let idx_2 = children
            .iter()
            .position(|c| *c == n2)
            .ok_or_else(|| {
                PyRuntimeError::new_err(format!(
                    "merge_pair n2 not child of sum: sum={node_id} n2={n2} children={children:?}"
                ))
            })?;

        let (weight_1, weight_2) =
            if let NodeKind::Sum { weights, .. } = &self.get_node(node_id)?.kind {
                (weights[idx_1], weights[idx_2])
            } else {
                return Err(PyTypeError::new_err("merge_pair expects sum node"));
            };

        let n1_has_positive = if let NodeKind::Product {
            conditioned_on_valued,
            ..
        } = &self.get_node(n1)?.kind
        {
            conditioned_on_valued.contains(&(var + 1))
        } else {
            false
        };

        let (positive_weight, negative_weight, positive, negative, positive_idx, negative_idx) =
            if n1_has_positive {
                (weight_1, weight_2, n1, n2, idx_1, idx_2)
            } else {
                (weight_2, weight_1, n2, n1, idx_2, idx_1)
            };

        let positive_keep_delta =
            self.estimate_merge_parameter_delta(node_id, positive, negative, negative_idx, var)?;
        let negative_keep_delta =
            self.estimate_merge_parameter_delta(node_id, negative, positive, positive_idx, var)?;
        let positive_parameter_count = self.count_parameters_from_node(positive)?;
        let negative_parameter_count = self.count_parameters_from_node(negative)?;
        let positive_restorable = self.conjoined_branch_is_restorable_for_var(
            positive,
            var,
            &mut HashSet::new(),
        )?;
        let negative_restorable = self.conjoined_branch_is_restorable_for_var(
            negative,
            var,
            &mut HashSet::new(),
        )?;

        let keep_positive = if positive_restorable && !negative_restorable {
            true
        } else if negative_restorable && !positive_restorable {
            false
        } else if positive_keep_delta < negative_keep_delta {
            true
        } else if negative_keep_delta < positive_keep_delta {
            false
        } else {
            positive_parameter_count <= negative_parameter_count
        };

        if keep_positive {
            Ok(MergeBranchPlan {
                positive_weight,
                negative_weight,
                keep: positive,
                keep_idx: positive_idx,
                remove_idx: negative_idx,
                keep_condition_value: var + 1,
            })
        } else {
            Ok(MergeBranchPlan {
                positive_weight,
                negative_weight,
                keep: negative,
                keep_idx: negative_idx,
                remove_idx: positive_idx,
                keep_condition_value: -(var + 1),
            })
        }
    }

    fn merge_pair(&mut self, node_id: i64, n1: i64, n2: i64, var: i64) -> PyResult<()> {
        // Paper Algorithm 3 orchestration: choose e_keep/e_remove, route the
        // removed F statistics through the kept subgraph, remove the sibling,
        // and normalize.
        let plan = self.select_merge_branch_plan(node_id, n1, n2, var)?;

        let mut keep = plan.keep;
        let keep_idx = plan.keep_idx;
        let remove_idx = plan.remove_idx;
        let keep_condition_value = plan.keep_condition_value;
        let positive_weight = plan.positive_weight;
        let negative_weight = plan.negative_weight;
        // Paper Algorithm 3, line 4: Delta F(e_keep) <- F(e_remove).
        let kept_stats = self.capture_scoped_sum_edge_statistics(node_id, keep_idx)?;
        let removed_stats = self.capture_scoped_sum_edge_statistics(node_id, remove_idx)?;
        let combined_weight = positive_weight + negative_weight;
        let (positive_literal_weight, negative_literal_weight) = if combined_weight > 0.0 {
            (
                positive_weight / combined_weight,
                negative_weight / combined_weight,
            )
        } else {
            (0.5, 0.5)
        };

        if self.subgraph_has_external_parent_for_var(keep, var)? {
            keep = self.clone_subgraph_for_merge(keep, var, &mut HashMap::new())?;
            self.replace_child(node_id, keep_idx, keep)?;
        }

        self.absorb_sum_child_weight_and_statistics(
            node_id,
            keep_idx,
            remove_idx,
            combined_weight,
        )?;
        // Undo the Strudel-style conjoin performed by split.  Legacy circuits
        // still contain the binary sums and are handled by the weight
        // injection below; compact circuits contain bare signed literals,
        // which are re-inflated only along the vtree partition for `var`.
        let mut new_sum_nodes = HashSet::new();
        let rewritten_keep = self.reinflate_conjoined_literals_for_var(
            keep,
            positive_literal_weight,
            negative_literal_weight,
            var,
            &mut HashMap::new(),
            &mut new_sum_nodes,
        )?;
        if rewritten_keep != keep {
            keep = rewritten_keep;
            self.replace_child(node_id, keep_idx, keep)?;
        }
        self.inject_weights_for_var(
            keep,
            positive_literal_weight,
            negative_literal_weight,
            var,
            &mut HashSet::new(),
        )?;
        self.remove_condition_from_subgraph(keep, keep_condition_value, &mut HashSet::new())?;

        if !new_sum_nodes.is_empty() {
            self.seed_reinflated_sum_statistics(
                keep,
                &kept_stats,
                &new_sum_nodes,
                keep_condition_value,
            )?;
        }

        // Paper Algorithm 3, lines 5--12.
        let removed_stats = Self::project_snapshot_to_literal_value(
            &removed_stats,
            -keep_condition_value,
            removed_stats.stats_count,
        )?;
        self.route_removed_statistics_through_kept_subgraph(keep, &removed_stats)?;

        // Paper Algorithm 3, lines 13--14.
        self.sum_remove_child(node_id, remove_idx)?;
        self.normalize_sum_node_after_child_removal(node_id)?;

        Ok(())
    }

    fn absorb_sum_child_weight_and_statistics(
        &mut self,
        node_id: i64,
        keep_idx: usize,
        remove_idx: usize,
        combined_weight: f64,
    ) -> PyResult<()> {
        self.ensure_sum_edge_statistics_shape(node_id)?;
        let node = self.get_node_mut(node_id)?;
        if let NodeKind::Sum {
            weights,
            flows,
            edge_stats_count,
            edge_marginal_count,
            edge_joint_count,
            edge_var_error_sum,
            edge_var_error_count,
            ..
        } = &mut node.kind
        {
            if keep_idx >= weights.len() || remove_idx >= weights.len() {
                return Err(PyValueError::new_err(
                    "merge child index out of bounds while absorbing weights",
                ));
            }

            weights[keep_idx] = combined_weight;
            if keep_idx < flows.len() && remove_idx < flows.len() {
                flows[keep_idx] += flows[remove_idx];
            }
            if keep_idx < edge_stats_count.len() && remove_idx < edge_stats_count.len() {
                edge_stats_count[keep_idx] += edge_stats_count[remove_idx];
            }
            if keep_idx < edge_marginal_count.len() && remove_idx < edge_marginal_count.len() {
                let removed = edge_marginal_count[remove_idx].clone();
                for (dst, src) in edge_marginal_count[keep_idx]
                    .iter_mut()
                    .zip(removed.into_iter())
                {
                    *dst += src;
                }
            }
            if keep_idx < edge_joint_count.len() && remove_idx < edge_joint_count.len() {
                let removed = edge_joint_count[remove_idx].clone();
                for (dst_row, src_row) in edge_joint_count[keep_idx]
                    .iter_mut()
                    .zip(removed.into_iter())
                {
                    for (dst, src) in dst_row.iter_mut().zip(src_row.into_iter()) {
                        *dst += src;
                    }
                }
            }
            if keep_idx < edge_var_error_sum.len() && remove_idx < edge_var_error_sum.len() {
                let removed = edge_var_error_sum[remove_idx].clone();
                for (dst, src) in edge_var_error_sum[keep_idx]
                    .iter_mut()
                    .zip(removed.into_iter())
                {
                    *dst += src;
                }
            }
            if keep_idx < edge_var_error_count.len() && remove_idx < edge_var_error_count.len() {
                edge_var_error_count[keep_idx] += edge_var_error_count[remove_idx];
            }
            Ok(())
        } else {
            Err(PyTypeError::new_err(
                "absorb_sum_child_weight_and_statistics expects sum node",
            ))
        }
    }

    fn capture_scoped_sum_edge_statistics(
        &mut self,
        node_id: i64,
        edge_idx: usize,
    ) -> PyResult<ScopedStatisticsSnapshot> {
        let scope = self.get_node(node_id)?.scope.clone();
        let stats = self.capture_sum_edge_statistics(node_id, edge_idx)?;
        Ok(ScopedStatisticsSnapshot {
            scope,
            stats_count: stats.stats_count,
            marginal_count: stats.marginal_count,
            joint_count: stats.joint_count,
            var_error_sum: stats.var_error_sum,
            var_error_count: stats.var_error_count,
        })
    }

    fn seed_reinflated_sum_statistics(
        &mut self,
        node_id: i64,
        incoming: &ScopedStatisticsSnapshot,
        new_sum_nodes: &HashSet<i64>,
        forced_value: i64,
    ) -> PyResult<()> {
        if incoming.stats_count <= 1e-12 {
            return Ok(());
        }

        if new_sum_nodes.contains(&node_id) {
            let children = self.get_node(node_id)?.children.clone();
            for (edge_idx, child) in children.iter().enumerate() {
                let value = self.get_node(*child)?.value().ok_or_else(|| {
                    PyRuntimeError::new_err("re-inflated Bernoulli child is not a literal")
                })?;
                let target_flow = if value == forced_value {
                    incoming.stats_count
                } else {
                    0.0
                };
                let projected =
                    Self::project_snapshot_to_literal_value(incoming, value, target_flow)?;
                self.add_scoped_statistics_to_sum_edge(node_id, edge_idx, &projected)?;
                self.get_node_mut(*child)?.tot_flows += projected.stats_count;
            }
            self.sync_sum_flows_from_edge_statistics(node_id)?;
            self.refresh_sum_weights_from_flows(node_id, None, None)?;
            return Ok(());
        }

        let (is_literal, is_conditional, is_product, is_sum, scope, children) = {
            let node = self.get_node(node_id)?;
            (
                node.is_literal(),
                node.is_conditional(),
                node.is_product(),
                node.is_sum(),
                node.scope.clone(),
                node.children.clone(),
            )
        };
        if is_literal || is_conditional {
            return Ok(());
        }
        let incoming = incoming.restrict_to_scope(&scope);
        if is_product {
            for child in children {
                self.seed_reinflated_sum_statistics(
                    child,
                    &incoming,
                    new_sum_nodes,
                    forced_value,
                )?;
            }
            return Ok(());
        }
        if !is_sum {
            return Ok(());
        }

        if let Some(allocations) =
            self.conditioned_sum_routing_allocations(&children, &incoming)?
        {
            for (child, allocation) in children.iter().zip(allocations.iter()) {
                self.seed_reinflated_sum_statistics(
                    *child,
                    allocation,
                    new_sum_nodes,
                    forced_value,
                )?;
            }
            return Ok(());
        }

        let proportions = {
            let node = self.get_node(node_id)?;
            let NodeKind::Sum {
                weights,
                flows,
                edge_stats_count,
                ..
            } = &node.kind
            else {
                unreachable!()
            };
            let mut source = edge_stats_count.clone();
            let mut total: f64 = source.iter().sum();
            if total <= 1e-12 {
                source = flows.clone();
                total = source.iter().sum();
            }
            if total <= 1e-12 {
                source = weights.clone();
                total = source.iter().sum();
            }
            if total <= 1e-12 && !children.is_empty() {
                vec![1.0 / children.len() as f64; children.len()]
            } else if total > 1e-12 {
                source.iter().map(|value| (*value / total).max(0.0)).collect()
            } else {
                Vec::new()
            }
        };
        for (child, proportion) in children.iter().zip(proportions.iter()) {
            if *proportion > 0.0 {
                let allocated = incoming.scaled(*proportion);
                self.seed_reinflated_sum_statistics(
                    *child,
                    &allocated,
                    new_sum_nodes,
                    forced_value,
                )?;
            }
        }
        Ok(())
    }

    fn route_removed_statistics_through_kept_subgraph(
        &mut self,
        node_id: i64,
        incoming: &ScopedStatisticsSnapshot,
    ) -> PyResult<()> {
        // Paper Algorithm 3, lines 5--12. Recursively route Delta F in
        // topological dependency order; sums either use their conditioning
        // partition or preserve their current flow proportions.
        if incoming.stats_count <= 1e-12 {
            return Ok(());
        }

        let (is_literal, is_conditional, is_product, is_sum, scope, children, value) = {
            let node = self.get_node(node_id)?;
            (
                node.is_literal(),
                node.is_conditional(),
                node.is_product(),
                node.is_sum(),
                node.scope.clone(),
                node.children.clone(),
                node.value(),
            )
        };
        let incoming = incoming.restrict_to_scope(&scope);

        if is_literal || is_conditional {
            let routed_count = value
                .map(|literal_value| incoming.active_count_for_value(literal_value))
                .unwrap_or(incoming.stats_count);
            self.get_node_mut(node_id)?.tot_flows += routed_count;
            return Ok(());
        }

        if is_product {
            {
                let node = self.get_node_mut(node_id)?;
                node.tot_flows += incoming.stats_count;
                if let NodeKind::Product { flows, .. } = &mut node.kind {
                    if flows.len() != children.len() {
                        flows.resize(children.len(), 0.0);
                    }
                    for flow in flows.iter_mut() {
                        *flow += incoming.stats_count;
                    }
                }
            }

            for child in children {
                self.route_removed_statistics_through_kept_subgraph(child, &incoming)?;
            }
            return Ok(());
        }

        if is_sum {
            self.route_removed_statistics_through_sum_node(node_id, &incoming)?;
        }

        Ok(())
    }

    fn route_removed_statistics_through_sum_node(
        &mut self,
        node_id: i64,
        incoming: &ScopedStatisticsSnapshot,
    ) -> PyResult<()> {
        self.ensure_sum_edge_statistics_shape(node_id)?;
        let children = self.get_node(node_id)?.children.clone();
        let conditioned_allocations =
            self.conditioned_sum_routing_allocations(&children, incoming)?;

        if let Some(allocations) = conditioned_allocations {
            let n_edges = children.len().min(allocations.len());
            for edge_idx in 0..n_edges {
                let allocated = &allocations[edge_idx];
                if allocated.stats_count <= 1e-12 {
                    continue;
                }
                self.add_scoped_statistics_to_sum_edge(node_id, edge_idx, allocated)?;
                let child = children[edge_idx];
                self.route_removed_statistics_through_kept_subgraph(child, allocated)?;
            }

            self.sync_sum_flows_from_edge_statistics(node_id)?;
            self.refresh_sum_weights_from_flows(node_id, None, None)?;
            return Ok(());
        }

        let routing_proportions = {
            let node = self.get_node(node_id)?;
            if let NodeKind::Sum {
                weights,
                flows,
                edge_stats_count,
                ..
            } = &node.kind
            {
                let mut routing_source = edge_stats_count.clone();
                let mut total: f64 = routing_source.iter().sum();
                if total <= 1e-12 {
                    routing_source = flows.clone();
                    total = routing_source.iter().sum();
                }
                if total <= 1e-12 {
                    routing_source = weights.clone();
                    total = routing_source.iter().sum();
                }
                if total <= 1e-12 && !children.is_empty() {
                    let child_count = children.len();
                    vec![1.0 / child_count as f64; child_count]
                } else if total > 1e-12 {
                    routing_source
                        .iter()
                        .map(|value| (*value / total).max(0.0))
                        .collect()
                } else {
                    Vec::new()
                }
            } else {
                return Err(PyTypeError::new_err(
                    "route_removed_statistics_through_sum_node expects sum node",
                ));
            }
        };

        let n_edges = children.len().min(routing_proportions.len());
        for edge_idx in 0..n_edges {
            let proportion = routing_proportions[edge_idx];
            if proportion <= 0.0 {
                continue;
            }
            let allocated = incoming.scaled(proportion);
            self.add_scoped_statistics_to_sum_edge(node_id, edge_idx, &allocated)?;
            let child = children[edge_idx];
            self.route_removed_statistics_through_kept_subgraph(child, &allocated)?;
        }

        self.sync_sum_flows_from_edge_statistics(node_id)?;
        self.refresh_sum_weights_from_flows(node_id, None, None)?;
        Ok(())
    }

    fn conditioned_sum_routing_allocations(
        &self,
        children: &[i64],
        incoming: &ScopedStatisticsSnapshot,
    ) -> PyResult<Option<Vec<ScopedStatisticsSnapshot>>> {
        if children.is_empty() {
            return Ok(Some(Vec::new()));
        }

        let mut condition_contexts = Vec::with_capacity(children.len());
        for child in children {
            let node = self.get_node(*child)?;
            let mut conditions = if node.is_literal() || node.is_conditional() {
                let Some(value) = node.value() else {
                    return Ok(None);
                };
                vec![value]
            } else if let NodeKind::Product {
                conditioned_on_valued,
                ..
            } = &node.kind
            {
                if conditioned_on_valued.is_empty() {
                    return Ok(None);
                }
                conditioned_on_valued.iter().copied().collect()
            } else {
                return Ok(None);
            };
            conditions.sort_unstable_by_key(|value| (value.abs(), if *value > 0 { 0 } else { 1 }));
            condition_contexts.push(conditions);
        }

        if !Self::condition_contexts_form_partition(&condition_contexts) {
            return Ok(None);
        }

        let mut allocations = condition_contexts
            .iter()
            .map(|conditions| Self::project_snapshot_through_conditions(incoming, conditions))
            .collect::<PyResult<Vec<_>>>()?;
        let total_target: f64 = allocations
            .iter()
            .map(|allocation| allocation.stats_count)
            .sum();
        if total_target <= 1e-12 {
            return Ok(None);
        }

        if incoming.stats_count > 1e-12 && (total_target - incoming.stats_count).abs() > 1e-7 {
            let scale = incoming.stats_count / total_target;
            for allocation in allocations.iter_mut() {
                *allocation = allocation.scaled(scale);
            }
        }

        Ok(Some(allocations))
    }

    fn condition_contexts_form_partition(condition_contexts: &[Vec<i64>]) -> bool {
        if condition_contexts.is_empty() {
            return true;
        }

        for context in condition_contexts {
            if context.is_empty()
                || context
                    .iter()
                    .any(|value| context.contains(&(-*value)))
            {
                return false;
            }
        }

        for left_idx in 0..condition_contexts.len() {
            for right_idx in (left_idx + 1)..condition_contexts.len() {
                let left = &condition_contexts[left_idx];
                let right = &condition_contexts[right_idx];
                if !left
                    .iter()
                    .any(|value| right.contains(&(-*value)))
                {
                    return false;
                }
            }
        }

        let common_conditions = condition_contexts[0]
            .iter()
            .copied()
            .filter(|value| {
                condition_contexts[1..]
                    .iter()
                    .all(|context| context.contains(value))
            })
            .collect::<HashSet<_>>();
        let covered_mass: f64 = condition_contexts
            .iter()
            .map(|context| {
                let free_condition_count = context
                    .iter()
                    .filter(|value| !common_conditions.contains(value))
                    .count();
                2.0_f64.powi(-(free_condition_count as i32))
            })
            .sum();

        (covered_mass - 1.0).abs() <= 1e-9
    }

    fn project_snapshot_through_conditions(
        incoming: &ScopedStatisticsSnapshot,
        conditions: &[i64],
    ) -> PyResult<ScopedStatisticsSnapshot> {
        let mut projected = incoming.clone();
        for value in conditions {
            let target_flow = projected.active_count_for_value(*value);
            projected =
                Self::project_snapshot_to_literal_value(&projected, *value, target_flow)?;
            if projected.stats_count <= 1e-12 {
                break;
            }
        }
        Ok(projected)
    }

    fn project_snapshot_to_literal_value(
        incoming: &ScopedStatisticsSnapshot,
        value: i64,
        target_flow: f64,
    ) -> PyResult<ScopedStatisticsSnapshot> {
        if target_flow <= 1e-12 || incoming.stats_count <= 1e-12 {
            return Ok(incoming.scaled(0.0));
        }

        let var = value.abs() - 1;
        let Some(local_idx) = incoming.scope.iter().position(|scope_var| *scope_var == var) else {
            let scale = target_flow / incoming.stats_count;
            return Ok(incoming.scaled(scale));
        };
        let branch_idx = if value > 0 { 0 } else { 1 };
        let (marginal_count, joint_count) = Self::project_edge_statistics_to_split_branch(
            incoming.stats_count,
            &incoming.marginal_count,
            &incoming.joint_count,
            local_idx,
            branch_idx,
            target_flow,
        )?;
        let scale = target_flow / incoming.stats_count;
        Ok(ScopedStatisticsSnapshot {
            scope: incoming.scope.clone(),
            stats_count: target_flow,
            marginal_count,
            joint_count,
            var_error_sum: incoming
                .var_error_sum
                .iter()
                .map(|value| *value * scale)
                .collect(),
            var_error_count: incoming.var_error_count * scale,
        })
    }

    fn add_scoped_statistics_to_sum_edge(
        &mut self,
        node_id: i64,
        edge_idx: usize,
        snapshot: &ScopedStatisticsSnapshot,
    ) -> PyResult<()> {
        // Paper Algorithm 3, line 12: F(e_i,j) += Delta F(e_i,j).
        self.ensure_sum_edge_statistics_shape(node_id)?;
        let target_scope = self.get_node(node_id)?.scope.clone();
        let snapshot = snapshot.restrict_to_scope(&target_scope);
        let n_scope = target_scope.len();
        let node = self.get_node_mut(node_id)?;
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
                return Err(PyValueError::new_err(
                    "sum edge index out of bounds while routing merge statistics",
                ));
            }

            edge_stats_count[edge_idx] += snapshot.stats_count;
            edge_var_error_count[edge_idx] += snapshot.var_error_count;
            for i in 0..n_scope {
                edge_marginal_count[edge_idx][i] +=
                    snapshot.marginal_count.get(i).copied().unwrap_or(0.0);
                edge_var_error_sum[edge_idx][i] +=
                    snapshot.var_error_sum.get(i).copied().unwrap_or(0.0);
                for j in 0..n_scope {
                    edge_joint_count[edge_idx][i][j] += snapshot
                        .joint_count
                        .get(i)
                        .and_then(|row| row.get(j))
                        .copied()
                        .unwrap_or(0.0);
                }
            }
            Ok(())
        } else {
            Err(PyTypeError::new_err(
                "add_scoped_statistics_to_sum_edge expects sum node",
            ))
        }
    }

    fn normalize_sum_node_after_child_removal(&mut self, node_id: i64) -> PyResult<()> {
        self.ensure_sum_edge_statistics_shape(node_id)?;
        let node = self.get_node_mut(node_id)?;
        if let NodeKind::Sum { weights, flows, .. } = &mut node.kind {
            if weights.is_empty() {
                flows.clear();
                node.tot_flows = 0.0;
                self.reset_sum_marginal_counts(node_id)?;
                return Ok(());
            }

            let weight_sum: f64 = weights.iter().sum();
            if weight_sum != 0.0 {
                for weight in weights.iter_mut() {
                    *weight /= weight_sum;
                }
            } else {
                let fill = 1.0 / weights.len() as f64;
                for weight in weights.iter_mut() {
                    *weight = fill;
                }
            }

            *flows = weights.iter().map(|weight| *weight * node.tot_flows).collect();
        } else {
            return Err(PyTypeError::new_err(
                "normalize_sum_node_after_child_removal expects sum node",
            ));
        }
        self.scale_sum_edge_statistics_to_flows(node_id, None, None)
    }

    fn estimate_merge_parameter_delta(
        &self,
        parent_sum: i64,
        keep: i64,
        remove: i64,
        remove_idx: usize,
        var: i64,
    ) -> PyResult<isize> {
        let clone_required = self.subgraph_has_external_parent_for_var(keep, var)?;
        let clone_cost = if clone_required {
            self.count_parameters_on_merge_clone_path(keep, var)?
        } else {
            0
        };
        let replaced_keep_savings = if clone_required {
            self.count_parameters_lost_by_detaching_child(parent_sum, keep)?
        } else {
            0
        };
        let removed_savings =
            self.count_parameters_lost_by_detaching_child(parent_sum, remove)?;
        let parent_delta = self.sum_parameter_delta_after_child_removal(parent_sum, remove_idx)?;
        let reinflation_cost =
            2 * self.count_bare_literals_reinflated_for_var(keep, var, &mut HashSet::new())?;
        Ok(clone_cost as isize
            + reinflation_cost as isize
            - replaced_keep_savings as isize
            - removed_savings as isize
            + parent_delta)
    }

    fn count_bare_literals_reinflated_for_var(
        &self,
        node_id: i64,
        var: i64,
        visited: &mut HashSet<i64>,
    ) -> PyResult<usize> {
        if !visited.insert(node_id) {
            return Ok(0);
        }
        let node = self.get_node(node_id)?;
        if !node.scope.contains(&var) || node.is_conditional() {
            return Ok(0);
        }
        if node.is_literal() {
            return Ok(usize::from(
                node.is_collapsed_sum_literal()
                    && node.value().is_some_and(|value| value.abs() - 1 == var),
            ));
        }
        if node.is_sum() && node.children.len() == 2 {
            let mut values = node
                .children
                .iter()
                .filter_map(|child| self.get_node(*child).ok().and_then(Node::value))
                .collect::<Vec<_>>();
            values.sort_unstable();
            if values == vec![-(var + 1), var + 1] {
                return Ok(0);
            }
        }

        let mut count = 0usize;
        for child in &node.children {
            let child_node = self.get_node(*child)?;
            if !child_node.is_conditional() && child_node.scope.contains(&var) {
                count += self.count_bare_literals_reinflated_for_var(*child, var, visited)?;
            }
        }
        Ok(count)
    }

    fn conjoined_branch_is_restorable_for_var(
        &self,
        node_id: i64,
        var: i64,
        visited: &mut HashSet<i64>,
    ) -> PyResult<bool> {
        if !visited.insert(node_id) {
            return Ok(true);
        }
        let node = self.get_node(node_id)?;
        if !node.scope.contains(&var) || node.is_conditional() {
            return Ok(true);
        }
        if node.is_literal() {
            return Ok(node.is_collapsed_sum_literal()
                && node.value().is_some_and(|value| value.abs() - 1 == var));
        }
        if node.is_sum() && node.children.len() == 2 {
            let mut values = node
                .children
                .iter()
                .filter_map(|child| self.get_node(*child).ok().and_then(Node::value))
                .collect::<Vec<_>>();
            values.sort_unstable();
            if values == vec![-(var + 1), var + 1] {
                return Ok(true);
            }
        }

        let scoped_children = node
            .children
            .iter()
            .filter_map(|child| {
                self.get_node(*child)
                    .ok()
                    .filter(|child_node| {
                        !child_node.is_conditional() && child_node.scope.contains(&var)
                    })
                    .map(|_| *child)
            })
            .collect::<Vec<_>>();
        if scoped_children.is_empty() || (node.is_product() && scoped_children.len() != 1) {
            return Ok(false);
        }
        for child in scoped_children {
            if !self.conjoined_branch_is_restorable_for_var(child, var, visited)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn count_parameters_lost_by_detaching_child(
        &self,
        parent_sum: i64,
        remove_root: i64,
    ) -> PyResult<usize> {
        let mut maybe_unreachable = self.collect_subgraph_node_set(remove_root)?;

        loop {
            let mut changed = false;
            let current_nodes = maybe_unreachable.iter().copied().collect::<Vec<_>>();
            for node_id in current_nodes {
                let parents = self.get_node(node_id)?.parents.clone();
                let externally_reachable = parents.into_iter().any(|parent| {
                    if node_id == remove_root && parent == parent_sum {
                        return false;
                    }
                    !maybe_unreachable.contains(&parent)
                });
                if externally_reachable {
                    maybe_unreachable.remove(&node_id);
                    changed = true;
                }
            }

            if !changed {
                break;
            }
        }

        let mut total = 0usize;
        for node_id in maybe_unreachable {
            total += self.node_parameter_contribution(node_id)?;
        }
        Ok(total)
    }

    fn collect_subgraph_node_set(&self, node_id: i64) -> PyResult<HashSet<i64>> {
        let mut subgraph = HashSet::new();
        let mut stack = vec![node_id];

        while let Some(current) = stack.pop() {
            if !subgraph.insert(current) {
                continue;
            }
            for child in &self.get_node(current)?.children {
                stack.push(*child);
            }
        }

        Ok(subgraph)
    }

    fn sum_parameter_delta_after_child_removal(
        &self,
        node_id: i64,
        remove_idx: usize,
    ) -> PyResult<isize> {
        let children = self.get_node(node_id)?.children.clone();
        if remove_idx >= children.len() {
            return Err(PyValueError::new_err(
                "sum child index out of bounds while estimating merge size",
            ));
        }
        let before = self.sum_parameter_contribution_for_children(&children)?;
        let mut after_children = children;
        after_children.remove(remove_idx);
        let after = self.sum_parameter_contribution_for_children(&after_children)?;
        Ok(after as isize - before as isize)
    }

    fn node_parameter_contribution(&self, node_id: i64) -> PyResult<usize> {
        let node = self.get_node(node_id)?;
        Ok(match &node.kind {
            // Match ProbabilisticCircuits/Strudel: every stored sum-edge
            // weight is a parameter.  Product scope partitions are structural
            // metadata, not learned parameters.
            NodeKind::Sum { weights, .. } => weights.len(),
            _ => 0,
        })
    }

    fn sum_parameter_contribution_for_children(&self, children: &[i64]) -> PyResult<usize> {
        // This is the hypothetical counterpart of
        // `node_parameter_contribution` used while scoring a child removal.
        // Sum nodes maintain one weight per child, including unary sums.
        Ok(children.len())
    }

    fn subgraph_has_external_parent_for_var(&self, node_id: i64, var: i64) -> PyResult<bool> {
        let affected_subgraph = self.merge_clone_path_nodes(node_id, var)?;

        for current in &affected_subgraph {
            let node = self.get_node(*current)?;
            for parent in &node.parents {
                if !affected_subgraph.contains(parent) {
                    if *current == node_id {
                        continue;
                    }
                    return Ok(true);
                }
            }
        }

        Ok(self.get_node(node_id)?.parents.len() > 1)
    }

    fn merge_clone_path_nodes(&self, node_id: i64, var: i64) -> PyResult<HashSet<i64>> {
        let mut affected_subgraph = HashSet::new();
        let mut stack = vec![node_id];
        while let Some(current) = stack.pop() {
            if !affected_subgraph.insert(current) {
                continue;
            }
            for child in &self.get_node(current)?.children {
                let child_node = self.get_node(*child)?;
                if !child_node.is_conditional() && child_node.scope.contains(&var) {
                    stack.push(*child);
                }
            }
        }
        Ok(affected_subgraph)
    }

    fn count_parameters_on_merge_clone_path(&self, node_id: i64, var: i64) -> PyResult<usize> {
        let mut count = 0usize;
        for current in self.merge_clone_path_nodes(node_id, var)? {
            count += self.node_parameter_contribution(current)?;
        }
        Ok(count)
    }

    fn clone_subgraph_for_merge(
        &mut self,
        node_id: i64,
        var: i64,
        memo: &mut HashMap<i64, i64>,
    ) -> PyResult<i64> {
        if let Some(cloned_id) = memo.get(&node_id) {
            return Ok(*cloned_id);
        }

        let original = self.get_node(node_id)?.clone();
        let original_tot_flows = original.tot_flows;
        let new_id = self.next_id();
        memo.insert(node_id, new_id);
        let mut cloned_children = Vec::with_capacity(original.children.len());
        for child in &original.children {
            let clone_child = {
                let child_node = self.get_node(*child)?;
                !child_node.is_conditional() && child_node.scope.contains(&var)
            };
            if clone_child {
                cloned_children.push(self.clone_subgraph_for_merge(*child, var, memo)?);
            } else {
                cloned_children.push(*child);
            }
        }

        let cloned_kind = match original.kind {
            NodeKind::Literal {
                value,
                collapsed_from_sum,
            } => NodeKind::Literal {
                value,
                collapsed_from_sum,
            },
            NodeKind::Conditional { value } => NodeKind::Conditional { value },
            NodeKind::Sum {
                mut weights,
                flows,
                stats_count,
                marginal_count,
                joint_count,
                edge_stats_count,
                edge_marginal_count,
                edge_joint_count,
                edge_var_error_sum,
                edge_var_error_count,
                child_scope_split,
                mask_mi_matrix,
                ..
            } => {
                let weight_sum: f64 = weights.iter().sum();
                if weight_sum != 0.0 {
                    for weight in weights.iter_mut() {
                        *weight /= weight_sum;
                    }
                }
                NodeKind::Sum {
                    weights,
                    flows,
                    stats_count,
                    marginal_count,
                    joint_count,
                    edge_stats_count,
                    edge_marginal_count,
                    edge_joint_count,
                    edge_var_error_sum,
                    edge_var_error_count,
                    merged_at_iteration: f64::NEG_INFINITY,
                    child_scope_split,
                    mask_mi_matrix,
                }
            }
            NodeKind::Product {
                flows,
                scope_split,
                conditioned_on,
                conditioned_on_valued,
                created_at_iteration,
                splits_scope,
            } => NodeKind::Product {
                flows,
                scope_split,
                conditioned_on,
                conditioned_on_valued,
                created_at_iteration,
                splits_scope,
            },
        };

        let tot_flows = match &cloned_kind {
            NodeKind::Literal { .. } => original.tot_flows,
            NodeKind::Conditional { .. } => 0.0,
            NodeKind::Sum { .. } => original_tot_flows,
            NodeKind::Product { flows, .. } => flows.iter().sum(),
        };

        let cloned = Node {
            id: new_id,
            scope: original.scope,
            children: cloned_children,
            parents: Vec::new(),
            tot_flows,
            kind: cloned_kind,
        };
        self.insert_node(cloned);
        Ok(new_id)
    }

    fn inject_weights_for_var(
        &mut self,
        node_id: i64,
        positive_weight: f64,
        negative_weight: f64,
        var: i64,
        visited: &mut HashSet<i64>,
    ) -> PyResult<()> {
        if visited.contains(&node_id) {
            return Ok(());
        }
        visited.insert(node_id);

        if self.get_node(node_id)?.is_sum() {
            let children = self.get_node(node_id)?.children.clone();
            if children.len() == 2
                && self.get_node(children[0])?.is_literal()
                && self.get_node(children[1])?.is_literal()
            {
                let v0 = self.get_node(children[0])?.value().unwrap_or(0);
                let node = self.get_node_mut(node_id)?;
                if let NodeKind::Sum { weights, .. } = &mut node.kind {
                    if v0 < 0 {
                        *weights = vec![negative_weight, positive_weight];
                    } else {
                        *weights = vec![positive_weight, negative_weight];
                    }
                }
                return Ok(());
            }
        }

        let children = self.get_node(node_id)?.children.clone();
        for child in children {
            let c = self.get_node(child)?;
            if !c.is_conditional() && c.scope.contains(&var) {
                self.inject_weights_for_var(child, positive_weight, negative_weight, var, visited)?;
            }
        }

        Ok(())
    }

    fn reinflate_conjoined_literals_for_var(
        &mut self,
        node_id: i64,
        positive_weight: f64,
        negative_weight: f64,
        var: i64,
        memo: &mut HashMap<i64, i64>,
        new_sum_nodes: &mut HashSet<i64>,
    ) -> PyResult<i64> {
        if let Some(rewritten) = memo.get(&node_id) {
            return Ok(*rewritten);
        }

        let (
            is_literal,
            is_collapsed_sum_literal,
            is_conditional,
            is_product,
            is_sum,
            scope,
            children,
            value,
        ) = {
            let node = self.get_node(node_id)?;
            (
                node.is_literal(),
                node.is_collapsed_sum_literal(),
                node.is_conditional(),
                node.is_product(),
                node.is_sum(),
                node.scope.clone(),
                node.children.clone(),
                node.value(),
            )
        };
        if !scope.contains(&var) || is_conditional {
            memo.insert(node_id, node_id);
            return Ok(node_id);
        }

        if is_literal {
            if !is_collapsed_sum_literal {
                memo.insert(node_id, node_id);
                return Ok(node_id);
            }
            let literal_value = value.ok_or_else(|| {
                PyRuntimeError::new_err("literal without value while undoing conjoin")
            })?;
            if literal_value.abs() - 1 != var {
                memo.insert(node_id, node_id);
                return Ok(node_id);
            }

            let positive = if literal_value > 0 {
                node_id
            } else {
                self.create_literal(var + 1)?
            };
            let negative = if literal_value < 0 {
                node_id
            } else {
                self.create_literal(-(var + 1))?
            };
            self.get_node_mut(positive)?.tot_flows = 0.0;
            self.get_node_mut(negative)?.tot_flows = 0.0;
            let sum = self.create_sum(
                vec![positive, negative],
                vec![var],
                vec![positive_weight, negative_weight],
                None,
                None,
            )?;
            new_sum_nodes.insert(sum);
            memo.insert(node_id, sum);
            return Ok(sum);
        }

        if is_product {
            let scoped_children = children
                .iter()
                .enumerate()
                .filter_map(|(idx, child)| {
                    self.get_node(*child)
                        .ok()
                        .filter(|node| !node.is_conditional() && node.scope.contains(&var))
                        .map(|_| (idx, *child))
                })
                .collect::<Vec<_>>();
            if scoped_children.len() != 1 {
                return Err(PyRuntimeError::new_err(format!(
                    "structured product must have exactly one child for merge variable {var}, found {}",
                    scoped_children.len()
                )));
            }
            let (idx, child) = scoped_children[0];
            let rewritten = self.reinflate_conjoined_literals_for_var(
                child,
                positive_weight,
                negative_weight,
                var,
                memo,
                new_sum_nodes,
            )?;
            if rewritten != child {
                self.replace_child(node_id, idx, rewritten)?;
            }
            memo.insert(node_id, node_id);
            return Ok(node_id);
        }

        if is_sum {
            if children.len() == 2
                && children.iter().all(|child| {
                    self.get_node(*child)
                        .map(|node| node.is_literal())
                        .unwrap_or(false)
                })
            {
                let mut values = children
                    .iter()
                    .filter_map(|child| self.get_node(*child).ok().and_then(Node::value))
                    .collect::<Vec<_>>();
                values.sort_unstable();
                if values == vec![-(var + 1), var + 1] {
                    memo.insert(node_id, node_id);
                    return Ok(node_id);
                }
            }
            for (idx, child) in children.iter().enumerate() {
                if !self.get_node(*child)?.scope.contains(&var) {
                    continue;
                }
                let rewritten = self.reinflate_conjoined_literals_for_var(
                    *child,
                    positive_weight,
                    negative_weight,
                    var,
                    memo,
                    new_sum_nodes,
                )?;
                if rewritten != *child {
                    self.replace_child(node_id, idx, rewritten)?;
                }
            }
            memo.insert(node_id, node_id);
            return Ok(node_id);
        }

        Err(PyRuntimeError::new_err(
            "unsupported node kind while undoing conjoin",
        ))
    }

    fn construct_mergeable_pairs(&self, node_id: i64) -> PyResult<Vec<(i64, i64, i64)>> {
        // Paper Algorithm 3, line 1: candidate siblings share a sum parent and
        // have identical contexts except for opposite assignments of X_k.
        let children = self.get_node(node_id)?.children.clone();
        let mut product_children: Vec<(i64, BTreeSet<i64>)> = Vec::new();

        for child_id in children {
            let node = self.get_node(child_id)?;
            if !node.is_product() {
                continue;
            }
            if !self.is_product_mergeable(child_id)? {
                continue;
            }
            if let NodeKind::Product {
                conditioned_on_valued,
                ..
            } = &node.kind
            {
                product_children.push((child_id, conditioned_on_valued.clone()));
            }
        }

        let mut set_index: HashMap<Vec<i64>, Vec<(usize, i64)>> = HashMap::new();
        for (idx, (child_id, conditions)) in product_children.iter().enumerate() {
            set_index
                .entry(conditions.iter().copied().collect())
                .or_default()
                .push((idx, *child_id));
        }

        let mut indexed_pairs: Vec<(usize, usize, i64, i64, i64)> = Vec::new();
        for (i, (left_id, left)) in product_children.iter().enumerate() {
            if left.is_empty() {
                continue;
            }

            let left_vec: Vec<i64> = left.iter().copied().collect();
            for (pos, val) in left_vec.iter().enumerate() {
                if left.contains(&(-*val)) {
                    continue;
                }

                let mut counterpart = left_vec.clone();
                counterpart[pos] = -*val;
                counterpart.sort();

                if let Some(matches) = set_index.get(&counterpart) {
                    for (j, right_id) in matches {
                        if *j <= i {
                            continue;
                        }

                        let mut diff = vec![*val, -*val];
                        diff.sort();
                        if self.mergeable_pairs_filter(&diff)? {
                            indexed_pairs.push((i, *j, *left_id, *right_id, val.abs() - 1));
                        }
                    }
                }
            }
        }

        indexed_pairs.sort_by_key(|(i, j, _, _, _)| (*i, *j));
        Ok(indexed_pairs
            .into_iter()
            .map(|(_, _, left_id, right_id, var)| (left_id, right_id, var))
            .collect())
    }

    fn normalized_merge_jd(
        &self,
        n1: i64,
        n2: i64,
        marginalize_var: i64,
        jd: f64,
    ) -> PyResult<f64> {
        // Implementation refinement to Paper Algorithm 3, line 1: the paper
        // writes the raw JD argmin, while the implementation divides by the
        // number of variables contributing to the comparison. This distinction
        // is recorded in docs/PSEUDOCODE_MAP.md.
        let effective_var_count =
            self.merge_jd_effective_var_count(n1, n2, marginalize_var)? as f64;
        Ok(jd / effective_var_count)
    }

    fn merge_jd_effective_var_count(
        &self,
        n1: i64,
        n2: i64,
        marginalize_var: i64,
    ) -> PyResult<usize> {
        let mut scope: BTreeSet<i64> = self.get_node(n1)?.scope.iter().copied().collect();
        scope.extend(self.get_node(n2)?.scope.iter().copied());
        scope.remove(&marginalize_var);
        Ok(scope.len().max(1))
    }

    fn compute_jd_var(
        &self,
        n1: i64,
        n2: i64,
        marginalize_var: i64,
        scratch: &mut JdScratch,
    ) -> PyResult<f64> {
        // Paper Section 3.4:
        // JD(P||Q) = 0.5 KL(P||Q) + 0.5 KL(Q||P), marginalizing X_k.
        let val_1 = self.compute_directional_div_var(n1, n2, marginalize_var, scratch)?;
        let val_2 = self.compute_directional_div_var(n2, n1, marginalize_var, scratch)?;

        Ok(0.5 * val_1 + 0.5 * val_2)
    }

    fn compute_directional_div_var(
        &self,
        n1: i64,
        n2: i64,
        marginalize_var: i64,
        scratch: &mut JdScratch,
    ) -> PyResult<f64> {
        let mar = self.inter_mar_var(n1, n2, marginalize_var, scratch)?;
        if mar < 1.0 - 1e-10 {
            Ok(f64::INFINITY)
        } else {
            self.inter_div_var(n1, n2, marginalize_var, scratch)
        }
    }

    fn inter_div_var(
        &self,
        n1: i64,
        n2: i64,
        marginalize_var: i64,
        scratch: &mut JdScratch,
    ) -> PyResult<f64> {
        let cache_key = (n1, n2, marginalize_var);
        if let Some(cached) = scratch.div_cache.get(&cache_key) {
            return Ok(*cached);
        }

        let node1 = self.get_node(n1)?;
        let node2 = self.get_node(n2)?;

        let both_fully_marginalized =
            Self::scope_is_subset_marginal_var(&node1.scope, marginalize_var)
                && Self::scope_is_subset_marginal_var(&node2.scope, marginalize_var);
        let val = if both_fully_marginalized {
            0.0
        } else if node1.is_literal() && !node1.is_conditional() {
            if !(node2.is_literal() && !node2.is_conditional()) {
                match self.inter_div_flattened_if_progress(
                    n1,
                    n2,
                    marginalize_var,
                    scratch,
                )? {
                    Some(div) => div,
                    None => {
                        return Err(PyRuntimeError::new_err(format!(
                            "inter_div literal mismatch: left={n1} scope={:?}, right={n2} scope={:?}",
                            node1.scope, node2.scope
                        )));
                    }
                }
            } else {
                0.0
            }
        } else if node1.is_product() {
            if !node2.is_product() {
                match self.inter_div_flattened_if_progress(
                    n1,
                    n2,
                    marginalize_var,
                    scratch,
                )? {
                    Some(div) => div,
                    None => return Err(PyRuntimeError::new_err("inter_div product mismatch")),
                }
            } else {
                let children_1 = self.get_non_conditional_children_cached(n1, scratch)?;
                let children_2 = self.get_non_conditional_children_cached(n2, scratch)?;
                if children_1.len() != children_2.len() {
                    match self.inter_div_flattened_if_progress(
                        n1,
                        n2,
                        marginalize_var,
                        scratch,
                    )? {
                        Some(div) => div,
                        None => {
                            return Err(PyRuntimeError::new_err(
                                "inter_div product arity mismatch",
                            ));
                        }
                    }
                } else {
                    let mut child_marginals = Vec::with_capacity(children_1.len());
                    for i in 0..children_1.len() {
                        child_marginals.push(self.inter_mar_var(
                            children_1[i],
                            children_2[i],
                            marginalize_var,
                            scratch,
                        )?);
                    }

                    let mut div = 0.0;
                    for i in 0..children_1.len() {
                        let mut prod = 1.0;
                        for j in 0..children_2.len() {
                            if i != j {
                                prod *= child_marginals[j];
                            }
                        }

                        div += self.inter_div_var(
                            children_1[i],
                            children_2[i],
                            marginalize_var,
                            scratch,
                        )? * prod;
                    }
                    if div.is_nan() {
                        return Err(PyRuntimeError::new_err("inter_div produced NaN"));
                    }
                    div
                }
            }
        } else if node1.is_sum() {
            if !node2.is_sum() {
                match self.inter_div_flattened_if_progress(
                    n1,
                    n2,
                    marginalize_var,
                    scratch,
                )? {
                    Some(div) => div,
                    None => {
                        return Err(PyRuntimeError::new_err(format!(
                            "inter_div sum mismatch: left={n1} scope={:?}, right={n2} scope={:?}",
                            node1.scope, node2.scope
                        )));
                    }
                }
            } else {
                let scope1: BTreeSet<i64> = node1.scope.iter().copied().collect();
                let scope2: BTreeSet<i64> = node2.scope.iter().copied().collect();
                if scope1 != scope2 {
                    return Err(PyRuntimeError::new_err("inter_div scope mismatch"));
                }
                if Self::scope_is_subset_marginal_var(&node1.scope, marginalize_var) {
                    0.0
                } else {
                    let n1_flat = self.construct_flat_sum_node_cached(n1, scratch)?;
                    let n2_flat = self.construct_flat_sum_node_cached(n2, scratch)?;
                    let n1_children = &n1_flat.0;
                    let n1_weights = &n1_flat.1;
                    let n2_children = &n2_flat.0;
                    let n2_weights = &n2_flat.1;
                    let mut div: f64 = 0.0;
                    for i in 0..n1_children.len() {
                        for j in 0..n2_children.len() {
                            let t1 = self.inter_div_var(
                                n1_children[i],
                                n2_children[j],
                                marginalize_var,
                                scratch,
                            )?;
                            let mar = self.inter_mar_var(
                                n1_children[i],
                                n2_children[j],
                                marginalize_var,
                                scratch,
                            )?;
                            let t2 = (n1_weights[i].ln() - n2_weights[j].ln()) * mar;
                            div += n1_weights[i] * (t1 + t2);
                        }
                    }
                    if div.is_nan() {
                        return Err(PyRuntimeError::new_err("inter_div sum produced NaN"));
                    }
                    div
                }
            }
        } else {
            return Err(PyRuntimeError::new_err(
                "Unsupported node kind in inter_div",
            ));
        };

        scratch.div_cache.insert(cache_key, val);
        Ok(val)
    }

    fn inter_mar_var(
        &self,
        n1: i64,
        n2: i64,
        marginalize_var: i64,
        scratch: &mut JdScratch,
    ) -> PyResult<f64> {
        let cache_key = (n1, n2, marginalize_var);
        if let Some(cached) = scratch.mar_cache.get(&cache_key) {
            return Ok(*cached);
        }

        let node1 = self.get_node(n1)?;
        let node2 = self.get_node(n2)?;

        let both_fully_marginalized =
            Self::scope_is_subset_marginal_var(&node1.scope, marginalize_var)
                && Self::scope_is_subset_marginal_var(&node2.scope, marginalize_var);
        let val = if both_fully_marginalized {
            1.0
        } else if node1.is_literal() && !node1.is_conditional() {
            if !(node2.is_literal() && !node2.is_conditional()) {
                match self.inter_mar_flattened_if_progress(
                    n1,
                    n2,
                    marginalize_var,
                    scratch,
                )? {
                    Some(mar) => mar,
                    None => {
                        return Err(PyRuntimeError::new_err(format!(
                            "inter_mar literal mismatch: left={n1} scope={:?}, right={n2} scope={:?}",
                            node1.scope, node2.scope
                        )));
                    }
                }
            } else {
                if node1.value() == node2.value() {
                    1.0
                } else {
                    0.0
                }
            }
        } else if node1.is_product() {
            if !node2.is_product() {
                match self.inter_mar_flattened_if_progress(
                    n1,
                    n2,
                    marginalize_var,
                    scratch,
                )? {
                    Some(mar) => mar,
                    None => return Err(PyRuntimeError::new_err("inter_mar product mismatch")),
                }
            } else {
                let children_1 = self.get_non_conditional_children_cached(n1, scratch)?;
                let children_2 = self.get_non_conditional_children_cached(n2, scratch)?;
                if children_1.len() != children_2.len() {
                    match self.inter_mar_flattened_if_progress(
                        n1,
                        n2,
                        marginalize_var,
                        scratch,
                    )? {
                        Some(mar) => mar,
                        None => {
                            return Err(PyRuntimeError::new_err(
                                "inter_mar product arity mismatch",
                            ));
                        }
                    }
                } else {
                    let mut prod = 1.0;
                    for i in 0..children_1.len() {
                        prod *= self.inter_mar_var(
                            children_1[i],
                            children_2[i],
                            marginalize_var,
                            scratch,
                        )?;
                        if prod == 0.0 {
                            break;
                        }
                    }
                    prod
                }
            }
        } else if node1.is_sum() {
            if !node2.is_sum() {
                match self.inter_mar_flattened_if_progress(
                    n1,
                    n2,
                    marginalize_var,
                    scratch,
                )? {
                    Some(mar) => mar,
                    None => {
                        return Err(PyRuntimeError::new_err(format!(
                            "inter_mar sum mismatch: left={n1} scope={:?}, right={n2} scope={:?}",
                            node1.scope, node2.scope
                        )));
                    }
                }
            } else {
                if Self::scope_is_subset_marginal_var(&node1.scope, marginalize_var) {
                    1.0
                } else {
                    let n1_flat = self.construct_flat_sum_node_cached(n1, scratch)?;
                    let n2_flat = self.construct_flat_sum_node_cached(n2, scratch)?;
                    let n1_children = &n1_flat.0;
                    let n1_weights = &n1_flat.1;
                    let n2_children = &n2_flat.0;
                    let mut mar = 0.0;
                    for i in 0..n1_children.len() {
                        for j in 0..n2_children.len() {
                            mar += n1_weights[i]
                                * self.inter_mar_var(
                                    n1_children[i],
                                    n2_children[j],
                                    marginalize_var,
                                    scratch,
                                )?;
                        }
                    }
                    mar
                }
            }
        } else {
            return Err(PyRuntimeError::new_err(
                "Unsupported node kind in inter_mar",
            ));
        };

        scratch.mar_cache.insert(cache_key, val);
        Ok(val)
    }

    fn inter_div_flattened_if_progress(
        &self,
        n1: i64,
        n2: i64,
        marginalize_var: i64,
        scratch: &mut JdScratch,
    ) -> PyResult<Option<f64>> {
        if !self.nodes_have_same_scope(n1, n2)? {
            return Ok(None);
        }
        let n1_flat = self.construct_flat_sum_node_cached(n1, scratch)?;
        let n2_flat = self.construct_flat_sum_node_cached(n2, scratch)?;
        if Self::flat_representation_is_identity(n1, &n1_flat)
            && Self::flat_representation_is_identity(n2, &n2_flat)
        {
            return Ok(None);
        }

        let mut div = 0.0;
        for i in 0..n1_flat.0.len() {
            for j in 0..n2_flat.0.len() {
                let mar = self.inter_mar_var(
                    n1_flat.0[i],
                    n2_flat.0[j],
                    marginalize_var,
                    scratch,
                )?;
                div += n1_flat.1[i]
                    * (self.inter_div_var(
                        n1_flat.0[i],
                        n2_flat.0[j],
                        marginalize_var,
                        scratch,
                    )? + (n1_flat.1[i].ln() - n2_flat.1[j].ln()) * mar);
            }
        }
        if div.is_nan() {
            return Err(PyRuntimeError::new_err(
                "inter_div flattened mixture produced NaN",
            ));
        }
        Ok(Some(div))
    }

    fn inter_mar_flattened_if_progress(
        &self,
        n1: i64,
        n2: i64,
        marginalize_var: i64,
        scratch: &mut JdScratch,
    ) -> PyResult<Option<f64>> {
        if !self.nodes_have_same_scope(n1, n2)? {
            return Ok(None);
        }
        let n1_flat = self.construct_flat_sum_node_cached(n1, scratch)?;
        let n2_flat = self.construct_flat_sum_node_cached(n2, scratch)?;
        if Self::flat_representation_is_identity(n1, &n1_flat)
            && Self::flat_representation_is_identity(n2, &n2_flat)
        {
            return Ok(None);
        }

        let mut mar = 0.0;
        for i in 0..n1_flat.0.len() {
            for j in 0..n2_flat.0.len() {
                mar += n1_flat.1[i]
                    * self.inter_mar_var(
                        n1_flat.0[i],
                        n2_flat.0[j],
                        marginalize_var,
                        scratch,
                    )?;
            }
        }
        Ok(Some(mar))
    }

    fn nodes_have_same_scope(&self, n1: i64, n2: i64) -> PyResult<bool> {
        let scope1 = self
            .get_node(n1)?
            .scope
            .iter()
            .copied()
            .collect::<BTreeSet<_>>();
        let scope2 = self
            .get_node(n2)?
            .scope
            .iter()
            .copied()
            .collect::<BTreeSet<_>>();
        Ok(scope1 == scope2)
    }

    fn flat_representation_is_identity(
        node_id: i64,
        flat: &(Vec<i64>, Vec<f64>),
    ) -> bool {
        flat.0.len() == 1
            && flat.1.len() == 1
            && flat.0[0] == node_id
            && (flat.1[0] - 1.0).abs() <= f64::EPSILON
    }

    #[inline]
    fn scope_is_subset_marginal_var(scope: &[i64], marginalize_var: i64) -> bool {
        scope.iter().all(|v| *v == marginalize_var)
    }

    #[inline]
    fn construct_flat_sum_node_cached(
        &self,
        node_id: i64,
        scratch: &mut JdScratch,
    ) -> PyResult<Arc<(Vec<i64>, Vec<f64>)>> {
        if let Some(cached) = scratch.flat_sum_cache.get(&node_id) {
            return Ok(Arc::clone(cached));
        }
        let flat = Arc::new(self.construct_flat_sum_node(node_id)?);
        scratch
            .flat_sum_cache
            .insert(node_id, Arc::clone(&flat));
        Ok(flat)
    }

    fn get_non_conditional_children_cached(
        &self,
        node_id: i64,
        scratch: &mut JdScratch,
    ) -> PyResult<Arc<Vec<i64>>> {
        if let Some(cached) = scratch.non_conditional_children_cache.get(&node_id) {
            return Ok(Arc::clone(cached));
        }
        let children = Arc::new(self.get_non_conditional_children(node_id)?);
        scratch
            .non_conditional_children_cache
            .insert(node_id, Arc::clone(&children));
        Ok(children)
    }

    fn construct_flat_sum_node(&self, node_id: i64) -> PyResult<(Vec<i64>, Vec<f64>)> {
        let mut child_list = Vec::new();
        let mut weight_list = Vec::new();
        self.construct_flat_sum_node_helper(node_id, 1.0, &mut child_list, &mut weight_list)?;
        Ok((child_list, weight_list))
    }

    fn construct_flat_sum_node_helper(
        &self,
        node_id: i64,
        w: f64,
        child_list: &mut Vec<i64>,
        weight_list: &mut Vec<f64>,
    ) -> PyResult<()> {
        let n = self.get_node(node_id)?;
        if n.is_literal() {
            child_list.push(node_id);
            weight_list.push(w);
        } else if n.is_product() {
            if let NodeKind::Product { scope_split, .. } = &n.kind {
                if scope_split.len() > 1 {
                    child_list.push(node_id);
                    weight_list.push(w);
                } else {
                    let structural_children = n
                        .children
                        .iter()
                        .copied()
                        .filter(|child| {
                            self.get_node(*child)
                                .map(|node| !node.is_conditional())
                                .unwrap_or(false)
                        })
                        .collect::<Vec<_>>();
                    if structural_children.len() != 1 {
                        return Err(PyRuntimeError::new_err(format!(
                            "transparent product {node_id} must have exactly one structural child, found {}",
                            structural_children.len()
                        )));
                    }
                    self.construct_flat_sum_node_helper(
                        structural_children[0],
                        w,
                        child_list,
                        weight_list,
                    )?;
                }
            }
        } else if n.is_sum() {
            if let NodeKind::Sum { weights, .. } = &n.kind {
                for (i, c) in n.children.iter().enumerate() {
                    let new_w = w * weights[i];
                    if new_w != 0.0 {
                        self.construct_flat_sum_node_helper(*c, new_w, child_list, weight_list)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn count_nodes_helper(&self, node_id: i64, visited: &mut HashSet<i64>) -> PyResult<usize> {
        if visited.contains(&node_id) {
            return Ok(0);
        }
        visited.insert(node_id);

        let node = self.get_node(node_id)?;
        if node.is_conditional() || node.is_literal() {
            return Ok(1);
        }

        let mut count = 0usize;
        for child in &node.children {
            count += self.count_nodes_helper(*child, visited)?;
        }
        Ok(count)
    }

    fn count_parameters_from_node(&self, node_id: i64) -> PyResult<usize> {
        let mut visited = HashSet::new();
        self.count_parameters_helper(node_id, &mut visited)
    }

    fn count_parameters_helper(
        &self,
        node_id: i64,
        visited: &mut HashSet<i64>,
    ) -> PyResult<usize> {
        if visited.contains(&node_id) {
            return Ok(0);
        }
        visited.insert(node_id);

        let children = self.get_node(node_id)?.children.clone();
        let mut count = self.node_parameter_contribution(node_id)?;

        for child in children {
            count += self.count_parameters_helper(child, visited)?;
        }
        Ok(count)
    }

    fn get_non_conditional_children(&self, node_id: i64) -> PyResult<Vec<i64>> {
        let node = self.get_node(node_id)?;
        Ok(node
            .children
            .iter()
            .copied()
            .filter(|c| {
                self.get_node(*c)
                    .map(|x| !x.is_conditional())
                    .unwrap_or(false)
            })
            .collect())
    }

    fn remove_condition_from_subgraph(
        &mut self,
        node_id: i64,
        value: i64,
        visited: &mut HashSet<i64>,
    ) -> PyResult<()> {
        if !visited.insert(node_id) {
            return Ok(());
        }

        if self.get_node(node_id)?.is_product() {
            let children = self.get_node(node_id)?.children.clone();
            let mut conditional_idxs = Vec::new();
            for (i, child_id) in children.iter().enumerate() {
                let child = self.get_node(*child_id)?;
                if child.is_conditional() && child.value() == Some(value) {
                    conditional_idxs.push(i);
                }
            }
            for idx in conditional_idxs.into_iter().rev() {
                let _ = self.remove_child_at(node_id, idx)?;
            }

            let var = value.abs() - 1;
            let node = self.get_node_mut(node_id)?;
            if let NodeKind::Product {
                conditioned_on,
                conditioned_on_valued,
                ..
            } = &mut node.kind
            {
                conditioned_on.remove(&var);
                conditioned_on_valued.remove(&value);
                conditioned_on_valued.remove(&(-value));
            }
        }

        let children = self.get_node(node_id)?.children.clone();
        for child in children {
            self.remove_condition_from_subgraph(child, value, visited)?;
        }
        Ok(())
    }

    fn create_literal(&mut self, value: i64) -> PyResult<i64> {
        let id = self.next_id();
        let scope = vec![value.abs() - 1];
        let node = Node {
            id,
            scope,
            children: Vec::new(),
            parents: Vec::new(),
            tot_flows: 0.0,
            kind: NodeKind::Literal {
                value,
                collapsed_from_sum: false,
            },
        };
        self.insert_node(node);
        Ok(id)
    }

    fn create_collapsed_sum_literal(&mut self, value: i64, tot_flows: f64) -> PyResult<i64> {
        let id = self.next_id();
        let node = Node {
            id,
            scope: vec![value.abs() - 1],
            children: Vec::new(),
            parents: Vec::new(),
            tot_flows,
            kind: NodeKind::Literal {
                value,
                collapsed_from_sum: true,
            },
        };
        self.insert_node(node);
        Ok(id)
    }

    fn create_product(
        &mut self,
        children: Vec<i64>,
        mut scope: Vec<i64>,
        flows: Option<Vec<f64>>,
        scope_split: Option<Vec<Vec<i64>>>,
        iteration: f64,
    ) -> PyResult<i64> {
        scope.sort();
        scope.dedup();

        let flow_vec = flows.unwrap_or_else(|| vec![0.0; children.len()]);
        let tot = flow_vec.iter().sum();

        let id = self.next_id();
        let node = Node {
            id,
            scope: scope.clone(),
            children: children.clone(),
            parents: Vec::new(),
            tot_flows: tot,
            kind: NodeKind::Product {
                flows: flow_vec,
                scope_split: scope_split.unwrap_or_else(|| vec![scope]),
                conditioned_on: BTreeSet::new(),
                conditioned_on_valued: BTreeSet::new(),
                created_at_iteration: iteration,
                splits_scope: false,
            },
        };
        self.insert_node(node);
        Ok(id)
    }

    fn create_sum(
        &mut self,
        children: Vec<i64>,
        mut scope: Vec<i64>,
        mut weights: Vec<f64>,
        flows: Option<Vec<f64>>,
        mask_mi_matrix: Option<Vec<Vec<i64>>>,
    ) -> PyResult<i64> {
        scope.sort();
        scope.dedup();

        let wsum: f64 = weights.iter().sum();
        if wsum != 0.0 {
            for w in weights.iter_mut() {
                *w /= wsum;
            }
        }

        let has_initial_flows = flows.is_some();
        let flow_vec = flows.unwrap_or_else(|| vec![0.0; weights.len()]);
        let tot = flow_vec.iter().sum();

        let child_scope_split = if let Some(first) = children.first() {
            let c = self.get_node(*first)?;
            if let NodeKind::Product { scope_split, .. } = &c.kind {
                Some(scope_split.clone())
            } else {
                None
            }
        } else {
            None
        };

        let mask = if let Some(mask) = mask_mi_matrix {
            mask
        } else {
            let n = scope.len();
            let mut m = vec![vec![1i64; n]; n];
            if let Some(scope_split) = &child_scope_split {
                for child_scope in scope_split {
                    for var1 in child_scope {
                        for var2 in child_scope {
                            if let (Some(idx1), Some(idx2)) = (
                                scope.iter().position(|x| x == var1),
                                scope.iter().position(|x| x == var2),
                            ) {
                                m[idx1][idx2] = 0;
                                m[idx2][idx1] = 0;
                            }
                        }
                    }
                }
            }
            m
        };

        let id = self.next_id();
        let n_children = children.len();
        let n_scope = scope.len();
        let node = Node {
            id,
            scope: scope.clone(),
            children: children.clone(),
            parents: Vec::new(),
            tot_flows: tot,
            kind: NodeKind::Sum {
                weights,
                flows: flow_vec.clone(),
                stats_count: if has_initial_flows { tot } else { 0.0 },
                marginal_count: vec![0.0; n_scope],
                joint_count: vec![vec![0.0; n_scope]; n_scope],
                edge_stats_count: if has_initial_flows {
                    flow_vec
                } else {
                    vec![0.0; n_children]
                },
                edge_marginal_count: vec![vec![0.0; n_scope]; n_children],
                edge_joint_count: vec![vec![vec![0.0; n_scope]; n_scope]; n_children],
                edge_var_error_sum: vec![vec![0.0; n_scope]; n_children],
                edge_var_error_count: vec![0.0; n_children],
                merged_at_iteration: f64::NEG_INFINITY,
                child_scope_split,
                mask_mi_matrix: mask,
            },
        };
        self.insert_node(node);
        Ok(id)
    }

    fn clone_node_shallow_from_plan(
        &mut self,
        plan: &TraversalPlanCache,
        node_id: i64,
    ) -> PyResult<i64> {
        let new_id = self.next_id();
        let cloned = {
            if let Some(slot) = plan.slot_for_node(node_id) {
                let node = self.get_node_by_slot(plan, slot)?;
                if node.id == node_id {
                    node.clone_shallow(new_id)
                } else {
                    self.get_node(node_id)?.clone_shallow(new_id)
                }
            } else {
                self.get_node(node_id)?.clone_shallow(new_id)
            }
        };
        self.nodes.insert(new_id, cloned);
        Ok(new_id)
    }

    fn ensure_sum_edge_statistics_shape(&mut self, node_id: i64) -> PyResult<()> {
        let (n_children, n_scope) = {
            let node = self.get_node(node_id)?;
            (node.children.len(), node.scope.len())
        };
        let node = self.get_node_mut(node_id)?;
        if let NodeKind::Sum {
            edge_stats_count,
            edge_marginal_count,
            edge_joint_count,
            edge_var_error_sum,
            edge_var_error_count,
            ..
        } = &mut node.kind
        {
            let shape_matches = edge_stats_count.len() == n_children
                && edge_marginal_count.len() == n_children
                && edge_joint_count.len() == n_children
                && edge_var_error_sum.len() == n_children
                && edge_var_error_count.len() == n_children
                && edge_marginal_count
                    .first()
                    .map(|row| row.len() == n_scope)
                    .unwrap_or(n_children == 0)
                && edge_marginal_count
                    .last()
                    .map(|row| row.len() == n_scope)
                    .unwrap_or(n_children == 0)
                && edge_var_error_sum
                    .first()
                    .map(|row| row.len() == n_scope)
                    .unwrap_or(n_children == 0)
                && edge_var_error_sum
                    .last()
                    .map(|row| row.len() == n_scope)
                    .unwrap_or(n_children == 0)
                && edge_joint_count
                    .first()
                    .map(|mat| {
                        mat.len() == n_scope
                            && mat
                                .first()
                                .map(|row| row.len() == n_scope)
                                .unwrap_or(n_scope == 0)
                            && mat
                                .last()
                                .map(|row| row.len() == n_scope)
                                .unwrap_or(n_scope == 0)
                    })
                    .unwrap_or(n_children == 0)
                && edge_joint_count
                    .last()
                    .map(|mat| {
                        mat.len() == n_scope
                            && mat
                                .first()
                                .map(|row| row.len() == n_scope)
                                .unwrap_or(n_scope == 0)
                            && mat
                                .last()
                                .map(|row| row.len() == n_scope)
                                .unwrap_or(n_scope == 0)
                    })
                    .unwrap_or(n_children == 0);
            if shape_matches {
                return Ok(());
            }

            edge_stats_count.resize(n_children, 0.0);

            edge_marginal_count.resize_with(n_children, || vec![0.0; n_scope]);
            for row in edge_marginal_count.iter_mut() {
                row.resize(n_scope, 0.0);
            }

            edge_joint_count.resize_with(n_children, || vec![vec![0.0; n_scope]; n_scope]);
            for mat in edge_joint_count.iter_mut() {
                mat.resize_with(n_scope, || vec![0.0; n_scope]);
                for row in mat.iter_mut() {
                    row.resize(n_scope, 0.0);
                }
            }

            edge_var_error_sum.resize_with(n_children, || vec![0.0; n_scope]);
            for row in edge_var_error_sum.iter_mut() {
                row.resize(n_scope, 0.0);
            }
            edge_var_error_count.resize(n_children, 0.0);
            Ok(())
        } else {
            Err(PyTypeError::new_err("ensure_sum_edge_statistics_shape on non-sum"))
        }
    }

    fn ensure_sum_node_statistics_shape(&mut self, node_id: i64) -> PyResult<()> {
        let scope_len = self.get_node(node_id)?.scope.len();
        let node = self.get_node_mut(node_id)?;
        if let NodeKind::Sum {
            marginal_count,
            joint_count,
            ..
        } = &mut node.kind
        {
            if marginal_count.len() != scope_len {
                marginal_count.resize(scope_len, 0.0);
            }
            if joint_count.len() != scope_len {
                joint_count.resize_with(scope_len, || vec![0.0; scope_len]);
            }
            for row in joint_count.iter_mut() {
                if row.len() != scope_len {
                    row.resize(scope_len, 0.0);
                }
            }
            Ok(())
        } else {
            Err(PyTypeError::new_err("ensure_sum_node_statistics_shape on non-sum"))
        }
    }

    fn ensure_sum_all_statistics_shape(&mut self, node_id: i64) -> PyResult<()> {
        self.ensure_sum_node_statistics_shape(node_id)?;
        self.ensure_sum_edge_statistics_shape(node_id)
    }

    fn build_sum_mask_mi_matrix(
        scope: &[i64],
        child_scope_split: Option<&Vec<Vec<i64>>>,
    ) -> Vec<Vec<i64>> {
        let n = scope.len();
        let mut mask = vec![vec![1i64; n]; n];
        let scope_index: HashMap<i64, usize> = scope
            .iter()
            .copied()
            .enumerate()
            .map(|(idx, var)| (var, idx))
            .collect();
        if let Some(scope_split) = child_scope_split {
            for child_scope in scope_split {
                for var1 in child_scope {
                    for var2 in child_scope {
                        if let (Some(idx1), Some(idx2)) =
                            (scope_index.get(var1), scope_index.get(var2))
                        {
                            mask[*idx1][*idx2] = 0;
                            mask[*idx2][*idx1] = 0;
                        }
                    }
                }
            }
        }
        mask
    }

    fn ensure_sum_mask_mi_matrix_shape(&mut self, node_id: i64) -> PyResult<()> {
        let (scope, child_scope_split, needs_rebuild) = {
            let node = self.get_node(node_id)?;
            match &node.kind {
                NodeKind::Sum {
                    child_scope_split,
                    mask_mi_matrix,
                    ..
                } => {
                    let scope_len = node.scope.len();
                    let shape_matches = mask_mi_matrix.len() == scope_len
                        && mask_mi_matrix
                            .first()
                            .map(|row| row.len() == scope_len)
                            .unwrap_or(scope_len == 0)
                        && mask_mi_matrix
                            .last()
                            .map(|row| row.len() == scope_len)
                            .unwrap_or(scope_len == 0);
                    (
                        node.scope.clone(),
                        child_scope_split.clone(),
                        !shape_matches,
                    )
                }
                _ => {
                    return Err(PyTypeError::new_err(
                        "ensure_sum_mask_mi_matrix_shape on non-sum",
                    ));
                }
            }
        };

        if !needs_rebuild {
            return Ok(());
        }

        let rebuilt = Self::build_sum_mask_mi_matrix(&scope, child_scope_split.as_ref());
        let node = self.get_node_mut(node_id)?;
        if let NodeKind::Sum { mask_mi_matrix, .. } = &mut node.kind {
            *mask_mi_matrix = rebuilt;
            Ok(())
        } else {
            Err(PyTypeError::new_err(
                "ensure_sum_mask_mi_matrix_shape on non-sum",
            ))
        }
    }

    fn reset_sum_marginal_counts(&mut self, node_id: i64) -> PyResult<()> {
        let (scope_len, children_len) = {
            let node = self.get_node(node_id)?;
            (node.scope.len(), node.children.len())
        };
        let node = self.get_node_mut(node_id)?;
        if let NodeKind::Sum {
            flows,
            stats_count,
            marginal_count,
            joint_count,
            edge_stats_count,
            edge_marginal_count,
            edge_joint_count,
            edge_var_error_sum,
            edge_var_error_count,
            ..
        } = &mut node.kind
        {
            *stats_count = 0.0;
            *marginal_count = vec![0.0; scope_len];
            *joint_count = vec![vec![0.0; scope_len]; scope_len];
            *edge_stats_count = vec![0.0; children_len];
            *edge_marginal_count = vec![vec![0.0; scope_len]; children_len];
            *edge_joint_count = vec![vec![vec![0.0; scope_len]; scope_len]; children_len];
            *edge_var_error_sum = vec![vec![0.0; scope_len]; children_len];
            *edge_var_error_count = vec![0.0; children_len];
            *flows = edge_stats_count.clone();
            node.tot_flows = 0.0;
            Ok(())
        } else {
            Err(PyTypeError::new_err("reset_sum_marginal_counts on non-sum"))
        }
    }

    fn set_product_splits_scope(&mut self, node_id: i64, flag: bool) -> PyResult<()> {
        let node = self.get_node_mut(node_id)?;
        if let NodeKind::Product { splits_scope, .. } = &mut node.kind {
            *splits_scope = flag;
            Ok(())
        } else {
            Err(PyTypeError::new_err("set_product_splits_scope on non-product"))
        }
    }

    fn build_from_vtree(
        &mut self,
        vtree: &RustVTree,
        vtree_node: i64,
        clt_initialization: bool,
    ) -> PyResult<i64> {
        // Paper Section 3.1: compile the selected vtree into the initial
        // circuit, optionally using the CLT-shaped construction.
        if clt_initialization {
            let roots = self.build_from_vtree_clt(vtree, vtree_node, 1)?;
            roots
                .first()
                .copied()
                .ok_or_else(|| PyRuntimeError::new_err("CLT vtree builder returned no roots"))
        } else {
            self.build_from_vtree_legacy(vtree, vtree_node)
        }
    }

    fn build_from_vtree_clt(
        &mut self,
        vtree: &RustVTree,
        vtree_node: i64,
        n_sum_nodes: usize,
    ) -> PyResult<Vec<i64>> {
        // Paper Section 3.1 CLT construction for both random-vtree + CLT and
        // the data-dependent Chow--Liu/Jordan-center vtree.
        let node = vtree
            .nodes
            .get(&vtree_node)
            .ok_or_else(|| PyValueError::new_err("Invalid vtree node"))?;

        match &node.kind {
            VTreeNodeKind::Outer { var } => {
                let mut out = Vec::with_capacity(n_sum_nodes);
                for _ in 0..n_sum_nodes {
                    let literal_pos = self.create_literal(*var)?;
                    let literal_neg = self.create_literal(-(*var))?;
                    let scope = self.get_node(literal_pos)?.scope.clone();
                    let sum = self.create_sum(
                        vec![literal_pos, literal_neg],
                        scope,
                        vec![0.5, 0.5],
                        None,
                        None,
                    )?;
                    out.push(sum);
                }
                Ok(out)
            }
            VTreeNodeKind::Inner { children } => {
                let mut outer_children = Vec::new();
                let mut inner_children = Vec::new();
                for child in children {
                    let c = vtree
                        .nodes
                        .get(child)
                        .ok_or_else(|| PyValueError::new_err("Invalid child vtree node"))?;
                    if matches!(c.kind, VTreeNodeKind::Outer { .. }) {
                        outer_children.push(*child);
                    } else {
                        inner_children.push(*child);
                    }
                }

                if inner_children.is_empty() {
                    // The data-CLT vtree represents a terminal CLT variable as
                    // a unary inner node around its variable leaf.  Strudel's
                    // `compile_true_nodes` returns the Bernoulli sums directly;
                    // wrapping each one in Product -> unary Sum adds one
                    // learned weight per conditional component.
                    if children.len() == 1 {
                        return self.build_from_vtree_clt(
                            vtree,
                            children[0],
                            n_sum_nodes,
                        );
                    }

                    let mut output = Vec::with_capacity(n_sum_nodes);
                    for _ in 0..n_sum_nodes {
                        let mut sum_nodes = Vec::new();
                        for child in children {
                            let c = vtree
                                .nodes
                                .get(child)
                                .ok_or_else(|| PyValueError::new_err("Invalid child vtree node"))?;
                            let VTreeNodeKind::Outer { var } = c.kind else {
                                return Err(PyRuntimeError::new_err(
                                    "Expected outer child in CLT leaf group",
                                ));
                            };
                            let literal_pos = self.create_literal(var)?;
                            let literal_neg = self.create_literal(-var)?;
                            let scope = self.get_node(literal_pos)?.scope.clone();
                            let sum = self.create_sum(
                                vec![literal_pos, literal_neg],
                                scope,
                                vec![0.5, 0.5],
                                None,
                                None,
                            )?;
                            sum_nodes.push(sum);
                        }

                        let mut joined_scope_list = Vec::new();
                        for sum in &sum_nodes {
                            let mut scope = self.get_node(*sum)?.scope.clone();
                            scope.sort();
                            joined_scope_list.push(scope);
                        }
                        let mut joined_scope: Vec<i64> =
                            joined_scope_list.iter().flat_map(|x| x.clone()).collect();
                        joined_scope.sort();
                        let prod = self.create_product(
                            sum_nodes,
                            joined_scope.clone(),
                            None,
                            Some(joined_scope_list),
                            f64::NEG_INFINITY,
                        )?;
                        self.set_product_splits_scope(prod, true)?;
                        let sum = self.create_sum(vec![prod], joined_scope, vec![1.0], None, None)?;
                        output.push(sum);
                    }
                    return Ok(output);
                }

                if outer_children.is_empty() {
                    let mut child_sum_nodes_list = Vec::new();
                    let mut joined_scope_list = Vec::new();
                    for child in children {
                        let sums = self.build_from_vtree_clt(vtree, *child, n_sum_nodes)?;
                        let mut scope = self.get_node(sums[0])?.scope.clone();
                        scope.sort();
                        joined_scope_list.push(scope);
                        child_sum_nodes_list.push(sums);
                    }

                    let mut joined_scope: Vec<i64> =
                        joined_scope_list.iter().flat_map(|x| x.clone()).collect();
                    joined_scope.sort();
                    let mut output = Vec::with_capacity(n_sum_nodes);
                    for i in 0..n_sum_nodes {
                        let children_for_prod = child_sum_nodes_list
                            .iter()
                            .map(|nodes| nodes[i])
                            .collect::<Vec<i64>>();
                        let prod = self.create_product(
                            children_for_prod,
                            joined_scope.clone(),
                            None,
                            Some(joined_scope_list.clone()),
                            f64::NEG_INFINITY,
                        )?;
                        self.set_product_splits_scope(prod, true)?;
                        let sum =
                            self.create_sum(vec![prod], joined_scope.clone(), vec![1.0], None, None)?;
                        output.push(sum);
                    }
                    return Ok(output);
                }

                if outer_children.len() != 1 || inner_children.len() != 1 {
                    return Err(PyRuntimeError::new_err(
                        "Expected exactly one outer and one inner child for CLT mixed node",
                    ));
                }

                let conditioning_value = match vtree
                    .nodes
                    .get(&outer_children[0])
                    .ok_or_else(|| PyValueError::new_err("Invalid outer child"))?
                    .kind
                {
                    VTreeNodeKind::Outer { var } => var,
                    _ => unreachable!(),
                };
                let child_sum_nodes = self.build_from_vtree_clt(vtree, inner_children[0], 2)?;
                if child_sum_nodes.len() != 2 {
                    return Err(PyRuntimeError::new_err(
                        "CLT decision node requires two conditional subcircuits",
                    ));
                }

                // Match ProbabilisticCircuits.compile_sdd_from_clt exactly:
                // canonical signed literals are the primes, the two child
                // circuits are the subs, and one binary sum owns the two
                // product elements.  In particular, there is no Bernoulli sum
                // around an already fixed prime and no unary sum/product
                // wrapper around an element.
                let positive_literal = self.create_literal(conditioning_value)?;
                let negative_literal = self.create_literal(-conditioning_value)?;
                let mut output = Vec::with_capacity(n_sum_nodes);
                for _ in 0..n_sum_nodes {
                    let mut output_prod_nodes = Vec::with_capacity(2);
                    for (literal, child_sum) in [positive_literal, negative_literal]
                        .iter()
                        .zip(child_sum_nodes.iter())
                    {
                        let mut joint_scope_list = vec![
                            self.get_node(*literal)?.scope.clone(),
                            self.get_node(*child_sum)?.scope.clone(),
                        ];
                        for scope in joint_scope_list.iter_mut() {
                            scope.sort();
                        }
                        let mut joint_scope: Vec<i64> = joint_scope_list
                            .iter()
                            .flat_map(|child_scope| child_scope.clone())
                            .collect();
                        joint_scope.sort();

                        let prod = self.create_product(
                            vec![*literal, *child_sum],
                            joint_scope,
                            None,
                            Some(joint_scope_list),
                            f64::NEG_INFINITY,
                        )?;
                        self.set_product_splits_scope(prod, true)?;
                        // This cache mirrors Strudel's structural fact that a
                        // product containing only +X or -X cannot be split on
                        // X.  It is deliberately not merge provenance and
                        // therefore does not enter `conditioned_on_valued`.
                        if let NodeKind::Product { conditioned_on, .. } =
                            &mut self.get_node_mut(prod)?.kind
                        {
                            conditioned_on.insert(conditioning_value.abs() - 1);
                        }
                        output_prod_nodes.push(prod);
                    }

                    let mut scope = self.get_node(output_prod_nodes[0])?.scope.clone();
                    scope.sort();
                    let sum = self.create_sum(
                        output_prod_nodes,
                        scope,
                        vec![0.5, 0.5],
                        None,
                        None,
                    )?;
                    output.push(sum);
                }
                Ok(output)
            }
        }
    }

    fn build_from_vtree_legacy(&mut self, vtree: &RustVTree, vtree_node: i64) -> PyResult<i64> {
        let node = vtree
            .nodes
            .get(&vtree_node)
            .ok_or_else(|| PyValueError::new_err("Invalid vtree node"))?;

        match &node.kind {
            VTreeNodeKind::Outer { var } => {
                let node1 = self.create_literal(-(*var))?;
                let node2 = self.create_literal(*var)?;

                let scope = self.get_node(node1)?.scope.clone();
                let sum = self.create_sum(vec![node1, node2], scope, vec![0.5, 0.5], None, None)?;
                Ok(sum)
            }
            VTreeNodeKind::Inner { children } => {
                let mut pc_children = Vec::new();
                let mut joined_scope_list = Vec::new();
                for child in children {
                    let child_pc = self.build_from_vtree_legacy(vtree, *child)?;
                    pc_children.push(child_pc);
                    let mut cscope = self.get_node(child_pc)?.scope.clone();
                    cscope.sort();
                    joined_scope_list.push(cscope);
                }

                let mut joined_scope: Vec<i64> =
                    joined_scope_list.iter().flat_map(|x| x.clone()).collect();
                joined_scope.sort();

                let prod = self.create_product(
                    pc_children,
                    joined_scope.clone(),
                    None,
                    Some(joined_scope_list.clone()),
                    f64::NEG_INFINITY,
                )?;
                {
                    let p = self.get_node_mut(prod)?;
                    if let NodeKind::Product { splits_scope, .. } = &mut p.kind {
                        *splits_scope = true;
                    }
                }
                let sum =
                    self.create_sum(vec![prod], joined_scope.clone(), vec![1.0], None, None)?;

                // Temporary fix parity with Python implementation.
                let prod_2 = self.create_product(
                    vec![sum],
                    joined_scope.clone(),
                    None,
                    None,
                    f64::NEG_INFINITY,
                )?;
                let sum_2 = self.create_sum(vec![prod_2], joined_scope, vec![1.0], None, None)?;
                Ok(sum_2)
            }
        }
    }

}
