#[derive(Clone, Copy)]
struct SplitCountEdge {
    child_slot: usize,
    counts: Option<[f64; 2]>,
}

struct SplitCountNode {
    children: Vec<SplitCountEdge>,
    literal: Option<i64>,
    flow: f64,
    normalization_target: Option<f64>,
    condition: usize,
}

struct SplitCountVisit {
    slot: usize,
    counts: [f64; 2],
    children: Vec<(usize, Option<[f64; 2]>)>,
}

struct SplitCountFrame {
    slot: usize,
    inherited: usize,
    initial_mark_count: usize,
    counts: [f64; 2],
    children: Vec<(usize, Option<[f64; 2]>)>,
    returned_child: Option<usize>,
}

impl SplitCountFrame {
    fn new(slot: usize, inherited: usize, initial_mark_count: usize) -> Self {
        Self {
            slot,
            inherited,
            initial_mark_count,
            counts: [0.0; 2],
            children: Vec::new(),
            returned_child: None,
        }
    }
}

impl RustCircuitCore {
    fn condition_subgraph(&mut self, node_id: i64, value: i64) -> PyResult<()> {
        // Strudel conjoins the copied branch with the selected literal: the
        // condition is pushed through the unique vtree partition containing
        // the variable and incompatible sum edges are discarded.  Keep the
        // signed value as merge provenance, but do not add a redundant
        // Conditional leaf with overlapping scope.
        let var = value.abs() - 1;
        // Validate the request before pruning any sum edges. Candidate
        // selection normally guarantees this, but a failed direct call must
        // not leave a partially conditioned branch behind.
        match &self.get_node(node_id)?.kind {
            NodeKind::Product { conditioned_on, .. } => {
                if conditioned_on.contains(&var) {
                    return Err(PyRuntimeError::new_err(
                        "condition_subgraph received already conditioned variable",
                    ));
                }
            }
            _ => {
                return Err(PyTypeError::new_err(
                    "condition_subgraph expects ProductNode",
                ));
            }
        }
        let rewritten = self.conjoin_subgraph_with_literal(node_id, value, &mut HashMap::new())?;
        if rewritten != node_id {
            return Err(PyRuntimeError::new_err(
                "split branch root unexpectedly collapsed during conjoin",
            ));
        }
        self.record_condition_on_product(node_id, value)
    }

    fn record_condition_on_product(&mut self, node_id: i64, value: i64) -> PyResult<()> {
        let var = value.abs() - 1;
        let iteration_now = self.iteration as f64;
        let node = self.get_node_mut(node_id)?;
        match &mut node.kind {
            NodeKind::Product {
                conditioned_on,
                conditioned_on_valued,
                created_at_iteration,
                ..
            } => {
                if conditioned_on.contains(&var) {
                    return Err(PyRuntimeError::new_err(
                        "split branch root is already conditioned on this variable",
                    ));
                }
                conditioned_on.insert(var);
                conditioned_on_valued.insert(value);
                *created_at_iteration = iteration_now;
                Ok(())
            }
            _ => Err(PyTypeError::new_err(
                "condition_subgraph expects ProductNode",
            )),
        }
    }

    fn conjoin_copy_on_write(
        &mut self,
        plan: &TraversalPlanCache,
        node_id: i64,
        value: i64,
        split_counts: &HashMap<i64, [f64; 2]>,
        conditions: &ConditionMask,
        force_copy: bool,
        memo: &mut HashMap<i64, i64>,
    ) -> PyResult<i64> {
        if let Some(rewritten) = memo.get(&node_id) {
            return Ok(*rewritten);
        }

        let var = value.abs() - 1;
        let branch_idx = usize::from(value < 0);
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

        if !scope.contains(&var) {
            memo.insert(node_id, node_id);
            return Ok(node_id);
        }
        if is_literal || is_conditional {
            if self.get_node(node_id)?.value() != Some(value) {
                return Err(PyRuntimeError::new_err(
                    "copy-on-write conjoin reached an incompatible literal",
                ));
            }
            memo.insert(node_id, node_id);
            return Ok(node_id);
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
                    "structured product must have exactly one child for split variable {var}, found {}",
                    scoped_children.len()
                )));
            }

            let mut child_conditions = conditions.clone();
            if let NodeKind::Product {
                conditioned_on_valued,
                ..
            } = &self.get_node(node_id)?.kind
            {
                child_conditions.extend_from(&ConditionMask::from(conditioned_on_valued));
            }
            let (child_idx, child) = scoped_children[0];
            let rewritten_child = self.conjoin_copy_on_write(
                plan,
                child,
                value,
                split_counts,
                &child_conditions,
                false,
                memo,
            )?;
            if rewritten_child == child && !force_copy {
                memo.insert(node_id, node_id);
                return Ok(node_id);
            }

            let clone = self.clone_node_shallow_from_plan(plan, node_id)?;
            let mut clone_children = children;
            clone_children[child_idx] = rewritten_child;
            self.set_children_for_new_clone(clone, clone_children)?;
            let branch_flow = split_counts
                .get(&node_id)
                .map(|counts| counts[branch_idx])
                .unwrap_or(0.0);
            let clone_node = self.get_node_mut(clone)?;
            clone_node.tot_flows = branch_flow;
            if let NodeKind::Product { flows, .. } = &mut clone_node.kind {
                flows.resize(clone_node.children.len(), branch_flow);
                flows.fill(branch_flow);
            }
            memo.insert(node_id, clone);
            return Ok(clone);
        }

        if is_sum {
            let mut rewritten_children = children.clone();
            let mut remove_idxs = Vec::new();
            let mut changed = false;
            for (idx, child) in children.iter().enumerate() {
                if !self.child_reachable_under_conditions(
                    *child,
                    conditions,
                    &mut HashMap::new(),
                )? {
                    remove_idxs.push(idx);
                    changed = true;
                    continue;
                }
                if self.get_node(*child)?.scope.contains(&var) {
                    let rewritten = self.conjoin_copy_on_write(
                        plan,
                        *child,
                        value,
                        split_counts,
                        conditions,
                        false,
                        memo,
                    )?;
                    changed |= rewritten != *child;
                    rewritten_children[idx] = rewritten;
                }
            }
            if !changed && !force_copy {
                memo.insert(node_id, node_id);
                return Ok(node_id);
            }

            let remaining = rewritten_children
                .iter()
                .enumerate()
                .filter_map(|(idx, child)| (!remove_idxs.contains(&idx)).then_some(*child))
                .collect::<Vec<_>>();
            if remaining.is_empty() {
                return Err(PyRuntimeError::new_err(
                    "copy-on-write conjoin removed every sum child",
                ));
            }
            if remaining.len() == 1 && self.get_node(remaining[0])?.is_literal() {
                if self.get_node(remaining[0])?.value() == Some(value) {
                    let branch_flow = split_counts
                        .get(&node_id)
                        .map(|counts| counts[branch_idx])
                        .unwrap_or(0.0);
                    let collapsed = self.create_collapsed_sum_literal(value, branch_flow)?;
                    memo.insert(node_id, collapsed);
                    return Ok(collapsed);
                }
            }

            self.materialize_flow_only_sum_edges_with_plan(plan, node_id)?;
            let edge_split_counts = self.get_copied_sum_edge_split_counts(node_id, var)?;
            let clone = self.clone_node_shallow_from_plan(plan, node_id)?;
            self.set_children_for_new_clone(clone, rewritten_children)?;
            {
                let clone_node = self.get_node_mut(clone)?;
                if let NodeKind::Sum { flows, .. } = &mut clone_node.kind {
                    for (flow, counts) in flows.iter_mut().zip(&edge_split_counts) {
                        *flow = counts[branch_idx];
                    }
                    clone_node.tot_flows = flows.iter().sum();
                }
            }
            self.scale_sum_edge_statistics_to_flows(clone, Some(var), Some(branch_idx))?;
            self.sum_remove_children_at(clone, &remove_idxs)?;
            self.refresh_sum_weights_from_flows(clone, Some(0.0), Some(conditions))?;
            memo.insert(node_id, clone);
            return Ok(clone);
        }

        Err(PyRuntimeError::new_err(
            "unsupported node kind in copy-on-write conjoin",
        ))
    }

    fn conjoin_subgraph_with_literal(
        &mut self,
        node_id: i64,
        value: i64,
        memo: &mut HashMap<i64, i64>,
    ) -> PyResult<i64> {
        if let Some(rewritten) = memo.get(&node_id) {
            return Ok(*rewritten);
        }

        let var = value.abs() - 1;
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

        if !scope.contains(&var) {
            memo.insert(node_id, node_id);
            return Ok(node_id);
        }
        if is_literal || is_conditional {
            if self.get_node(node_id)?.value() != Some(value) {
                return Err(PyRuntimeError::new_err(
                    "conjoin reached a literal incompatible with the branch condition",
                ));
            }
            memo.insert(node_id, node_id);
            return Ok(node_id);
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
                    "structured product must have exactly one child for split variable {var}, found {}",
                    scoped_children.len()
                )));
            }
            let (idx, child) = scoped_children[0];
            let rewritten_child = self.conjoin_subgraph_with_literal(child, value, memo)?;
            if rewritten_child != child {
                self.replace_child(node_id, idx, rewritten_child)?;
            }
            memo.insert(node_id, node_id);
            return Ok(node_id);
        }

        if is_sum {
            let mut condition = ConditionMask::default();
            condition.insert_signed(value);
            let mut remove_idxs = Vec::new();
            for (idx, child) in children.iter().enumerate() {
                if !self.child_reachable_under_conditions(*child, &condition, &mut HashMap::new())? {
                    remove_idxs.push(idx);
                    continue;
                }
                if self.get_node(*child)?.scope.contains(&var) {
                    let rewritten_child =
                        self.conjoin_subgraph_with_literal(*child, value, memo)?;
                    if rewritten_child != *child {
                        self.replace_child(node_id, idx, rewritten_child)?;
                    }
                }
            }
            self.sum_remove_children_at(node_id, &remove_idxs)?;
            let remaining = self.get_node(node_id)?.children.clone();
            if remaining.is_empty() {
                return Err(PyRuntimeError::new_err(
                    "conjoin removed every child of a sum node",
                ));
            }
            self.sync_sum_flows_from_edge_statistics(node_id)?;
            self.refresh_sum_weights_from_flows(node_id, Some(1.0), Some(&condition))?;

            if remaining.len() == 1 && self.get_node(remaining[0])?.is_literal() {
                let survivor = remaining[0];
                if self.get_node(survivor)?.value() == Some(value) {
                    // Preserve the identity of the collapsed Bernoulli sum.
                    // Distinct sums are allowed to share a literal, but the
                    // inverse merge must recreate one parameterized sum per
                    // collapsed sum rather than coalescing them by that shared
                    // literal identity.
                    let branch_flow = self.get_node(node_id)?.tot_flows;
                    let collapsed_literal =
                        self.create_collapsed_sum_literal(value, branch_flow)?;
                    memo.insert(node_id, collapsed_literal);
                    return Ok(collapsed_literal);
                }
            }
            memo.insert(node_id, node_id);
            return Ok(node_id);
        }

        Err(PyRuntimeError::new_err(
            "unsupported node kind while conjoining split branch",
        ))
    }

    fn split_based_on_edge(
        &mut self,
        node_id: i64,
        child_idx: usize,
        var_to_split: i64,
        max_depth: i64,
    ) -> PyResult<()> {
        // Paper Algorithm 2 entry point. First derive the conditional branch
        // counts from F(e*), then copy, condition, rewire, and normalize.
        let child = self
            .get_node(node_id)?
            .children
            .get(child_idx)
            .copied()
            .ok_or_else(|| PyValueError::new_err("split child_idx out of bounds"))?;

        let split_count_start = Instant::now();
        let split_counts =
            self.get_split_count_for_var_indexed(child, var_to_split, Some((node_id, child_idx)))?;
        self.transform_timing.split_count_s += split_count_start.elapsed().as_secs_f64();

        let apply_start = Instant::now();
        self.split_with_correct_flows(
            node_id,
            child_idx,
            var_to_split,
            &split_counts,
            max_depth,
        )?;
        self.transform_timing.split_apply_s += apply_start.elapsed().as_secs_f64();
        Ok(())
    }

    fn get_split_count_for_var_indexed(
        &mut self,
        node_id: i64,
        var_to_split: i64,
        selected_edge: Option<(i64, usize)>,
    ) -> PyResult<HashMap<i64, [f64; 2]>> {
        let plan = self.get_traversal_plan_cached()?;
        let Some(root_slot) = plan.slot_for_node(node_id) else {
            let mut split_counts: HashMap<i64, [f64; 2]> = HashMap::new();
            let mut edge_count_nodes: HashSet<i64> = HashSet::new();
            self.get_split_count_for_var(
                node_id,
                var_to_split,
                &BTreeSet::new(),
                &mut split_counts,
                &mut edge_count_nodes,
                selected_edge,
            )?;
            return Ok(split_counts);
        };

        if self.flow_only_pending_batches.is_empty() {
            if let Some(counts) =
                self.get_split_counts_from_graph(&plan, root_slot, var_to_split, selected_edge)?
            {
                return Ok(counts);
            }
        }

        let mut counts = vec![[0.0, 0.0]; plan.node_order.len()];
        let mut touched = Vec::new();
        let mut touched_seen = vec![false; plan.node_order.len()];
        let mut edge_count_slots = vec![false; plan.node_order.len()];
        let conditioned_on = ConditionMask::default();
        self.get_split_count_for_var_slot(
            plan.as_ref(),
            root_slot,
            var_to_split,
            &conditioned_on,
            &mut counts,
            &mut touched,
            &mut touched_seen,
            &mut edge_count_slots,
            selected_edge,
        )?;

        let mut split_counts = HashMap::with_capacity(touched.len());
        for slot in touched {
            split_counts.insert(plan.node_order[slot], counts[slot]);
        }
        Ok(split_counts)
    }

    fn get_split_counts_from_graph(
        &self,
        plan: &TraversalPlanCache,
        root_slot: usize,
        var: i64,
        selected_edge: Option<(i64, usize)>,
    ) -> PyResult<Option<HashMap<i64, [f64; 2]>>> {
        // In the topological order, every parent has contributed its conditions before
        // its child is reached. Check each local condition against the union of ancestor
        // conditions. Opposite signs from distinct paths are harmless in that union.
        let mut conditions = vec![None; plan.node_order.len()];
        let mut graph: Vec<Option<SplitCountNode>> = (0..conditions.len()).map(|_| None).collect();
        conditions[root_slot] = Some(ConditionMask::default());
        let Some(signed_var) = var.checked_add(1).filter(|signed| *signed > 0) else {
            return Ok(None);
        };
        let mut all_zero = true;
        for slot in root_slot..conditions.len() {
            let Some(mut incoming) = conditions[slot].take() else {
                continue;
            };
            let local = &plan.product_condition_masks[slot];
            let node = self.get_node_by_slot(plan, slot)?;
            let is_sum = plan.node_is_sum[slot];
            let is_product = plan.node_is_product[slot];
            let mut normalization_target = is_sum.then_some(node.tot_flows);
            if is_product {
                if local.has_internal_contradiction() || local.has_contradiction_with(&incoming) {
                    return Err(PyRuntimeError::new_err(
                        "Contradictory condition set detected in split counting",
                    ));
                }
                incoming.extend_from(local);
            }

            let literal = node.is_literal().then(|| node.value().unwrap_or(0));
            if let Some(value) = literal {
                // Serialized graphs can carry inconsistent scopes. Retain the full
                // condition handling for a literal unrelated to the selected variable.
                if value.unsigned_abs() != signed_var as u64 {
                    return Ok(None);
                }
                all_zero &= node.tot_flows == 0.0;
            }

            let mut children = Vec::new();
            for (edge_idx, &child_slot) in plan.child_slots[slot].iter().enumerate() {
                if is_product && plan.node_is_sum[child_slot] {
                    let flow = self.get_node_by_slot(plan, child_slot)?.tot_flows;
                    normalization_target = Some(normalization_target.map_or(flow, |f| f.min(flow)));
                }
                if !(is_sum || is_product) || !plan.scope_masks[child_slot].contains(var) {
                    continue;
                }
                let counts = if is_sum {
                    self.get_edge_joint_split_counts(plan.node_order[slot], edge_idx, var)?
                } else {
                    None
                };
                all_zero &= counts.is_none();
                children.push(SplitCountEdge { child_slot, counts });
                match &mut conditions[child_slot] {
                    Some(existing) => existing.extend_from(&incoming),
                    dest @ None => *dest = Some(incoming.clone()),
                }
            }

            let condition = if local.contains_signed(signed_var) {
                1
            } else if local.contains_signed(-signed_var) {
                2
            } else {
                0
            };
            graph[slot] = Some(SplitCountNode {
                children,
                literal,
                flow: node.tot_flows,
                normalization_target,
                condition,
            });
        }

        let root_counts = match selected_edge {
            Some((parent, edge))
                if self.get_node(parent)?.children.get(edge)
                    == Some(&plan.node_order[root_slot]) =>
            {
                self.get_edge_joint_split_counts(parent, edge, var)?
            }
            _ => None,
        };
        if all_zero && root_counts.is_none() {
            return Ok(Some(
                graph
                    .iter()
                    .enumerate()
                    .filter_map(|(slot, node)| {
                        node.as_ref().map(|_| (plan.node_order[slot], [0.0; 2]))
                    })
                    .collect(),
            ));
        }

        // Preserve the original order of changes to edge-based normalization flags.
        // Each flag can flip only once. Between flips, a result depends only on its
        // slot and the inherited sign of the selected variable.
        let mut marked = vec![false; graph.len()];
        let mut mark_count = 0;
        let mut cached: Vec<[Option<(usize, usize)>; 3]> = vec![[None; 3]; graph.len()];
        let mut visits: Vec<SplitCountVisit> = Vec::new();
        let mut stack = vec![SplitCountFrame::new(root_slot, 0, mark_count)];
        while let Some(frame) = stack.last_mut() {
            let slot = frame.slot;
            let node = graph[slot].as_ref().unwrap();
            let sign = if node.condition == 0 {
                frame.inherited
            } else {
                node.condition
            };
            if let Some(edge) = node.children.get(frame.children.len()) {
                let cached_child = cached[edge.child_slot][sign]
                    .filter(|(at_mark_count, _)| *at_mark_count == mark_count)
                    .map(|(_, visit)| visit);
                let Some(visit) = frame.returned_child.take().or(cached_child) else {
                    stack.push(SplitCountFrame::new(edge.child_slot, sign, mark_count));
                    continue;
                };
                let child_counts = edge.counts.unwrap_or(visits[visit].counts);
                if plan.node_is_sum[slot] {
                    if edge.counts.is_some() && !marked[edge.child_slot] {
                        marked[edge.child_slot] = true;
                        mark_count += 1;
                    }
                    frame.counts[0] += child_counts[0];
                    frame.counts[1] += child_counts[1];
                } else if plan.node_is_sum[edge.child_slot] {
                    if sign != 1 {
                        frame.counts[1] = child_counts[1];
                    }
                    if sign != 2 {
                        frame.counts[0] = child_counts[0];
                    }
                    if marked[edge.child_slot] && !marked[slot] {
                        marked[slot] = true;
                        mark_count += 1;
                    }
                }
                frame.children.push((visit, edge.counts));
                continue;
            }

            let frame = stack.pop().unwrap();
            let mut counts = frame.counts;
            if let Some(value) = node.literal {
                if value > 0 && sign != 2 {
                    counts[0] += node.flow;
                } else if value < 0 && sign != 1 {
                    counts[1] += node.flow;
                }
            }
            if plan.node_is_sum[slot]
                && node.children.iter().any(|edge| edge.counts.is_some())
                && !marked[slot]
            {
                marked[slot] = true;
                mark_count += 1;
            }
            if !marked[slot] {
                if let Some(target) = node.normalization_target {
                    let total = counts[0] + counts[1];
                    if total != 0.0 && (total - target).abs() > 0.0 {
                        let normalization = target / total;
                        counts[0] *= normalization;
                        counts[1] *= normalization;
                    }
                }
            }
            if slot == root_slot {
                counts = root_counts.unwrap_or(counts);
            }

            let visit = visits.len();
            visits.push(SplitCountVisit {
                slot,
                counts,
                children: frame.children,
            });
            if frame.initial_mark_count == mark_count {
                cached[slot][frame.inherited] = Some((mark_count, visit));
            }
            // Return the just-completed evaluation to its parent even if it changed
            // flags. This one-use result is distinct from a cache entry.
            if let Some(parent) = stack.last_mut() {
                parent.returned_child = Some(visit);
            }
        }

        // The compact visit DAG records the writes in the old traversal's order.
        // Walk it backwards, so each slot takes the first (formerly last) value seen.
        // Repeating a whole visit cannot publish a new value after its latest replay.
        let mut counts = HashMap::new();
        let mut seen = vec![false; visits.len()];
        let mut pending = vec![(visits.len() - 1, None)];
        while let Some((visit, edge_counts)) = pending.pop() {
            let record = &visits[visit];
            counts
                .entry(plan.node_order[record.slot])
                .or_insert(edge_counts.unwrap_or(record.counts));
            if !seen[visit] {
                seen[visit] = true;
                pending.extend(record.children.iter().copied());
            }
        }
        Ok(Some(counts))
    }

    fn get_split_count_for_var_slot(
        &mut self,
        plan: &TraversalPlanCache,
        node_slot: usize,
        var_to_split: i64,
        conditioned_on: &ConditionMask,
        counts: &mut [[f64; 2]],
        touched: &mut Vec<usize>,
        touched_seen: &mut [bool],
        edge_count_slots: &mut [bool],
        selected_edge: Option<(i64, usize)>,
    ) -> PyResult<()> {
        if !touched_seen[node_slot] {
            touched_seen[node_slot] = true;
            touched.push(node_slot);
        }
        counts[node_slot] = [0.0, 0.0];

        let node_id = plan.node_order[node_slot];
        let (node_is_literal, node_value, node_tot_flows) = {
            let node = self.get_node(node_id)?;
            (node.is_literal(), node.value().unwrap_or(0), node.tot_flows)
        };

        if node_is_literal {
            if conditioned_on.contains_signed(-node_value) {
                return Ok(());
            } else if node_value > 0 {
                counts[node_slot][0] += node_tot_flows;
            } else {
                counts[node_slot][1] += node_tot_flows;
            }
        }

        if plan.node_is_sum[node_slot] {
            let mut used_edge_counts = false;
            for (edge_idx, child_slot) in plan.child_slots[node_slot]
                .iter()
                .copied()
                .enumerate()
            {
                if plan.scope_masks[child_slot].contains(var_to_split) {
                    self.get_split_count_for_var_slot(
                        plan,
                        child_slot,
                        var_to_split,
                        conditioned_on,
                        counts,
                        touched,
                        touched_seen,
                        edge_count_slots,
                        selected_edge,
                    )?;
                    self.materialize_flow_only_edge_stats_with_plan(plan, node_id, edge_idx)?;
                    if let Some(edge_counts) =
                        self.get_edge_joint_split_counts(node_id, edge_idx, var_to_split)?
                    {
                        counts[child_slot] = edge_counts;
                        edge_count_slots[child_slot] = true;
                        used_edge_counts = true;
                    }
                    counts[node_slot][0] += counts[child_slot][0];
                    counts[node_slot][1] += counts[child_slot][1];
                }
            }
            if used_edge_counts {
                edge_count_slots[node_slot] = true;
            }
        }

        if plan.node_is_product[node_slot] {
            let mut next_conditioned_on = conditioned_on.clone();
            next_conditioned_on.extend_from(&plan.product_condition_masks[node_slot]);
            if next_conditioned_on.has_internal_contradiction() {
                return Err(PyRuntimeError::new_err(
                    "Contradictory condition set detected in split counting",
                ));
            }

            for child_slot in plan.child_slots[node_slot].iter().copied() {
                if plan.scope_masks[child_slot].contains(var_to_split) {
                    self.get_split_count_for_var_slot(
                        plan,
                        child_slot,
                        var_to_split,
                        &next_conditioned_on,
                        counts,
                        touched,
                        touched_seen,
                        edge_count_slots,
                        selected_edge,
                    )?;
                    if plan.node_is_sum[child_slot] {
                        if !next_conditioned_on.contains_signed(var_to_split + 1) {
                            counts[node_slot][1] = counts[child_slot][1];
                        }
                        if !next_conditioned_on.contains_signed(-(var_to_split + 1)) {
                            counts[node_slot][0] = counts[child_slot][0];
                        }
                        if edge_count_slots[child_slot] {
                            edge_count_slots[node_slot] = true;
                        }
                    }
                }
            }
        }

        let current = counts[node_slot];
        let node_counts_are_edge_based = edge_count_slots[node_slot];

        if !node_counts_are_edge_based && plan.node_is_sum[node_slot] {
            let s = current[0] + current[1];
            if s != 0.0 && (s - node_tot_flows).abs() > 0.0 {
                let norm = node_tot_flows / s;
                counts[node_slot][0] *= norm;
                counts[node_slot][1] *= norm;
            }
        }

        if !node_counts_are_edge_based && plan.node_is_product[node_slot] {
            let sum_cache = current[0] + current[1];
            let mut min_sum_child: Option<f64> = None;
            for child_slot in plan.child_slots[node_slot].iter().copied() {
                if plan.node_is_sum[child_slot] {
                    let child = self.get_node(plan.node_order[child_slot])?;
                    min_sum_child = Some(match min_sum_child {
                        None => child.tot_flows,
                        Some(prev) => prev.min(child.tot_flows),
                    });
                }
            }
            if let Some(target) = min_sum_child {
                if sum_cache != 0.0 && (sum_cache - target).abs() > 0.0 {
                    let norm = target / sum_cache;
                    counts[node_slot][0] *= norm;
                    counts[node_slot][1] *= norm;
                }
            }
        }

        if let Some((selected_node, selected_child_idx)) = selected_edge {
            let selected_child = self
                .get_node(selected_node)?
                .children
                .get(selected_child_idx)
                .copied();
            if selected_child == Some(node_id) {
                self.materialize_flow_only_edge_stats_with_plan(
                    plan,
                    selected_node,
                    selected_child_idx,
                )?;
                if let Some(selected_counts) = self.get_edge_joint_split_counts(
                    selected_node,
                    selected_child_idx,
                    var_to_split,
                )? {
                    counts[node_slot] = selected_counts;
                }
            }
        }

        Ok(())
    }

    fn get_split_count_for_var(
        &mut self,
        node_id: i64,
        var_to_split: i64,
        conditioned_on: &BTreeSet<i64>,
        cache: &mut HashMap<i64, [f64; 2]>,
        edge_count_nodes: &mut HashSet<i64>,
        selected_edge: Option<(i64, usize)>,
    ) -> PyResult<()> {
        cache.insert(node_id, [0.0, 0.0]);
        let (node_is_literal, node_value, node_tot_flows, node_is_sum, node_is_product, children) = {
            let node = self.get_node(node_id)?;
            (
                node.is_literal(),
                node.value().unwrap_or(0),
                node.tot_flows,
                node.is_sum(),
                node.is_product(),
                node.children.clone(),
            )
        };

        if node_is_literal {
            if conditioned_on.contains(&(-node_value)) {
                return Ok(());
            } else if node_value > 0 {
                if let Some(e) = cache.get_mut(&node_id) {
                    e[0] += node_tot_flows;
                }
            } else {
                if let Some(e) = cache.get_mut(&node_id) {
                    e[1] += node_tot_flows;
                }
            }
        }

        if node_is_sum {
            let mut used_edge_counts = false;
            for (edge_idx, child) in children.iter().enumerate() {
                let c = self.get_node(*child)?;
                if c.scope.contains(&var_to_split) {
                    self.get_split_count_for_var(
                        *child,
                        var_to_split,
                        conditioned_on,
                        cache,
                        edge_count_nodes,
                        selected_edge,
                    )?;
                    let plan = self.get_traversal_plan_cached()?;
                    self.materialize_flow_only_edge_stats_with_plan(
                        plan.as_ref(),
                        node_id,
                        edge_idx,
                    )?;
                    if let Some(edge_counts) =
                        self.get_edge_joint_split_counts(node_id, edge_idx, var_to_split)?
                    {
                        cache.insert(*child, edge_counts);
                        edge_count_nodes.insert(*child);
                        used_edge_counts = true;
                    }
                    let child_val = cache.get(child).copied().unwrap_or([0.0, 0.0]);
                    if let Some(e) = cache.get_mut(&node_id) {
                        e[0] += child_val[0];
                        e[1] += child_val[1];
                    }
                }
            }
            if used_edge_counts {
                edge_count_nodes.insert(node_id);
            }
        }

        if node_is_product {
            let mut next_conditioned_on = conditioned_on.clone();
            for child in &children {
                let c = self.get_node(*child)?;
                if c.is_conditional() {
                    if let Some(v) = c.value() {
                        next_conditioned_on.insert(v);
                    }
                }
            }

            for x in &next_conditioned_on {
                if next_conditioned_on.contains(&(-x)) {
                    return Err(PyRuntimeError::new_err(
                        "Contradictory condition set detected in split counting",
                    ));
                }
            }

            for child in &children {
                let (child_scope_contains, child_is_sum) = {
                    let c = self.get_node(*child)?;
                    (c.scope.contains(&var_to_split), c.is_sum())
                };
                if child_scope_contains {
                    self.get_split_count_for_var(
                        *child,
                        var_to_split,
                        &next_conditioned_on,
                        cache,
                        edge_count_nodes,
                        selected_edge,
                    )?;
                    if child_is_sum {
                        let cval = cache.get(child).copied().unwrap_or([0.0, 0.0]);
                        if let Some(e) = cache.get_mut(&node_id) {
                            if !next_conditioned_on.contains(&(var_to_split + 1)) {
                                e[1] = cval[1];
                            }
                            if !next_conditioned_on.contains(&(-(var_to_split + 1))) {
                                e[0] = cval[0];
                            }
                        }
                        if edge_count_nodes.contains(child) {
                            edge_count_nodes.insert(node_id);
                        }
                    }
                }
            }
        }

        let current = cache.get(&node_id).copied().unwrap_or([0.0, 0.0]);
        let node_counts_are_edge_based = edge_count_nodes.contains(&node_id);

        if !node_counts_are_edge_based && node_is_sum {
            let s = current[0] + current[1];
            if s != 0.0 && (s - node_tot_flows).abs() > 0.0 {
                let norm = node_tot_flows / s;
                if let Some(e) = cache.get_mut(&node_id) {
                    e[0] *= norm;
                    e[1] *= norm;
                }
            }
        }

        if !node_counts_are_edge_based && node_is_product {
            let sum_cache = current[0] + current[1];
            let mut min_sum_child: Option<f64> = None;
            for child in &children {
                let c = self.get_node(*child)?;
                if c.is_sum() {
                    min_sum_child = Some(match min_sum_child {
                        None => c.tot_flows,
                        Some(prev) => prev.min(c.tot_flows),
                    });
                }
            }
            if let Some(target) = min_sum_child {
                if sum_cache != 0.0 && (sum_cache - target).abs() > 0.0 {
                    let norm = target / sum_cache;
                    if let Some(e) = cache.get_mut(&node_id) {
                        e[0] *= norm;
                        e[1] *= norm;
                    }
                }
            }
        }

        if let Some((selected_node, selected_child_idx)) = selected_edge {
            let selected_child = self
                .get_node(selected_node)?
                .children
                .get(selected_child_idx)
                .copied();
            if selected_child == Some(node_id) {
                let plan = self.get_traversal_plan_cached()?;
                self.materialize_flow_only_edge_stats_with_plan(
                    plan.as_ref(),
                    selected_node,
                    selected_child_idx,
                )?;
                if let Some(selected_counts) = self.get_edge_joint_split_counts(
                    selected_node,
                    selected_child_idx,
                    var_to_split,
                )? {
                    cache.insert(node_id, selected_counts);
                }
            }
        }

        Ok(())
    }

    fn get_edge_joint_split_counts(
        &self,
        node_id: i64,
        edge_idx: usize,
        var_to_split: i64,
    ) -> PyResult<Option<[f64; 2]>> {
        let node = self.get_node(node_id)?;
        let NodeKind::Sum {
            edge_stats_count,
            edge_marginal_count,
            edge_joint_count,
            ..
        } = &node.kind
        else {
            return Ok(None);
        };
        if edge_idx >= node.children.len() || edge_idx >= edge_stats_count.len() {
            return Ok(None);
        }
        let Some(local_idx) = node.scope.iter().position(|var| *var == var_to_split) else {
            return Ok(None);
        };
        let edge_stats = edge_stats_count[edge_idx];
        if edge_stats <= 1e-12 {
            return Ok(None);
        }

        let mut true_count = edge_joint_count
            .get(edge_idx)
            .and_then(|mat| mat.get(local_idx))
            .and_then(|row| row.get(local_idx))
            .copied()
            .unwrap_or(0.0);
        let joint_sum = edge_joint_count
            .get(edge_idx)
            .map(|mat| mat.iter().flat_map(|row| row.iter()).sum::<f64>())
            .unwrap_or(0.0);
        if true_count <= 1e-12 && joint_sum <= 1e-12 {
            true_count = edge_marginal_count
                .get(edge_idx)
                .and_then(|row| row.get(local_idx))
                .copied()
                .unwrap_or(0.0);
        }
        if true_count < 0.0 && true_count > -1e-9 {
            true_count = 0.0;
        }
        true_count = true_count.max(0.0);

        let mut false_count = edge_stats - true_count;
        if false_count < 0.0 && false_count > -1e-9 {
            false_count = 0.0;
        }
        if false_count < 0.0 {
            false_count = 0.0;
            true_count = edge_stats;
        }

        Ok(Some([true_count, false_count]))
    }

    fn get_copied_sum_edge_split_counts(
        &self,
        node_id: i64,
        var_to_split: i64,
    ) -> PyResult<Vec<[f64; 2]>> {
        // Shared children can have different counts on each incoming edge.
        // Initialize from the source sum's own edge statistics.
        let source = self.get_node(node_id)?;
        let NodeKind::Sum {
            edge_stats_count, ..
        } = &source.kind
        else {
            return Err(PyRuntimeError::new_err(
                "Expected sum while splitting copied edges",
            ));
        };
        if !source.scope.contains(&var_to_split) || edge_stats_count.len() != source.children.len() {
            return Err(PyRuntimeError::new_err(
                "Missing local edge statistics while splitting copied sum",
            ));
        }

        let mut counts = Vec::with_capacity(source.children.len());
        for (edge_idx, edge_count) in edge_stats_count.iter().enumerate() {
            counts.push(if *edge_count <= 1e-12 {
                [0.0, 0.0]
            } else {
                self.get_edge_joint_split_counts(node_id, edge_idx, var_to_split)?
                    .ok_or_else(|| {
                        PyRuntimeError::new_err("Missing local split counts for copied sum edge")
                    })?
            });
        }
        Ok(counts)
    }

    fn split_with_correct_flows(
        &mut self,
        node_id: i64,
        child_idx: usize,
        var_to_split: i64,
        split_counts: &HashMap<i64, [f64; 2]>,
        max_depth: i64,
    ) -> PyResult<()> {
        let plan = self.get_traversal_plan_cached()?;
        let target_child = self
            .get_node(node_id)?
            .children
            .get(child_idx)
            .copied()
            .ok_or_else(|| PyValueError::new_err("split child idx out of bounds"))?;
        self.materialize_flow_only_edge_stats_with_plan(plan.as_ref(), node_id, child_idx)?;
        let selected_edge_stats = self.capture_sum_edge_statistics(node_id, child_idx)?;

        let condition_cache = self.get_condition_cache_slots_cached(plan.as_ref())?;
        let node_conditions = plan
            .slot_for_node(node_id)
            .and_then(|slot| condition_cache.get(slot).cloned())
            .unwrap_or_default();
        let mut true_conditions = node_conditions.clone();
        true_conditions.insert_signed(var_to_split + 1);
        let mut false_conditions = node_conditions.clone();
        false_conditions.insert_signed(-(var_to_split + 1));
        let mut other_nodes: HashMap<i64, f64> = HashMap::new();

        let clone_start = Instant::now();
        // LogicCircuits first performs a persistent structural conjoin and
        // then applies `deepcopy(root, depth)`. At depth one only the selected
        // product root is copied; unchanged parameterized descendants remain
        // shared. Keep the legacy eager copier for deeper experimental values.
        let (duplicate_true, duplicate_false) = if max_depth == 1 {
            let duplicate_true = self.conjoin_copy_on_write(
                plan.as_ref(),
                target_child,
                var_to_split + 1,
                split_counts,
                &true_conditions,
                true,
                &mut HashMap::new(),
            )?;
            let duplicate_false = self.conjoin_copy_on_write(
                plan.as_ref(),
                target_child,
                -(var_to_split + 1),
                split_counts,
                &false_conditions,
                true,
                &mut HashMap::new(),
            )?;
            self.record_condition_on_product(duplicate_true, var_to_split + 1)?;
            self.record_condition_on_product(duplicate_false, -(var_to_split + 1))?;
            (duplicate_true, duplicate_false)
        } else {
            let mut vars_to_split: BTreeSet<i64> = BTreeSet::new();
            vars_to_split.insert(var_to_split);
            let mut clone_memo: HashMap<i64, (i64, i64)> = HashMap::new();
            self.clone_subgraph_with_correct_hotpath_flows(
                plan.as_ref(),
                target_child,
                var_to_split,
                split_counts,
                max_depth,
                None,
                None,
                0,
                &mut other_nodes,
                &mut clone_memo,
                &vars_to_split,
                &true_conditions,
                &false_conditions,
            )?
        };
        self.transform_timing.split_clone_s += clone_start.elapsed().as_secs_f64();

        let condition_start = Instant::now();
        // Paper Algorithm 2, lines 2--3.
        if max_depth != 1 {
            self.condition_subgraph(duplicate_true, var_to_split + 1)?;
            self.condition_subgraph(duplicate_false, -(var_to_split + 1))?;
        }
        self.transform_timing.split_condition_s += condition_start.elapsed().as_secs_f64();

        let fix_flows_start = Instant::now();
        // Paper Algorithm 2, line 9: preserve flow ratios on copied paths that do
        // not contain the conditioning variable.
        self.fix_leave_count_for_specified_nodes(plan.as_ref(), &other_nodes)?;
        self.transform_timing.split_fix_flows_s += fix_flows_start.elapsed().as_secs_f64();

        let target_counts = split_counts
            .get(&target_child)
            .copied()
            .ok_or_else(|| PyRuntimeError::new_err("Missing split count for target child"))?;
        let true_flow = target_counts[0];
        let false_flow = target_counts[1];

        {
            let node = self.get_node_mut(node_id)?;
            if let NodeKind::Sum { weights, flows, .. } = &mut node.kind {
                if child_idx >= flows.len() || child_idx >= weights.len() {
                    return Err(PyValueError::new_err("split child idx out of sum bounds"));
                }
                flows[child_idx] = true_flow;
                weights[child_idx] = 0.0;
            }
        }

        {
            let dt = self.get_node_mut(duplicate_true)?;
            dt.tot_flows = true_flow;
        }
        {
            let df = self.get_node_mut(duplicate_false)?;
            df.tot_flows = false_flow;
        }

        let parent_rewire_start = Instant::now();
        // Paper Algorithm 2, line 4: replace e* by the positive and negative edges.
        self.sum_append_child(node_id, duplicate_false, 0.0, false_flow)?;
        self.replace_child(node_id, child_idx, duplicate_true)?;
        let false_child_idx = self.get_node(node_id)?.children.len() - 1;
        self.transform_timing.split_parent_rewire_s +=
            parent_rewire_start.elapsed().as_secs_f64();

        let edge_stats_start = Instant::now();
        // Paper Algorithm 2, lines 5--8: condition F=(a,m,J) into both branches.
        self.write_sum_edge_statistics(
            node_id,
            child_idx,
            &selected_edge_stats,
            true_flow,
            Some(var_to_split),
            Some(0),
        )?;
        self.write_sum_edge_statistics(
            node_id,
            false_child_idx,
            &selected_edge_stats,
            false_flow,
            Some(var_to_split),
            Some(1),
        )?;
        self.sync_sum_flows_from_edge_statistics(node_id)?;
        self.transform_timing.split_edge_stats_s += edge_stats_start.elapsed().as_secs_f64();

        let weight_refresh_start = Instant::now();
        // Paper Algorithm 2, line 10: normalize the parent parameters from flows.
        self.refresh_sum_weights_from_flows(node_id, Some(0.0), Some(&node_conditions))?;
        self.transform_timing.split_weight_refresh_s +=
            weight_refresh_start.elapsed().as_secs_f64();

        Ok(())
    }

    fn fix_leave_count_for_specified_nodes(
        &mut self,
        plan: &TraversalPlanCache,
        nodes_to_process: &HashMap<i64, f64>,
    ) -> PyResult<()> {
        if std::env::var("RUPCCL_LEGACY_SPLIT_FIX").ok().as_deref() == Some("1") {
            self.materialize_flow_only_repair_subgraph(plan, nodes_to_process)?;
            return self.fix_leave_count_for_specified_nodes_legacy(nodes_to_process);
        }
        if nodes_to_process.is_empty() {
            return Ok(());
        }

        let dense_len = self.next_node_id.max(self.root + 1).max(1) as usize + 1;
        let node_idx = |node_id: i64| -> PyResult<usize> {
            if node_id < 0 {
                return Err(PyRuntimeError::new_err(
                    "Negative node id in split flow repair",
                ));
            }
            let idx = node_id as usize;
            if idx >= dense_len {
                return Err(PyRuntimeError::new_err(
                    "Node id exceeded split flow repair dense bounds",
                ));
            }
            Ok(idx)
        };

        let mut reachable = vec![false; dense_len];
        let mut indegree = vec![0usize; dense_len];
        let mut reachable_nodes = Vec::new();
        let mut stack = Vec::with_capacity(nodes_to_process.len());

        for node_id in nodes_to_process.keys().copied() {
            let idx = node_idx(node_id)?;
            if !reachable[idx] {
                reachable[idx] = true;
                stack.push(node_id);
            }
        }

        while let Some(node_id) = stack.pop() {
            reachable_nodes.push(node_id);
            let children = self.get_node(node_id)?.children.clone();
            for child in children {
                let child_idx = node_idx(child)?;
                indegree[child_idx] += 1;
                if !reachable[child_idx] {
                    reachable[child_idx] = true;
                    stack.push(child);
                }
            }
        }

        for node_id in &reachable_nodes {
            self.materialize_flow_only_sum_edges_with_plan(plan, *node_id)?;
        }

        for node_id in &reachable_nodes {
            let node = self.get_node_mut(*node_id)?;
            match &mut node.kind {
                NodeKind::Literal { .. } => {
                    node.tot_flows = 0.0;
                }
                NodeKind::Sum { flows, .. } => {
                    node.tot_flows = 0.0;
                    for flow in flows.iter_mut() {
                        *flow = 0.0;
                    }
                }
                NodeKind::Conditional { .. } | NodeKind::Product { .. } => {}
            }
        }

        let mut incoming = vec![0.0; dense_len];
        for (node_id, flow) in nodes_to_process {
            incoming[node_idx(*node_id)?] += *flow;
        }

        let mut queue = Vec::with_capacity(reachable_nodes.len());
        for node_id in &reachable_nodes {
            let idx = node_idx(*node_id)?;
            if indegree[idx] == 0 {
                queue.push(*node_id);
            }
        }

        let mut queue_idx = 0usize;
        let mut processed = 0usize;
        while queue_idx < queue.len() {
            let node_id = queue[queue_idx];
            queue_idx += 1;
            processed += 1;

            let curr_flow = incoming[node_idx(node_id)?];
            let (is_literal, is_sum, is_product, children, weights) = {
                let node = self.get_node(node_id)?;
                let weights = if let NodeKind::Sum { weights, .. } = &node.kind {
                    weights.clone()
                } else {
                    Vec::new()
                };
                (
                    node.is_literal(),
                    node.is_sum(),
                    node.is_product(),
                    node.children.clone(),
                    weights,
                )
            };

            if is_literal {
                self.get_node_mut(node_id)?.tot_flows += curr_flow;
            } else if is_sum {
                {
                    let node = self.get_node_mut(node_id)?;
                    node.tot_flows += curr_flow;
                    if let NodeKind::Sum { flows, .. } = &mut node.kind {
                        if flows.len() != weights.len() {
                            flows.resize(weights.len(), 0.0);
                        }
                        for (flow, weight) in flows.iter_mut().zip(weights.iter()) {
                            *flow = *weight * node.tot_flows;
                        }
                    }
                }
                self.scale_sum_edge_statistics_to_flows(node_id, None, None)?;
            }

            for (child_i, child) in children.iter().copied().enumerate() {
                let child_flow = if is_sum {
                    weights.get(child_i).copied().unwrap_or(0.0) * curr_flow
                } else if is_product {
                    curr_flow
                } else {
                    0.0
                };
                let child_idx = node_idx(child)?;
                incoming[child_idx] += child_flow;
                indegree[child_idx] = indegree[child_idx].checked_sub(1).ok_or_else(|| {
                    PyRuntimeError::new_err("Split flow repair indegree underflow")
                })?;
                if indegree[child_idx] == 0 {
                    queue.push(child);
                }
            }
        }

        if processed != reachable_nodes.len() {
            return Err(PyRuntimeError::new_err(
                "Cycle detected during split flow repair",
            ));
        }

        Ok(())
    }

    fn materialize_flow_only_repair_subgraph(
        &mut self,
        plan: &TraversalPlanCache,
        nodes_to_process: &HashMap<i64, f64>,
    ) -> PyResult<()> {
        if self.flow_only_pending_batches.is_empty() || nodes_to_process.is_empty() {
            return Ok(());
        }

        let mut visited = HashSet::new();
        let mut stack: Vec<i64> = nodes_to_process.keys().copied().collect();
        while let Some(node_id) = stack.pop() {
            if !visited.insert(node_id) {
                continue;
            }
            self.materialize_flow_only_sum_edges_with_plan(plan, node_id)?;
            let children = self.get_node(node_id)?.children.clone();
            stack.extend(children);
        }
        Ok(())
    }

    fn fix_leave_count_for_specified_nodes_legacy(
        &mut self,
        nodes_to_process: &HashMap<i64, f64>,
    ) -> PyResult<()> {
        let mut reset_visited = HashSet::new();
        for node in nodes_to_process.keys() {
            self.reset_tot_flows(*node, &mut reset_visited)?;
        }
        for (node, flow) in nodes_to_process {
            self.fix_non_hot_paths(*node, *flow)?;
        }
        Ok(())
    }

    fn fix_non_hot_paths(&mut self, node_id: i64, curr_flow: f64) -> PyResult<()> {
        let is_literal = self.get_node(node_id)?.is_literal();
        let is_sum = self.get_node(node_id)?.is_sum();
        let children = self.get_node(node_id)?.children.clone();

        if is_literal || is_sum {
            let node = self.get_node_mut(node_id)?;
            node.tot_flows += curr_flow;
        }

        if is_sum {
            let tot = self.get_node(node_id)?.tot_flows;
            let weights = if let NodeKind::Sum { weights, .. } = &self.get_node(node_id)?.kind {
                weights.clone()
            } else {
                vec![]
            };
            let node = self.get_node_mut(node_id)?;
            if let NodeKind::Sum { flows, .. } = &mut node.kind {
                *flows = weights.iter().map(|w| w * tot).collect();
            }
            self.scale_sum_edge_statistics_to_flows(node_id, None, None)?;
        }

        for (i, child) in children.iter().enumerate() {
            if is_sum {
                let child_flow =
                    if let NodeKind::Sum { weights, .. } = &self.get_node(node_id)?.kind {
                        weights[i] * curr_flow
                    } else {
                        curr_flow
                    };
                self.fix_non_hot_paths(*child, child_flow)?;
            } else {
                self.fix_non_hot_paths(*child, curr_flow)?;
            }
        }

        Ok(())
    }

    fn reset_tot_flows(&mut self, node_id: i64, visited: &mut HashSet<i64>) -> PyResult<()> {
        if !visited.insert(node_id) {
            return Ok(());
        }

        let is_literal = self.get_node(node_id)?.is_literal();
        let is_sum = self.get_node(node_id)?.is_sum();
        let children = self.get_node(node_id)?.children.clone();

        if is_literal {
            let node = self.get_node_mut(node_id)?;
            node.tot_flows = 0.0;
        } else if is_sum {
            let node = self.get_node_mut(node_id)?;
            node.tot_flows = 0.0;
            if let NodeKind::Sum { flows, .. } = &mut node.kind {
                for f in flows.iter_mut() {
                    *f = 0.0;
                }
            }
        }

        for child in children {
            self.reset_tot_flows(child, visited)?;
        }

        Ok(())
    }

    fn clone_subgraph_with_correct_hotpath_flows(
        &mut self,
        plan: &TraversalPlanCache,
        node_id: i64,
        var_to_split: i64,
        split_counts: &HashMap<i64, [f64; 2]>,
        max_depth: i64,
        copied_node_1: Option<i64>,
        copied_node_2: Option<i64>,
        curr_depth: i64,
        other_nodes: &mut HashMap<i64, f64>,
        clone_memo: &mut HashMap<i64, (i64, i64)>,
        vars_to_split_in: &BTreeSet<i64>,
        conditioned_on_1: &ConditionMask,
        conditioned_on_2: &ConditionMask,
    ) -> PyResult<(i64, i64)> {
        // Paper Algorithm 2, lines 1 and 5. Corresponding nodes are cloned in
        // lockstep so their aggregate/marginal/joint statistics can be
        // projected into the two conditional branches.
        let memo_key = node_id;
        let (copied_1, copied_2) = match (copied_node_1, copied_node_2) {
            (Some(id_1), Some(id_2)) => {
                clone_memo.entry(memo_key).or_insert((id_1, id_2));
                (id_1, id_2)
            }
            (None, None) => {
                if let Some((id_1, id_2)) = clone_memo.get(&memo_key).copied() {
                    return Ok((id_1, id_2));
                }
                self.materialize_flow_only_sum_edges_with_plan(plan, node_id)?;
                let id_1 = self.clone_node_shallow_from_plan(plan, node_id)?;
                let id_2 = self.clone_node_shallow_from_plan(plan, node_id)?;
                clone_memo.insert(memo_key, (id_1, id_2));
                (id_1, id_2)
            }
            _ => {
                return Err(PyRuntimeError::new_err(
                    "Split clone received only one pre-created copy",
                ));
            }
        };

        let (node_is_product, children) = {
            let plan_node = plan
                .slot_for_node(node_id)
                .and_then(|slot| self.get_node_by_slot(plan, slot).ok());
            let node = match plan_node {
                Some(node) if node.id == node_id => node,
                _ => self.get_node(node_id)?,
            };
            (node.is_product(), node.children.clone())
        };

        let mut child_conditioned_on_1 = conditioned_on_1.clone();
        let mut child_conditioned_on_2 = conditioned_on_2.clone();
        if node_is_product {
            if let NodeKind::Product {
                conditioned_on_valued,
                ..
            } = &self.get_node(node_id)?.kind
            {
                let product_conditions = ConditionMask::from(conditioned_on_valued);
                child_conditioned_on_1.extend_from(&product_conditions);
                child_conditioned_on_2.extend_from(&product_conditions);
            }
        }

        let mut children_1 = Vec::new();
        let mut children_2 = Vec::new();

        for child in children {
            let (child_scope_contains_var, child_is_literal, child_is_sum) = {
                let child_node = self.get_node(child)?;
                let child_scope_mask = plan
                    .slot_for_node(child)
                    .map(|slot| &plan.scope_masks[slot]);
                (
                    child_scope_mask
                        .map(|mask| mask.contains(var_to_split))
                        .unwrap_or_else(|| child_node.scope.contains(&var_to_split)),
                    child_node.is_literal(),
                    child_node.is_sum(),
                )
            };

            // The selected root has already been cloned above.  Julia's
            // `deepcopy(root, depth)` recurses into a child only while that
            // child's one-based depth is strictly below the stopping depth.
            // The variable path remains private regardless of depth because
            // structural conjoin rewrites that complete path.
            let should_copy = child_scope_contains_var
                || max_depth == -1
                || curr_depth + 1 < max_depth;

            if should_copy {
                let child_memo_key = child;
                let (child_copy_1, child_copy_2) =
                    if let Some((id_1, id_2)) = clone_memo.get(&child_memo_key).copied() {
                        (id_1, id_2)
                    } else {
                        if child_is_sum {
                            self.materialize_flow_only_sum_edges_with_plan(plan, child)?;
                        }
                        let id_1 = self.clone_node_shallow_from_plan(plan, child)?;
                        let id_2 = self.clone_node_shallow_from_plan(plan, child)?;
                        clone_memo.insert(child_memo_key, (id_1, id_2));

                        if child_scope_contains_var {
                            if child_is_literal {
                                let counts =
                                    split_counts.get(&child).copied().unwrap_or([0.0, 0.0]);
                                self.get_node_mut(id_1)?.tot_flows = counts[0];
                                self.get_node_mut(id_2)?.tot_flows = counts[1];
                            } else if child_is_sum {
                                let child_edge_split_counts =
                                    self.get_copied_sum_edge_split_counts(child, var_to_split)?;

                                {
                                    let node1 = self.get_node_mut(id_1)?;
                                    if let NodeKind::Sum { flows, .. } = &mut node1.kind {
                                        for (flow, counts) in
                                            flows.iter_mut().zip(&child_edge_split_counts)
                                        {
                                            *flow = counts[0];
                                        }
                                    }
                                }
                                {
                                    let node2 = self.get_node_mut(id_2)?;
                                    if let NodeKind::Sum { flows, .. } = &mut node2.kind {
                                        for (flow, counts) in
                                            flows.iter_mut().zip(&child_edge_split_counts)
                                        {
                                            *flow = counts[1];
                                        }
                                    }
                                }

                                let sum1 = if let NodeKind::Sum { flows, .. } =
                                    &self.get_node(id_1)?.kind
                                {
                                    flows.iter().sum()
                                } else {
                                    0.0
                                };
                                let sum2 = if let NodeKind::Sum { flows, .. } =
                                    &self.get_node(id_2)?.kind
                                {
                                    flows.iter().sum()
                                } else {
                                    0.0
                                };

                                self.get_node_mut(id_1)?.tot_flows = sum1;
                                self.get_node_mut(id_2)?.tot_flows = sum2;

                                self.scale_sum_edge_statistics_to_flows(
                                    id_1,
                                    Some(var_to_split),
                                    Some(0),
                                )?;
                                self.scale_sum_edge_statistics_to_flows(
                                    id_2,
                                    Some(var_to_split),
                                    Some(1),
                                )?;

                                self.refresh_sum_weights_from_flows(
                                    id_1,
                                    Some(0.0),
                                    Some(&child_conditioned_on_1),
                                )?;
                                self.refresh_sum_weights_from_flows(
                                    id_2,
                                    Some(0.0),
                                    Some(&child_conditioned_on_2),
                                )?;
                            }
                        }

                        self.clone_subgraph_with_correct_hotpath_flows(
                            plan,
                            child,
                            var_to_split,
                            split_counts,
                            max_depth,
                            Some(id_1),
                            Some(id_2),
                            curr_depth + 1,
                            other_nodes,
                            clone_memo,
                            vars_to_split_in,
                            &child_conditioned_on_1,
                            &child_conditioned_on_2,
                        )?;
                        (id_1, id_2)
                    };

                if !child_scope_contains_var {
                    if let Some(parent_counts) = split_counts.get(&node_id).copied() {
                        increment_dictionary(other_nodes, child_copy_1, parent_counts[0]);
                        increment_dictionary(other_nodes, child_copy_2, parent_counts[1]);
                    }
                }

                children_1.push(child_copy_1);
                children_2.push(child_copy_2);
            } else {
                children_1.push(child);
                children_2.push(child);
                if let Some(parent_counts) = split_counts.get(&node_id).copied() {
                    increment_dictionary(other_nodes, child, parent_counts[0] + parent_counts[1]);
                }
            }
        }

        self.set_children_for_new_clone(copied_1, children_1)?;
        self.set_children_for_new_clone(copied_2, children_2)?;
        Ok((copied_1, copied_2))
    }

    fn cleanup_graph(
        &mut self,
        reset_flows: bool,
        reset_marginal_counts: bool,
    ) -> PyResult<bool> {
        if reset_marginal_counts {
            self.flow_only_pending_batches.clear();
        }
        let plan = self.get_traversal_plan_cached()?;
        let mut structure_changed = false;
        let root_slot = plan
            .slot_for_node(self.root)
            .ok_or_else(|| PyRuntimeError::new_err("Missing root slot in cleanup graph"))?;

        let mut flow_cache = vec![0.0; plan.node_order.len()];
        flow_cache[root_slot] = self.get_node(self.root)?.tot_flows;

        let mut condition_cache: Vec<Option<ConditionMask>> = vec![None; plan.node_order.len()];
        condition_cache[root_slot] = Some(ConditionMask::default());

        let mut active_cache = vec![false; plan.node_order.len()];
        active_cache[root_slot] = true;

        for current_slot in 0..plan.node_order.len() {
            if !active_cache[current_slot] {
                continue;
            }

            let current_node = plan.node_order[current_slot];
            let incoming_flow = flow_cache[current_slot];
            let current_conditions = condition_cache
                .get(current_slot)
                .and_then(|s| s.clone())
                .unwrap_or_default();
            let effective_flow = if reset_flows { 0.0 } else { incoming_flow };

            if !plan.node_is_sum[current_slot] && !plan.node_is_product[current_slot] {
                if self.get_node(current_node)?.is_literal() {
                    self.get_node_mut(current_node)?.tot_flows = effective_flow;
                }
                continue;
            }

            if plan.node_is_sum[current_slot] {
                if reset_marginal_counts {
                    self.reset_sum_marginal_counts(current_node)?;
                }

                let mut idxs_to_delete = Vec::new();
                let sum_children = self.get_node(current_node)?.children.clone();

                for (i, child) in sum_children.iter().enumerate() {
                    let child_node = self.get_node(*child)?;
                    if !child_node.is_product() {
                        continue;
                    }

                    let child_parent_count = child_node.parents.len();
                    let child_conditions = match &child_node.kind {
                        NodeKind::Product {
                            conditioned_on_valued,
                            ..
                        } => ConditionMask::from(conditioned_on_valued),
                        _ => ConditionMask::default(),
                    };
                    let has_contradiction =
                        current_conditions.has_contradiction_with(&child_conditions);
                    let has_redundant_condition =
                        current_conditions.has_overlap_with(&child_conditions);

                    if has_contradiction {
                        idxs_to_delete.push(i);
                        continue;
                    }

                    if has_redundant_condition && child_parent_count <= 1 {
                        let mut grand_children_to_remove = Vec::new();
                        let grand_children = self.get_node(*child)?.children.clone();
                        for (j, grand_child) in grand_children.iter().enumerate() {
                            if !self.get_node(*grand_child)?.is_conditional() {
                                continue;
                            }

                            let gval = self.get_node(*grand_child)?.value().unwrap_or(0);
                            if current_conditions.contains_signed(gval) {
                                let conditional_scope_var = self.get_node(*grand_child)?.scope[0];
                                {
                                    let child_mut = self.get_node_mut(*child)?;
                                    if let NodeKind::Product {
                                        conditioned_on,
                                        conditioned_on_valued,
                                        ..
                                    } = &mut child_mut.kind
                                    {
                                        conditioned_on.remove(&conditional_scope_var);
                                        conditioned_on_valued.remove(&gval);
                                    }
                                }
                                grand_children_to_remove.push(j);
                            }
                        }

                        for idx in grand_children_to_remove.iter().rev() {
                            let _ = self.remove_child_at(*child, *idx)?;
                        }
                        if !grand_children_to_remove.is_empty() {
                            structure_changed = true;
                        }
                    }
                }

                if !idxs_to_delete.is_empty() {
                    self.sum_remove_children_at(current_node, &idxs_to_delete)?;
                    structure_changed = true;
                }

                {
                    let node = self.get_node_mut(current_node)?;
                    if let NodeKind::Sum { weights, flows, .. } = &mut node.kind {
                        if flows.len() != weights.len() {
                            flows.resize(weights.len(), 0.0);
                        }
                        let mut total = 0.0;
                        for (flow, weight) in flows.iter_mut().zip(weights.iter()) {
                            *flow = effective_flow * *weight;
                            total += *flow;
                        }
                        node.tot_flows = total;
                    }
                }
                self.scale_sum_edge_statistics_to_flows(current_node, None, None)?;

                let (children, flows_after) = {
                    let node = self.get_node_mut(current_node)?;
                    let children = node.children.clone();
                    if let NodeKind::Sum { weights, flows, .. } = &mut node.kind {
                        if !weights.is_empty() {
                            let ws: f64 = weights.iter().sum();
                            if ws != 0.0 {
                                for w in weights.iter_mut() {
                                    *w /= ws;
                                }
                            } else {
                                let fill = 1.0 / (weights.len() as f64);
                                for w in weights.iter_mut() {
                                    *w = fill;
                                }
                            }
                            let check: f64 = weights.iter().sum();
                            if (check - 1.0).abs() >= 1e-12 {
                                return Err(PyRuntimeError::new_err(
                                    "Sum weights do not normalize to 1 in cleanup_graph",
                                ));
                            }
                        }
                        (children, flows.clone())
                    } else {
                        (children, Vec::new())
                    }
                };

                for (i, child) in children.iter().enumerate() {
                    let Some(child_slot) = plan.slot_for_node(*child) else {
                        continue;
                    };
                    active_cache[child_slot] = true;
                    let propagated_flow = flows_after.get(i).copied().unwrap_or(0.0);
                    flow_cache[child_slot] += propagated_flow;
                    match &mut condition_cache[child_slot] {
                        Some(s) => {
                            s.extend_from(&current_conditions);
                        }
                        None => {
                            condition_cache[child_slot] = Some(current_conditions.clone());
                        }
                    }
                }

                continue;
            }

            if plan.node_is_product[current_slot] {
                let (children, conditioned_values) = {
                    let node = self.get_node_mut(current_node)?;
                    let children = node.children.clone();
                    if let NodeKind::Product {
                        flows,
                        conditioned_on_valued,
                        ..
                    } = &mut node.kind
                    {
                        node.tot_flows = effective_flow;
                        if flows.len() != children.len() {
                            flows.resize(children.len(), effective_flow);
                        }
                        for flow in flows.iter_mut() {
                            *flow = effective_flow;
                        }
                        (
                            children,
                            conditioned_on_valued.iter().copied().collect::<Vec<_>>(),
                        )
                    } else {
                        (children, Vec::new())
                    }
                };

                let mut next_conditions = current_conditions.clone();
                for v in conditioned_values {
                    next_conditions.insert_signed(v);
                }

                for child in &children {
                    let Some(child_slot) = plan.slot_for_node(*child) else {
                        continue;
                    };
                    active_cache[child_slot] = true;
                    flow_cache[child_slot] += effective_flow;
                    match &mut condition_cache[child_slot] {
                        Some(s) => {
                            s.extend_from(&next_conditions);
                        }
                        None => {
                            condition_cache[child_slot] = Some(next_conditions.clone());
                        }
                    }
                }
            }
        }

        structure_changed |= self.prune_unreachable_nodes()?;
        Ok(structure_changed)
    }

}
