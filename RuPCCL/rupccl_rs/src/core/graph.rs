impl RustCircuitCore {
    fn weights_from_flows_with_pseudocount(
        alpha: f64,
        flows: &[f64],
        total_flow: f64,
        zero_fill: Option<f64>,
        reachable_mask: Option<&[bool]>,
    ) -> Option<Vec<f64>> {
        if flows.is_empty() {
            return Some(Vec::new());
        }

        if alpha > 0.0 {
            if let Some(mask) = reachable_mask {
                let reachable_count = mask.iter().filter(|reachable| **reachable).count();
                let masked_total: f64 = flows
                    .iter()
                    .zip(mask.iter())
                    .filter_map(|(flow, reachable)| reachable.then_some(*flow))
                    .sum();
                let denom = masked_total + alpha * reachable_count as f64;
                if denom > 0.0 {
                    return Some(
                        flows
                            .iter()
                            .zip(mask.iter())
                            .map(|(flow, reachable)| {
                                if *reachable {
                                    (*flow + alpha) / denom
                                } else {
                                    0.0
                                }
                            })
                            .collect(),
                    );
                }
            }
        }

        let denom = total_flow + alpha * flows.len() as f64;
        if denom > 0.0 {
            return Some(flows.iter().map(|flow| (*flow + alpha) / denom).collect());
        }

        zero_fill.map(|fill| vec![fill; flows.len()])
    }

    fn child_reachable_under_conditions(
        &self,
        node_id: i64,
        conditioned_on: &ConditionMask,
        memo: &mut HashMap<(i64, ConditionMask), bool>,
    ) -> PyResult<bool> {
        let key = (node_id, conditioned_on.clone());
        if let Some(reachable) = memo.get(&key) {
            return Ok(*reachable);
        }

        let node = self.get_node(node_id)?;
        let reachable = if node.is_literal() || node.is_conditional() {
            let value = node.value().unwrap_or(0);
            !conditioned_on.contains_signed(-value)
        } else if node.is_product() {
            let product_conditions = match &node.kind {
                NodeKind::Product {
                    conditioned_on_valued,
                    ..
                } => ConditionMask::from(conditioned_on_valued),
                _ => ConditionMask::default(),
            };
            if conditioned_on.has_contradiction_with(&product_conditions) {
                false
            } else {
                let children = node.children.clone();
                let mut next_conditioned_on = conditioned_on.clone();
                next_conditioned_on.extend_from(&product_conditions);
                let mut all_reachable = true;
                for child in children {
                    if !self.child_reachable_under_conditions(
                        child,
                        &next_conditioned_on,
                        memo,
                    )? {
                        all_reachable = false;
                        break;
                    }
                }
                all_reachable
            }
        } else if node.is_sum() {
            let children = node.children.clone();
            let mut any_reachable = false;
            for child in children {
                if self.child_reachable_under_conditions(child, conditioned_on, memo)? {
                    any_reachable = true;
                    break;
                }
            }
            any_reachable
        } else {
            true
        };

        memo.insert(key, reachable);
        Ok(reachable)
    }

    fn reachable_child_mask(
        &self,
        node_id: i64,
        conditioned_on: &ConditionMask,
    ) -> PyResult<Vec<bool>> {
        let children = self.get_node(node_id)?.children.clone();
        let mut memo = HashMap::new();
        let mut mask = Vec::with_capacity(children.len());
        for child in children {
            mask.push(self.child_reachable_under_conditions(
                child,
                conditioned_on,
                &mut memo,
            )?);
        }
        Ok(mask)
    }

    fn sum_uses_reachable_pseudocount_mask(&self, node_id: i64) -> PyResult<bool> {
        let children = self.get_node(node_id)?.children.clone();
        if children.is_empty() {
            return Ok(false);
        }
        for child in children {
            if !self.get_node(child)?.is_literal() {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn refresh_sum_weights_from_flows(
        &mut self,
        node_id: i64,
        zero_fill: Option<f64>,
        conditioned_on: Option<&ConditionMask>,
    ) -> PyResult<()> {
        let alpha = self.weight_pseudocount;
        let reachable_mask = if alpha > 0.0 && self.sum_uses_reachable_pseudocount_mask(node_id)? {
            if let Some(conditions) = conditioned_on {
                Some(self.reachable_child_mask(node_id, conditions)?)
            } else {
                None
            }
        } else {
            None
        };
        let node = self.get_node_mut(node_id)?;
        if let NodeKind::Sum { weights, flows, .. } = &mut node.kind {
            if weights.len() != flows.len() {
                return Err(PyRuntimeError::new_err(
                    "Sum weights/flows length mismatch while refreshing weights",
                ));
            }
            if node.tot_flows == 0.0 && flows.iter().any(|flow| *flow != 0.0) {
                return Err(PyRuntimeError::new_err(
                    "Expected zero flow when tot_flows is zero",
                ));
            }
            if let Some(mask) = &reachable_mask {
                if mask.len() != flows.len() {
                    return Err(PyRuntimeError::new_err(
                        "Reachable mask length mismatch while refreshing weights",
                    ));
                }
            }
            if let Some(new_weights) =
                Self::weights_from_flows_with_pseudocount(
                    alpha,
                    flows,
                    node.tot_flows,
                    zero_fill,
                    reachable_mask.as_deref(),
                )
            {
                *weights = new_weights;
            }
            Ok(())
        } else {
            Err(PyTypeError::new_err(
                "refresh_sum_weights_from_flows expects sum node",
            ))
        }
    }

    fn sync_sum_flows_from_edge_statistics(&mut self, node_id: i64) -> PyResult<()> {
        self.ensure_sum_edge_statistics_shape(node_id)?;
        let scope_len = self.get_node(node_id)?.scope.len();
        let node = self.get_node_mut(node_id)?;
        if let NodeKind::Sum {
            flows,
            stats_count,
            marginal_count,
            joint_count,
            edge_stats_count,
            edge_marginal_count,
            edge_joint_count,
            ..
        } = &mut node.kind
        {
            *flows = edge_stats_count.clone();
            let total: f64 = edge_stats_count.iter().sum();
            node.tot_flows = total;
            *stats_count = total;

            *marginal_count = vec![0.0; scope_len];
            for row in edge_marginal_count.iter() {
                for (idx, value) in row.iter().take(scope_len).enumerate() {
                    marginal_count[idx] += *value;
                }
            }

            *joint_count = vec![vec![0.0; scope_len]; scope_len];
            for mat in edge_joint_count.iter() {
                for (i, row) in mat.iter().take(scope_len).enumerate() {
                    for (j, value) in row.iter().take(scope_len).enumerate() {
                        joint_count[i][j] += *value;
                    }
                }
            }
            Ok(())
        } else {
            Err(PyTypeError::new_err(
                "sync_sum_flows_from_edge_statistics expects sum node",
            ))
        }
    }

    fn project_edge_statistics_to_split_branch(
        source_flow: f64,
        source_marginal: &[f64],
        source_joint: &[Vec<f64>],
        split_local_idx: usize,
        branch_idx: usize,
        target_flow: f64,
    ) -> PyResult<(Vec<f64>, Vec<Vec<f64>>)> {
        // Paper Algorithm 2, lines 6--8, and Section 3.3:
        //   a+ = m_k, a- = a - m_k
        //   m+ = J[:,k], m- = m - J[:,k]
        //   J+/- = m+/- (m+/-)^T / a+/-
        let n_scope = source_marginal.len();
        if target_flow <= 1e-12 {
            return Ok((vec![0.0; n_scope], vec![vec![0.0; n_scope]; n_scope]));
        }
        if split_local_idx >= n_scope {
            return Err(PyValueError::new_err(
                "split variable local index out of bounds",
            ));
        }

        let source_flow = source_flow.max(0.0);
        let target_flow = target_flow.max(0.0);
        let mut split_joint = vec![0.0; n_scope];
        for i in 0..n_scope {
            let lhs = source_joint
                .get(split_local_idx)
                .and_then(|row| row.get(i))
                .copied()
                .unwrap_or(0.0);
            let rhs = source_joint
                .get(i)
                .and_then(|row| row.get(split_local_idx))
                .copied()
                .unwrap_or(0.0);
            split_joint[i] = 0.5 * (lhs + rhs);
        }

        let true_flow = source_joint
            .get(split_local_idx)
            .and_then(|row| row.get(split_local_idx))
            .copied()
            .unwrap_or(0.0)
            .max(0.0)
            .min(source_flow);

        let (branch_source_flow, mut branch_marginal) = match branch_idx {
            0 => {
                let mut marginal = split_joint;
                marginal[split_local_idx] = true_flow;
                (true_flow, marginal)
            }
            1 => {
                let mut marginal = source_marginal
                    .iter()
                    .enumerate()
                    .map(|(idx, value)| *value - split_joint.get(idx).copied().unwrap_or(0.0))
                    .collect::<Vec<_>>();
                marginal[split_local_idx] = 0.0;
                (source_flow - true_flow, marginal)
            }
            _ => {
                return Err(PyValueError::new_err(
                    "branch_idx must be 0 for true or 1 for false",
                ));
            }
        };

        for value in branch_marginal.iter_mut() {
            if *value < 0.0 {
                *value = 0.0;
            }
        }

        let mut projected_marginal = if branch_source_flow > 1e-12 {
            let scale = target_flow / branch_source_flow;
            branch_marginal
                .iter()
                .map(|value| *value * scale)
                .collect::<Vec<_>>()
        } else if source_flow > 1e-12 {
            let scale = target_flow / source_flow;
            source_marginal
                .iter()
                .map(|value| *value * scale)
                .collect::<Vec<_>>()
        } else {
            vec![0.0; n_scope]
        };

        for value in projected_marginal.iter_mut() {
            *value = value.max(0.0).min(target_flow);
        }
        projected_marginal[split_local_idx] = if branch_idx == 0 { target_flow } else { 0.0 };

        let mut projected_joint = vec![vec![0.0; n_scope]; n_scope];
        for i in 0..n_scope {
            for j in 0..n_scope {
                projected_joint[i][j] =
                    projected_marginal[i] * projected_marginal[j] / target_flow;
            }
            projected_joint[i][i] = projected_marginal[i];
        }

        if branch_idx == 0 {
            for i in 0..n_scope {
                projected_joint[split_local_idx][i] = projected_marginal[i];
                projected_joint[i][split_local_idx] = projected_marginal[i];
            }
            projected_joint[split_local_idx][split_local_idx] = target_flow;
        } else {
            for i in 0..n_scope {
                projected_joint[split_local_idx][i] = 0.0;
                projected_joint[i][split_local_idx] = 0.0;
            }
            projected_joint[split_local_idx][split_local_idx] = 0.0;
        }

        Ok((projected_marginal, projected_joint))
    }

    fn scale_sum_edge_statistics_to_flows(
        &mut self,
        node_id: i64,
        split_var: Option<i64>,
        branch_idx: Option<usize>,
    ) -> PyResult<()> {
        self.ensure_sum_edge_statistics_shape(node_id)?;
        let (
            scope,
            target_flows,
            old_edge_stats_count,
            old_edge_marginal_count,
            old_edge_joint_count,
            old_edge_var_error_sum,
            old_edge_var_error_count,
        ) = {
            let node = self.get_node(node_id)?;
            if let NodeKind::Sum {
                flows,
                edge_stats_count,
                edge_marginal_count,
                edge_joint_count,
                edge_var_error_sum,
                edge_var_error_count,
                ..
            } = &node.kind
            {
                (
                    node.scope.clone(),
                    flows.clone(),
                    edge_stats_count.clone(),
                    edge_marginal_count.clone(),
                    edge_joint_count.clone(),
                    edge_var_error_sum.clone(),
                    edge_var_error_count.clone(),
                )
            } else {
                return Err(PyTypeError::new_err(
                    "scale_sum_edge_statistics_to_flows expects sum node",
                ));
            }
        };

        let split_local_idx = if let Some(var) = split_var {
            let local_idx = scope.iter().position(|scope_var| *scope_var == var);
            if local_idx.is_some() && branch_idx.is_none() {
                return Err(PyValueError::new_err(
                    "branch_idx is required when split_var is provided",
                ));
            }
            local_idx
        } else {
            None
        };

        let n_scope = scope.len();
        let mut new_edge_stats_count = target_flows.clone();
        let mut new_edge_marginal_count = old_edge_marginal_count.clone();
        let mut new_edge_joint_count = old_edge_joint_count.clone();
        let mut new_edge_var_error_sum = old_edge_var_error_sum.clone();
        let mut new_edge_var_error_count = old_edge_var_error_count.clone();

        for edge_idx in 0..target_flows.len() {
            let target_flow = target_flows[edge_idx];
            let old_flow = old_edge_stats_count
                .get(edge_idx)
                .copied()
                .unwrap_or(0.0);
            if old_flow > 1e-12 {
                let scale = target_flow / old_flow;
                if let Some(local_idx) = split_local_idx {
                    let (projected_marginal, projected_joint) =
                        Self::project_edge_statistics_to_split_branch(
                            old_flow,
                            old_edge_marginal_count
                                .get(edge_idx)
                                .map(Vec::as_slice)
                                .unwrap_or(&[]),
                            old_edge_joint_count
                                .get(edge_idx)
                                .map(Vec::as_slice)
                                .unwrap_or(&[]),
                            local_idx,
                            branch_idx.unwrap_or(0),
                            target_flow,
                        )?;
                    new_edge_marginal_count[edge_idx] = projected_marginal;
                    new_edge_joint_count[edge_idx] = projected_joint;
                } else {
                    new_edge_marginal_count[edge_idx] = old_edge_marginal_count[edge_idx]
                        .iter()
                        .map(|value| *value * scale)
                        .collect();
                    new_edge_joint_count[edge_idx] = old_edge_joint_count[edge_idx]
                        .iter()
                        .map(|row| row.iter().map(|value| *value * scale).collect())
                        .collect();
                }
                new_edge_var_error_sum[edge_idx] = old_edge_var_error_sum[edge_idx]
                    .iter()
                    .map(|value| *value * scale)
                    .collect();
                new_edge_var_error_count[edge_idx] =
                    old_edge_var_error_count.get(edge_idx).copied().unwrap_or(0.0) * scale;
            } else {
                new_edge_marginal_count[edge_idx] = vec![0.0; n_scope];
                new_edge_joint_count[edge_idx] = vec![vec![0.0; n_scope]; n_scope];
                new_edge_var_error_sum[edge_idx] = vec![0.0; n_scope];
                new_edge_var_error_count[edge_idx] = 0.0;
            }
            new_edge_stats_count[edge_idx] = target_flow;
        }

        {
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
                *edge_stats_count = new_edge_stats_count;
                *edge_marginal_count = new_edge_marginal_count;
                *edge_joint_count = new_edge_joint_count;
                *edge_var_error_sum = new_edge_var_error_sum;
                *edge_var_error_count = new_edge_var_error_count;
            }
        }
        self.sync_sum_flows_from_edge_statistics(node_id)
    }

    fn capture_sum_edge_statistics(
        &mut self,
        node_id: i64,
        edge_idx: usize,
    ) -> PyResult<SumEdgeStatisticsSnapshot> {
        self.ensure_sum_edge_statistics_shape(node_id)?;
        let node = self.get_node(node_id)?;
        if let NodeKind::Sum {
            edge_stats_count,
            edge_marginal_count,
            edge_joint_count,
            edge_var_error_sum,
            edge_var_error_count,
            ..
        } = &node.kind
        {
            if edge_idx >= edge_stats_count.len() {
                return Err(PyValueError::new_err(
                    "capture_sum_edge_statistics index out of bounds",
                ));
            }
            Ok(SumEdgeStatisticsSnapshot {
                stats_count: edge_stats_count[edge_idx],
                marginal_count: edge_marginal_count[edge_idx].clone(),
                joint_count: edge_joint_count[edge_idx].clone(),
                var_error_sum: edge_var_error_sum[edge_idx].clone(),
                var_error_count: edge_var_error_count[edge_idx],
            })
        } else {
            Err(PyTypeError::new_err(
                "capture_sum_edge_statistics expects sum node",
            ))
        }
    }

    fn write_sum_edge_statistics(
        &mut self,
        node_id: i64,
        edge_idx: usize,
        stats: &SumEdgeStatisticsSnapshot,
        target_flow: f64,
        split_var: Option<i64>,
        branch_idx: Option<usize>,
    ) -> PyResult<()> {
        self.ensure_sum_edge_statistics_shape(node_id)?;
        let scope = self.get_node(node_id)?.scope.clone();
        let split_local_idx = if let Some(var) = split_var {
            let local_idx = scope.iter().position(|scope_var| *scope_var == var);
            if local_idx.is_some() && branch_idx.is_none() {
                return Err(PyValueError::new_err(
                    "branch_idx is required when split_var is provided",
                ));
            }
            local_idx
        } else {
            None
        };
        let n_scope = scope.len();

        let (mut marginal, mut joint, mut error_sum, error_count) =
            if stats.stats_count > 1e-12 {
                let scale = target_flow / stats.stats_count;
                let (marginal, joint) = if let Some(local_idx) = split_local_idx {
                    Self::project_edge_statistics_to_split_branch(
                        stats.stats_count,
                        &stats.marginal_count,
                        &stats.joint_count,
                        local_idx,
                        branch_idx.unwrap_or(0),
                        target_flow,
                    )?
                } else {
                    (
                        stats
                            .marginal_count
                            .iter()
                            .map(|value| *value * scale)
                            .collect::<Vec<_>>(),
                        stats
                            .joint_count
                            .iter()
                            .map(|row| row.iter().map(|value| *value * scale).collect())
                            .collect::<Vec<Vec<f64>>>(),
                    )
                };
                (
                    marginal,
                    joint,
                    stats
                        .var_error_sum
                        .iter()
                        .map(|value| *value * scale)
                        .collect::<Vec<_>>(),
                    stats.var_error_count * scale,
                )
            } else {
                (
                    vec![0.0; n_scope],
                    vec![vec![0.0; n_scope]; n_scope],
                    vec![0.0; n_scope],
                    0.0,
                )
            };

        marginal.resize(n_scope, 0.0);
        joint.resize_with(n_scope, || vec![0.0; n_scope]);
        for row in joint.iter_mut() {
            row.resize(n_scope, 0.0);
        }
        error_sum.resize(n_scope, 0.0);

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
                    "write_sum_edge_statistics index out of bounds",
                ));
            }
            edge_stats_count[edge_idx] = target_flow;
            edge_marginal_count[edge_idx] = marginal;
            edge_joint_count[edge_idx] = joint;
            edge_var_error_sum[edge_idx] = error_sum;
            edge_var_error_count[edge_idx] = error_count;
        } else {
            return Err(PyTypeError::new_err(
                "write_sum_edge_statistics expects sum node",
            ));
        }
        Ok(())
    }

    fn refresh_all_sum_weights_from_flows_with_conditions(&mut self) -> PyResult<()> {
        if self.weight_pseudocount <= 0.0 {
            return Ok(());
        }
        let plan = self.get_traversal_plan_cached()?;
        let condition_cache = self.get_condition_cache_slots_cached(plan.as_ref())?;
        let sum_slots = plan.sum_slots.clone();
        for slot in sum_slots {
            let node_id = plan.node_order[slot];
            self.refresh_sum_weights_from_flows(
                node_id,
                None,
                Some(&condition_cache[slot]),
            )?;
        }
        Ok(())
    }

    fn get_node(&self, node_id: i64) -> PyResult<&Node> {
        self.nodes
            .get(&node_id)
            .ok_or_else(|| PyValueError::new_err(format!("Unknown node id: {node_id}")))
    }

    fn get_node_mut(&mut self, node_id: i64) -> PyResult<&mut Node> {
        self.nodes
            .get_mut(&node_id)
            .ok_or_else(|| PyValueError::new_err(format!("Unknown node id: {node_id}")))
    }

    fn get_node_by_slot<'a>(&'a self, plan: &TraversalPlanCache, slot: usize) -> PyResult<&'a Node> {
        let node_index = *plan.node_indices.get(slot).ok_or_else(|| {
            PyRuntimeError::new_err("Missing node index in traversal plan")
        })?;
        self.nodes
            .get_index(node_index)
            .map(|(_, n)| n)
            .ok_or_else(|| PyRuntimeError::new_err("Traversal plan node index out of bounds"))
    }

    fn get_node_by_slot_mut<'a>(
        &'a mut self,
        plan: &TraversalPlanCache,
        slot: usize,
    ) -> PyResult<&'a mut Node> {
        let node_index = *plan.node_indices.get(slot).ok_or_else(|| {
            PyRuntimeError::new_err("Missing node index in traversal plan")
        })?;
        self.nodes
            .get_index_mut(node_index)
            .map(|(_, n)| n)
            .ok_or_else(|| PyRuntimeError::new_err("Traversal plan node index out of bounds"))
    }

    fn next_id(&mut self) -> i64 {
        let id = self.next_node_id;
        self.next_node_id += 1;
        id
    }

    fn insert_node(&mut self, node: Node) {
        let id = node.id;
        let children = node.children.clone();
        self.nodes.insert(id, node);
        for child in children {
            if let Some(ch) = self.nodes.get_mut(&child) {
                if !ch.parents.contains(&id) {
                    ch.parents.push(id);
                }
            }
        }
    }

    fn add_parent_link(&mut self, child: i64, parent: i64) {
        if let Some(ch) = self.nodes.get_mut(&child) {
            if !ch.parents.contains(&parent) {
                ch.parents.push(parent);
            }
        }
    }

    fn remove_parent_link_if_unreferenced(&mut self, child: i64, parent: i64) {
        let still_referenced = if let Some(parent_node) = self.nodes.get(&parent) {
            parent_node.children.contains(&child)
        } else {
            false
        };
        if !still_referenced {
            if let Some(ch) = self.nodes.get_mut(&child) {
                ch.parents.retain(|p| *p != parent);
            }
        }
    }

    fn set_children_for_new_clone(&mut self, parent: i64, new_children: Vec<i64>) -> PyResult<()> {
        {
            let p = self.get_node_mut(parent)?;
            p.children = new_children.clone();
        }

        for new_child in new_children {
            self.add_parent_link(new_child, parent);
        }
        Ok(())
    }

    fn append_child(&mut self, parent: i64, child: i64) -> PyResult<()> {
        {
            let p = self.get_node_mut(parent)?;
            p.children.push(child);
        }
        self.add_parent_link(child, parent);
        Ok(())
    }

    fn replace_child(&mut self, parent: i64, idx: usize, child: i64) -> PyResult<()> {
        let old_child = {
            let p = self.get_node_mut(parent)?;
            if idx >= p.children.len() {
                return Err(PyValueError::new_err("replace_child index out of bounds"));
            }
            let old = p.children[idx];
            p.children[idx] = child;
            old
        };

        self.add_parent_link(child, parent);
        self.remove_parent_link_if_unreferenced(old_child, parent);
        Ok(())
    }

    fn remove_child_at(&mut self, parent: i64, idx: usize) -> PyResult<i64> {
        let child = {
            let p = self.get_node_mut(parent)?;
            if idx >= p.children.len() {
                return Err(PyValueError::new_err("remove_child_at index out of bounds"));
            }
            p.children.remove(idx)
        };
        self.remove_parent_link_if_unreferenced(child, parent);
        Ok(child)
    }

    fn sum_append_child(
        &mut self,
        node_id: i64,
        child: i64,
        weight: f64,
        flow: f64,
    ) -> PyResult<()> {
        self.append_child(node_id, child)?;
        let node = self.get_node_mut(node_id)?;
        match &mut node.kind {
            NodeKind::Sum { weights, flows, .. } => {
                weights.push(weight);
                flows.push(flow);
                self.ensure_sum_edge_statistics_shape(node_id)?;
                {
                    let node = self.get_node_mut(node_id)?;
                    if let NodeKind::Sum {
                        edge_stats_count, ..
                    } = &mut node.kind
                    {
                        if let Some(last) = edge_stats_count.last_mut() {
                            *last = flow;
                        }
                    }
                }
                self.sync_sum_flows_from_edge_statistics(node_id)?;
                Ok(())
            }
            _ => Err(PyTypeError::new_err(
                "sum_append_child called on non-sum node",
            )),
        }
    }

    fn sum_remove_child(&mut self, node_id: i64, idx: usize) -> PyResult<()> {
        let _ = self.remove_child_at(node_id, idx)?;
        let node = self.get_node_mut(node_id)?;
        match &mut node.kind {
            NodeKind::Sum {
                weights,
                flows,
                edge_stats_count,
                edge_marginal_count,
                edge_joint_count,
                edge_var_error_sum,
                edge_var_error_count,
                ..
            } => {
                if idx >= weights.len() || idx >= flows.len() {
                    return Err(PyValueError::new_err(
                        "sum_remove_child index out of bounds",
                    ));
                }
                weights.remove(idx);
                flows.remove(idx);
                if idx < edge_stats_count.len() {
                    edge_stats_count.remove(idx);
                }
                if idx < edge_marginal_count.len() {
                    edge_marginal_count.remove(idx);
                }
                if idx < edge_joint_count.len() {
                    edge_joint_count.remove(idx);
                }
                if idx < edge_var_error_sum.len() {
                    edge_var_error_sum.remove(idx);
                }
                if idx < edge_var_error_count.len() {
                    edge_var_error_count.remove(idx);
                }
                self.ensure_sum_edge_statistics_shape(node_id)?;
                self.sync_sum_flows_from_edge_statistics(node_id)?;
                Ok(())
            }
            _ => Err(PyTypeError::new_err(
                "sum_remove_child called on non-sum node",
            )),
        }
    }

    fn sum_remove_children_at(&mut self, node_id: i64, idxs: &[usize]) -> PyResult<()> {
        if idxs.is_empty() {
            return Ok(());
        }

        let mut removed_children = Vec::with_capacity(idxs.len());
        let mut needs_shape_fix = false;
        {
            let node = self.get_node_mut(node_id)?;
            let n_children = node.children.len();
            let mut last_idx = None;
            for idx in idxs {
                if *idx >= n_children {
                    return Err(PyValueError::new_err(
                        "sum_remove_children_at index out of bounds",
                    ));
                }
                if last_idx.is_some_and(|prev| prev >= *idx) {
                    return Err(PyValueError::new_err(
                        "sum_remove_children_at expects strictly ascending indices",
                    ));
                }
                last_idx = Some(*idx);
            }

            match &mut node.kind {
                NodeKind::Sum {
                    weights,
                    flows,
                    edge_stats_count,
                    edge_marginal_count,
                    edge_joint_count,
                    edge_var_error_sum,
                    edge_var_error_count,
                    ..
                } => {
                    for idx in idxs.iter().rev() {
                        removed_children.push(node.children.remove(*idx));
                        weights.remove(*idx);
                        flows.remove(*idx);

                        if *idx < edge_stats_count.len() {
                            edge_stats_count.remove(*idx);
                        } else {
                            needs_shape_fix = true;
                        }
                        if *idx < edge_marginal_count.len() {
                            edge_marginal_count.remove(*idx);
                        } else {
                            needs_shape_fix = true;
                        }
                        if *idx < edge_joint_count.len() {
                            edge_joint_count.remove(*idx);
                        } else {
                            needs_shape_fix = true;
                        }
                        if *idx < edge_var_error_sum.len() {
                            edge_var_error_sum.remove(*idx);
                        } else {
                            needs_shape_fix = true;
                        }
                        if *idx < edge_var_error_count.len() {
                            edge_var_error_count.remove(*idx);
                        } else {
                            needs_shape_fix = true;
                        }
                    }

                    let remaining = node.children.len();
                    needs_shape_fix |= edge_stats_count.len() != remaining
                        || edge_marginal_count.len() != remaining
                        || edge_joint_count.len() != remaining
                        || edge_var_error_sum.len() != remaining
                        || edge_var_error_count.len() != remaining;
                }
                _ => {
                    return Err(PyTypeError::new_err(
                        "sum_remove_children_at called on non-sum node",
                    ));
                }
            }
        }

        for child in removed_children {
            self.remove_parent_link_if_unreferenced(child, node_id);
        }
        if needs_shape_fix {
            self.ensure_sum_edge_statistics_shape(node_id)?;
        }
        self.sync_sum_flows_from_edge_statistics(node_id)?;
        Ok(())
    }

    fn invalidate_topological_cache(&mut self) {
        self.traversal_plan_cache = None;
        self.condition_cache_slots = None;
    }

    fn rebuild_reachable_parent_links(&mut self) -> PyResult<()> {
        let mut reachable: HashSet<i64> = HashSet::new();
        let mut parent_links: HashMap<i64, Vec<i64>> = HashMap::new();
        let mut stack = vec![self.root];

        while let Some(node_id) = stack.pop() {
            if !reachable.insert(node_id) {
                continue;
            }

            let children = self.get_node(node_id)?.children.clone();
            for child in children {
                parent_links.entry(child).or_default().push(node_id);
                if !reachable.contains(&child) {
                    stack.push(child);
                }
            }
        }

        for node_id in &reachable {
            self.get_node_mut(*node_id)?.parents.clear();
        }

        for (child, parents) in parent_links {
            if !reachable.contains(&child) {
                continue;
            }
            let node = self.get_node_mut(child)?;
            for parent in parents {
                if !node.parents.contains(&parent) {
                    node.parents.push(parent);
                }
            }
        }

        if reachable.contains(&self.root) {
            self.get_node_mut(self.root)?.parents.clear();
        }

        Ok(())
    }

    fn prune_unreachable_nodes(&mut self) -> PyResult<bool> {
        let mut reachable: HashSet<i64> = HashSet::new();
        let mut stack = vec![self.root];

        while let Some(node_id) = stack.pop() {
            if !reachable.insert(node_id) {
                continue;
            }

            let children = self.get_node(node_id)?.children.clone();
            for child in children {
                if !reachable.contains(&child) {
                    stack.push(child);
                }
            }
        }

        if reachable.len() == self.nodes.len() {
            return Ok(false);
        }

        self.nodes.retain(|node_id, _| reachable.contains(node_id));
        if self
            .max_flow
            .as_ref()
            .is_some_and(|max_flow| !reachable.contains(&max_flow.node_id))
        {
            self.max_flow = None;
        }
        self.invalidate_topological_cache();
        Ok(true)
    }

    fn get_topological_nodes_cached(&mut self) -> PyResult<Vec<i64>> {
        Ok(self.get_traversal_plan_cached()?.node_order.clone())
    }

    fn get_traversal_plan_cached(&mut self) -> PyResult<Arc<TraversalPlanCache>> {
        if let Some(plan) = &self.traversal_plan_cache {
            return Ok(plan.clone());
        }

        let dense_len = self.next_node_id.max(self.root + 1).max(1) as usize + 1;
        let mut reachable_dense = vec![false; dense_len];
        let mut reachable_count: usize = 0;
        let mut indegree_dense = vec![0i64; dense_len];
        let mut node_index_dense = vec![usize::MAX; dense_len];
        let mut children_dense: Vec<Vec<i64>> = vec![Vec::new(); dense_len];
        let mut stack = vec![self.root];

        while let Some(node_id) = stack.pop() {
            let node_idx = node_id as usize;
            if node_idx >= dense_len {
                return Err(PyRuntimeError::new_err(
                    "Node id exceeded dense traversal cache bounds",
                ));
            }
            if reachable_dense[node_idx] {
                continue;
            }
            reachable_dense[node_idx] = true;
            reachable_count += 1;

            let node_index = self.nodes.get_index_of(&node_id).ok_or_else(|| {
                PyRuntimeError::new_err("Missing node index while building traversal plan")
            })?;
            node_index_dense[node_idx] = node_index;
            let children = self
                .nodes
                .get_index(node_index)
                .map(|(_, node)| node.children.clone())
                .ok_or_else(|| {
                    PyRuntimeError::new_err("Missing node while building traversal plan")
                })?;
            children_dense[node_idx] = children;
            for child in &children_dense[node_idx] {
                let child = *child;
                let child_idx = child as usize;
                if child_idx >= dense_len {
                    return Err(PyRuntimeError::new_err(
                        "Child id exceeded dense traversal cache bounds",
                    ));
                }
                indegree_dense[child_idx] += 1;
                if !reachable_dense[child_idx] {
                    stack.push(child);
                }
            }
        }

        let mut queue: Vec<i64> = Vec::with_capacity(reachable_count);
        queue.push(self.root);

        let mut topo = Vec::new();
        let mut idx = 0;
        while idx < queue.len() {
            let node_id = queue[idx];
            idx += 1;
            topo.push(node_id);

            for child in &children_dense[node_id as usize] {
                let child = *child;
                let child_idx = child as usize;
                indegree_dense[child_idx] -= 1;
                if indegree_dense[child_idx] == 0 {
                    queue.push(child);
                }
            }
        }

        if topo.len() != reachable_count {
            return Err(PyValueError::new_err(
                "Cycle detected in circuit graph; topological sort failed.",
            ));
        }

        let node_slots: HashMap<i64, usize> = HashMap::new();
        let mut node_slot_dense = vec![usize::MAX; dense_len];
        for (slot, node_id) in topo.iter().enumerate() {
            node_slot_dense[*node_id as usize] = slot;
        }

        let mut node_indices: Vec<usize> = Vec::with_capacity(topo.len());
        for node_id in &topo {
            let idx = node_index_dense[*node_id as usize];
            if idx == usize::MAX {
                return Err(PyRuntimeError::new_err(
                    "Missing dense node index while building traversal plan",
                ));
            }
            node_indices.push(idx);
        }

        let mut child_slots: Vec<Vec<usize>> = Vec::with_capacity(topo.len());
        for node_id in &topo {
            let children = &children_dense[*node_id as usize];
            let mut slots = Vec::with_capacity(children.len());
            for child in children {
                let cslot = node_slot_dense
                    .get(*child as usize)
                    .copied()
                    .filter(|slot| *slot != usize::MAX)
                    .ok_or_else(|| {
                    PyRuntimeError::new_err("Missing child slot while building traversal plan")
                })?;
                slots.push(cslot);
            }
            child_slots.push(slots);
        }

        let mut depth_rev = vec![0usize; topo.len()];
        for slot in (0..topo.len()).rev() {
            let mut max_child_depth = 0usize;
            for child_slot in &child_slots[slot] {
                max_child_depth = max_child_depth.max(depth_rev[*child_slot] + 1);
            }
            depth_rev[slot] = max_child_depth;
        }

        let max_depth = depth_rev.iter().copied().max().unwrap_or(0);
        let mut levels_rev = vec![Vec::<usize>::new(); max_depth + 1];
        for (slot, depth) in depth_rev.iter().copied().enumerate() {
            levels_rev[depth].push(slot);
        }

        let mut node_is_sum = Vec::with_capacity(topo.len());
        let mut node_is_product = Vec::with_capacity(topo.len());
        let mut sum_slots = Vec::new();
        let mut product_slots = Vec::new();
        let mut product_created_at = Vec::with_capacity(topo.len());
        let mut sum_scope_cols = Vec::with_capacity(topo.len());
        let mut scope_masks = Vec::with_capacity(topo.len());
        let mut product_condition_masks = Vec::with_capacity(topo.len());
        for (slot, _node_id) in topo.iter().enumerate() {
            let node = self
                .nodes
                .get_index(node_indices[slot])
                .map(|(_, node)| node)
                .ok_or_else(|| {
                    PyRuntimeError::new_err("Missing indexed node while building traversal plan")
                })?;
            let is_sum = node.is_sum();
            let is_product = node.is_product();
            node_is_sum.push(is_sum);
            node_is_product.push(is_product);
            if is_sum {
                sum_slots.push(slot);
                sum_scope_cols.push(node.scope.iter().map(|v| *v as usize).collect());
            } else {
                sum_scope_cols.push(Vec::new());
            }
            if is_product {
                product_slots.push(slot);
            }
            if let NodeKind::Product {
                created_at_iteration,
                ..
            } = &node.kind
            {
                product_created_at.push(*created_at_iteration);
            } else {
                product_created_at.push(f64::NEG_INFINITY);
            }
            scope_masks.push(VarBitSet::from(node.scope.as_slice()));
            if let NodeKind::Product {
                conditioned_on_valued,
                ..
            } = &node.kind
            {
                product_condition_masks.push(ConditionMask::from(conditioned_on_valued));
            } else {
                product_condition_masks.push(ConditionMask::default());
            }
        }

        let plan = Arc::new(TraversalPlanCache {
            node_order: topo.clone(),
            node_indices,
            node_slots,
            node_slot_dense,
            child_slots,
            levels_rev,
            node_is_sum,
            node_is_product,
            sum_slots,
            product_slots,
            product_created_at,
            sum_scope_cols,
            scope_masks,
            product_condition_masks,
        });

        self.condition_cache_slots = None;
        self.traversal_plan_cache = Some(plan.clone());
        Ok(plan)
    }

    fn get_condition_cache_slots_cached(
        &mut self,
        plan: &TraversalPlanCache,
    ) -> PyResult<Arc<Vec<ConditionMask>>> {
        if let Some(cache) = &self.condition_cache_slots {
            return Ok(cache.clone());
        }

        let mut cache_slots: Vec<ConditionMask> =
            vec![ConditionMask::default(); plan.node_order.len()];
        for slot in 0..plan.node_order.len() {
            let parent_conditions = {
                let node = self.get_node_by_slot(plan, slot)?;
                if let Some(parent) = node.parents.first() {
                    if let Some(parent_slot) = plan.slot_for_node(*parent) {
                        cache_slots[parent_slot].clone()
                    } else {
                        ConditionMask::default()
                    }
                } else {
                    ConditionMask::default()
                }
            };

            let mut conditioned_on = parent_conditions;
            if plan.node_is_product[slot] {
                conditioned_on.extend_from(&plan.product_condition_masks[slot]);
            }
            cache_slots[slot] = conditioned_on;
        }

        let cache_slots = Arc::new(cache_slots);
        self.condition_cache_slots = Some(cache_slots.clone());
        Ok(cache_slots)
    }

    fn mark_cleanup_pending(&mut self, reset_flows: bool, reset_marginal_counts: bool) {
        self.pending_full_cleanup = true;
        self.pending_reset_flows = self.pending_reset_flows || reset_flows;
        self.pending_reset_marginal_counts =
            self.pending_reset_marginal_counts || reset_marginal_counts;
    }

    fn reset_flow_state_fast(&mut self, reset_marginal_counts: bool) -> PyResult<()> {
        if reset_marginal_counts {
            self.flow_only_pending_batches.clear();
        }
        let node_order = self.get_topological_nodes_cached()?;
        for node_id in node_order {
            let node = self.get_node_mut(node_id)?;
            node.tot_flows = 0.0;
            match &mut node.kind {
                NodeKind::Sum {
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
                } => {
                    for f in flows.iter_mut() {
                        *f = 0.0;
                    }
                    if reset_marginal_counts {
                        *stats_count = 0.0;
                        for x in marginal_count.iter_mut() {
                            *x = 0.0;
                        }
                        for row in joint_count.iter_mut() {
                            for x in row.iter_mut() {
                                *x = 0.0;
                            }
                        }
                        for x in edge_stats_count.iter_mut() {
                            *x = 0.0;
                        }
                        for row in edge_marginal_count.iter_mut() {
                            for x in row.iter_mut() {
                                *x = 0.0;
                            }
                        }
                        for mat in edge_joint_count.iter_mut() {
                            for row in mat.iter_mut() {
                                for x in row.iter_mut() {
                                    *x = 0.0;
                                }
                            }
                        }
                        for row in edge_var_error_sum.iter_mut() {
                            for x in row.iter_mut() {
                                *x = 0.0;
                            }
                        }
                        for x in edge_var_error_count.iter_mut() {
                            *x = 0.0;
                        }
                    }
                }
                NodeKind::Product { flows, .. } => {
                    for f in flows.iter_mut() {
                        *f = 0.0;
                    }
                }
                NodeKind::Literal { .. } | NodeKind::Conditional { .. } => {}
            }
        }
        Ok(())
    }

    fn apply_pending_flow_reset_if_needed(&mut self) -> PyResult<()> {
        if self.pending_full_cleanup {
            return self.sync_full_internal();
        }
        if !self.pending_reset_flows {
            return Ok(());
        }
        self.reset_flow_state_fast(self.pending_reset_marginal_counts)?;
        self.pending_reset_flows = false;
        self.pending_reset_marginal_counts = false;
        Ok(())
    }

    fn sync_full_internal(&mut self) -> PyResult<()> {
        if self.pending_reset_flows || self.pending_reset_marginal_counts {
            let resetting_marginal_counts = self.pending_reset_marginal_counts;
            if !resetting_marginal_counts {
                self.materialize_all_flow_only_pending_batches()?;
            }
            let cleanup_start = Instant::now();
            let structure_changed =
                self.cleanup_graph(self.pending_reset_flows, self.pending_reset_marginal_counts)?;
            self.transform_timing.cleanup_s += cleanup_start.elapsed().as_secs_f64();
            self.pending_reset_flows = false;
            self.pending_reset_marginal_counts = false;
            self.pending_full_cleanup = false;
            if structure_changed {
                self.refresh_graph_links_after_structure_change()?;
            }
            return Ok(());
        }

        if self.pending_full_cleanup {
            self.materialize_all_flow_only_pending_batches()?;
            let cleanup_start = Instant::now();
            let structure_changed = self.cleanup_graph(false, false)?;
            self.transform_timing.cleanup_s += cleanup_start.elapsed().as_secs_f64();
            self.pending_full_cleanup = false;
            if structure_changed {
                self.refresh_graph_links_after_structure_change()?;
            }
            return Ok(());
        }
        self.materialize_all_flow_only_pending_batches()?;
        Ok(())
    }

    fn validate_input_width(&self, x: &InputBatch) -> PyResult<()> {
        if x.rows() == 0 {
            return Ok(());
        }
        let required_cols = self
            .get_node(self.root)?
            .scope
            .iter()
            .copied()
            .max()
            .map(|v| v as usize + 1)
            .unwrap_or(0);
        if x.cols() < required_cols {
            return Err(PyValueError::new_err(format!(
                "Input matrix has {} columns but circuit requires at least {}",
                x.cols(),
                required_cols
            )));
        }
        Ok(())
    }
}
