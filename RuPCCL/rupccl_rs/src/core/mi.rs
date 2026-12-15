impl RustCircuitCore {
    fn find_variable_with_max_mi_for_edge(
        &mut self,
        node_id: i64,
        edge_idx: usize,
        excluded_vars: &BTreeSet<i64>,
        use_child_scope_mask: bool,
    ) -> PyResult<(i64, f64)> {
        // Paper Section 3.3: X* = argmax_X MI_{i,j}(X). The structural mask
        // keeps only inter-correlations across the child decomposition.
        self.ensure_sum_edge_statistics_shape(node_id)?;
        self.ensure_sum_mask_mi_matrix_shape(node_id)?;
        let n = self.get_node(node_id)?;
        let (scope, stats_count, marginal_count, joint_count, mask_mi_matrix) = match &n.kind {
            NodeKind::Sum {
                edge_stats_count,
                edge_marginal_count,
                edge_joint_count,
                mask_mi_matrix,
                ..
            } => {
                if edge_idx >= edge_stats_count.len() {
                    return Err(PyValueError::new_err("Invalid edge index for MI lookup"));
                }
                (
                    &n.scope,
                    edge_stats_count[edge_idx],
                    edge_marginal_count[edge_idx].as_slice(),
                    edge_joint_count[edge_idx].as_slice(),
                    mask_mi_matrix.as_slice(),
                )
            }
            _ => return Ok((-1, 0.0)),
        };
        Self::find_variable_with_max_mi_from_counts(
            scope,
            stats_count,
            marginal_count,
            joint_count,
            mask_mi_matrix,
            excluded_vars,
            use_child_scope_mask,
        )
    }

    fn find_variable_with_max_mi_for_edge_excluded_local(
        &mut self,
        node_id: i64,
        edge_idx: usize,
        excluded_local: &[bool],
        use_child_scope_mask: bool,
    ) -> PyResult<(i64, f64)> {
        self.ensure_sum_edge_statistics_shape(node_id)?;
        self.ensure_sum_mask_mi_matrix_shape(node_id)?;
        let n = self.get_node(node_id)?;
        let (scope, stats_count, marginal_count, joint_count, mask_mi_matrix) = match &n.kind {
            NodeKind::Sum {
                edge_stats_count,
                edge_marginal_count,
                edge_joint_count,
                mask_mi_matrix,
                ..
            } => {
                if edge_idx >= edge_stats_count.len() {
                    return Err(PyValueError::new_err("Invalid edge index for MI lookup"));
                }
                (
                    &n.scope,
                    edge_stats_count[edge_idx],
                    edge_marginal_count[edge_idx].as_slice(),
                    edge_joint_count[edge_idx].as_slice(),
                    mask_mi_matrix.as_slice(),
                )
            }
            _ => return Ok((-1, 0.0)),
        };
        Self::find_variable_with_max_mi_from_counts_excluded_local(
            scope,
            stats_count,
            marginal_count,
            joint_count,
            mask_mi_matrix,
            excluded_local,
            use_child_scope_mask,
        )
    }

    fn find_variable_with_max_mi_from_counts(
        scope: &[i64],
        stats_count: f64,
        marginal_count: &[f64],
        joint_count: &[Vec<f64>],
        mask_mi_matrix: &[Vec<i64>],
        excluded_vars: &BTreeSet<i64>,
        use_child_scope_mask: bool,
    ) -> PyResult<(i64, f64)> {
        if stats_count < 1e-9 || marginal_count.is_empty() || scope.len() < 2 {
            return Ok((-1, 0.0));
        }
        let mut excluded_local = vec![false; scope.len()];
        for global_var in excluded_vars {
            if let Some(idx) = scope.iter().position(|s| s == global_var) {
                excluded_local[idx] = true;
            }
        }
        Self::find_variable_with_max_mi_from_counts_excluded_local(
            scope,
            stats_count,
            marginal_count,
            joint_count,
            mask_mi_matrix,
            &excluded_local,
            use_child_scope_mask,
        )
    }

    fn find_variable_with_max_mi_from_counts_excluded_local(
        scope: &[i64],
        stats_count: f64,
        marginal_count: &[f64],
        joint_count: &[Vec<f64>],
        mask_mi_matrix: &[Vec<i64>],
        excluded_local: &[bool],
        use_child_scope_mask: bool,
    ) -> PyResult<(i64, f64)> {
        // Shared implementation of the paper's MI argmax. The implementation
        // uses the structurally masked MI-row sum as its score and has no
        // configurable MI cutoff; see docs/PSEUDOCODE_MAP.md.
        if stats_count < 1e-9 || marginal_count.is_empty() || scope.len() < 2 {
            return Ok((-1, 0.0));
        }

        let p1: Vec<f64> = marginal_count.iter().map(|v| *v / stats_count).collect();
        let variance_threshold = 1e-6;
        if !p1
            .iter()
            .any(|p| *p > variance_threshold && *p < (1.0 - variance_threshold))
        {
            return Ok((-1, 0.0));
        }

        let mut scores = vec![0.0; scope.len()];
        let mut has_positive_mask = false;
        let p0: Vec<f64> = p1.iter().map(|v| 1.0 - *v).collect();
        let eps = 1e-20;
        for i in 0..scope.len() {
            let mut total = 0.0;
            for j in 0..scope.len() {
                let mask_val = if i == j || excluded_local[i] || excluded_local[j] {
                    0.0
                } else if use_child_scope_mask {
                    mask_mi_matrix[i][j] as f64
                } else {
                    1.0
                };
                if mask_val > 0.0 {
                    has_positive_mask = true;
                }
                let mut p11 = joint_count[i][j] / stats_count;
                let mut p10 = p1[i] - p11;
                let mut p01 = p1[j] - p11;
                let mut p00 = 1.0 - (p11 + p10 + p01);

                p11 = p11.clamp(eps, 1.0);
                p10 = p10.clamp(eps, 1.0);
                p01 = p01.clamp(eps, 1.0);
                p00 = p00.clamp(eps, 1.0);

                let q11 = p1[i] * p1[j] + eps;
                let q10 = p1[i] * p0[j] + eps;
                let q01 = p0[i] * p1[j] + eps;
                let q00 = p0[i] * p0[j] + eps;

                let mi = p11 * (p11 / q11).ln()
                    + p10 * (p10 / q10).ln()
                    + p01 * (p01 / q01).ln()
                    + p00 * (p00 / q00).ln();
                // PCCL multiplies the full MI row by the mask, so 0.0 * NaN
                // must remain NaN and influence numpy-style argmax below.
                total += mi * mask_val;
            }
            scores[i] = total;
        }

        if !has_positive_mask {
            return Ok((-1, 0.0));
        }

        for (idx, excluded) in excluded_local.iter().enumerate() {
            if *excluded {
                scores[idx] = f64::NEG_INFINITY;
            }
        }

        let mut best_idx = 0usize;
        let mut max_val = scores[0];
        for (idx, val) in scores.iter().enumerate().skip(1) {
            if (val.is_nan() && !max_val.is_nan()) || *val > max_val {
                max_val = *val;
                best_idx = idx;
            }
        }

        if max_val <= 0.0 {
            return Ok((-1, 0.0));
        }
        Ok((scope[best_idx], max_val))
    }

    fn find_variable_with_max_gini_impurity_gain_for_edge(
        &mut self,
        node_id: i64,
        edge_idx: usize,
        excluded_vars: &BTreeSet<i64>,
        use_child_scope_mask: bool,
    ) -> PyResult<(i64, f64)> {
        self.ensure_sum_edge_statistics_shape(node_id)?;
        self.ensure_sum_mask_mi_matrix_shape(node_id)?;
        let n = self.get_node(node_id)?;
        let (scope, stats_count, marginal_count, joint_count, mask_mi_matrix) = match &n.kind {
            NodeKind::Sum {
                edge_stats_count,
                edge_marginal_count,
                edge_joint_count,
                mask_mi_matrix,
                ..
            } => {
                if edge_idx >= edge_stats_count.len() {
                    return Err(PyValueError::new_err("Invalid edge index for Gini lookup"));
                }
                (
                    &n.scope,
                    edge_stats_count[edge_idx],
                    edge_marginal_count[edge_idx].as_slice(),
                    edge_joint_count[edge_idx].as_slice(),
                    mask_mi_matrix.as_slice(),
                )
            }
            _ => return Ok((-1, 0.0)),
        };
        Self::find_variable_with_max_gini_impurity_gain_from_counts(
            scope,
            stats_count,
            marginal_count,
            joint_count,
            mask_mi_matrix,
            excluded_vars,
            use_child_scope_mask,
        )
    }

    fn find_variable_with_max_gini_impurity_gain_for_edge_excluded_local(
        &mut self,
        node_id: i64,
        edge_idx: usize,
        excluded_local: &[bool],
        use_child_scope_mask: bool,
    ) -> PyResult<(i64, f64)> {
        self.ensure_sum_edge_statistics_shape(node_id)?;
        self.ensure_sum_mask_mi_matrix_shape(node_id)?;
        let n = self.get_node(node_id)?;
        let (scope, stats_count, marginal_count, joint_count, mask_mi_matrix) = match &n.kind {
            NodeKind::Sum {
                edge_stats_count,
                edge_marginal_count,
                edge_joint_count,
                mask_mi_matrix,
                ..
            } => {
                if edge_idx >= edge_stats_count.len() {
                    return Err(PyValueError::new_err("Invalid edge index for Gini lookup"));
                }
                (
                    &n.scope,
                    edge_stats_count[edge_idx],
                    edge_marginal_count[edge_idx].as_slice(),
                    edge_joint_count[edge_idx].as_slice(),
                    mask_mi_matrix.as_slice(),
                )
            }
            _ => return Ok((-1, 0.0)),
        };
        Self::find_variable_with_max_gini_impurity_gain_from_counts_excluded_local(
            scope,
            stats_count,
            marginal_count,
            joint_count,
            mask_mi_matrix,
            excluded_local,
            use_child_scope_mask,
        )
    }

    fn find_variable_with_max_gini_impurity_gain_from_counts(
        scope: &[i64],
        stats_count: f64,
        marginal_count: &[f64],
        joint_count: &[Vec<f64>],
        mask_mi_matrix: &[Vec<i64>],
        excluded_vars: &BTreeSet<i64>,
        use_child_scope_mask: bool,
    ) -> PyResult<(i64, f64)> {
        if stats_count < 1e-9 || scope.len() < 2 {
            return Ok((-1, 0.0));
        }
        let len = scope.len();
        let mut excluded_local = vec![false; len];
        for global_var in excluded_vars {
            if let Some(idx) = scope.iter().position(|s| s == global_var) {
                excluded_local[idx] = true;
            }
        }
        Self::find_variable_with_max_gini_impurity_gain_from_counts_excluded_local(
            scope,
            stats_count,
            marginal_count,
            joint_count,
            mask_mi_matrix,
            &excluded_local,
            use_child_scope_mask,
        )
    }

    fn find_variable_with_max_gini_impurity_gain_from_counts_excluded_local(
        scope: &[i64],
        stats_count: f64,
        marginal_count: &[f64],
        joint_count: &[Vec<f64>],
        mask_mi_matrix: &[Vec<i64>],
        excluded_local: &[bool],
        use_child_scope_mask: bool,
    ) -> PyResult<(i64, f64)> {
        if stats_count < 1e-9 || scope.len() < 2 {
            return Ok((-1, 0.0));
        }
        let len = scope.len();
        let p: Vec<f64> = marginal_count.iter().map(|v| *v / stats_count).collect();
        let variance_threshold = 1e-6;
        let has_variance: Vec<bool> = p
            .iter()
            .map(|v| *v > variance_threshold && *v < (1.0 - variance_threshold))
            .collect();
        if !has_variance.iter().any(|v| *v) {
            return Ok((-1, 0.0));
        }

        let mut unsplit_gini = vec![0.0; len];
        for i in 0..len {
            unsplit_gini[i] = 0.5
                * (marginal_count[i] * (1.0 - p[i])
                    + (stats_count - marginal_count[i]) * p[i])
                / stats_count;
        }

        let mut scores = vec![f64::NEG_INFINITY; len];
        for local_v in 0..len {
            if excluded_local[local_v] || !has_variance[local_v] {
                continue;
            }
            let count_v1 = marginal_count[local_v];
            let count_v0 = stats_count - count_v1;
            if count_v1 < 1e-9 || count_v0 < 1e-9 {
                continue;
            }

            let mut denom = 0.0;
            let mut weighted_gain = 0.0;
            for j in 0..len {
                if j == local_v {
                    continue;
                }
                if excluded_local[j] {
                    continue;
                }
                let row_weight = if use_child_scope_mask {
                    mask_mi_matrix[local_v][j] as f64
                } else {
                    1.0
                };
                if row_weight <= 0.0 {
                    continue;
                }
                let count_j_and_v1 = joint_count[j][local_v];
                let count_j_and_v0 = marginal_count[j] - count_j_and_v1;
                let p_j_given_v1 = count_j_and_v1 / count_v1;
                let p_j_given_v0 = count_j_and_v0 / count_v0;
                let split_gini_v1 = 0.5
                    * (count_j_and_v1 * (1.0 - p_j_given_v1)
                        + (count_v1 - count_j_and_v1) * p_j_given_v1)
                    / stats_count;
                let split_gini_v0 = 0.5
                    * (count_j_and_v0 * (1.0 - p_j_given_v0)
                        + (count_v0 - count_j_and_v0) * p_j_given_v0)
                    / stats_count;
                let gain = (unsplit_gini[j] - (split_gini_v1 + split_gini_v0)).max(0.0);
                weighted_gain += gain * row_weight;
                denom += row_weight;
            }
            if denom > 1e-12 {
                scores[local_v] = weighted_gain / denom;
            }
        }

        let mut best_idx = 0usize;
        let mut max_val = f64::NEG_INFINITY;
        for (idx, val) in scores.iter().enumerate() {
            if *val > max_val {
                max_val = *val;
                best_idx = idx;
            }
        }

        if !max_val.is_finite() || max_val <= 0.0 {
            return Ok((-1, 0.0));
        }
        Ok((scope[best_idx], max_val))
    }

    fn find_variable_with_max_variance_for_edge(
        &mut self,
        node_id: i64,
        edge_idx: usize,
        excluded_vars: &BTreeSet<i64>,
    ) -> PyResult<(i64, f64)> {
        self.ensure_sum_edge_statistics_shape(node_id)?;
        let n = self.get_node(node_id)?;
        let (scope, stats_count, marginal_count) = match &n.kind {
            NodeKind::Sum {
                edge_stats_count,
                edge_marginal_count,
                ..
            } => {
                if edge_idx >= edge_stats_count.len() {
                    return Err(PyValueError::new_err(
                        "Invalid edge index for variance lookup",
                    ));
                }
                (
                    &n.scope,
                    edge_stats_count[edge_idx],
                    edge_marginal_count[edge_idx].as_slice(),
                )
            }
            _ => return Ok((-1, 0.0)),
        };
        Self::find_variable_with_max_variance_from_counts(
            scope,
            stats_count,
            marginal_count,
            excluded_vars,
        )
    }

    fn find_variable_with_max_variance_from_counts(
        scope: &[i64],
        stats_count: f64,
        marginal_count: &[f64],
        excluded_vars: &BTreeSet<i64>,
    ) -> PyResult<(i64, f64)> {
        if stats_count < 1e-9 || scope.is_empty() || marginal_count.is_empty() {
            return Ok((-1, 0.0));
        }
        let mut excluded_local = vec![false; scope.len()];
        for global_var in excluded_vars {
            if let Some(idx) = scope.iter().position(|s| s == global_var) {
                excluded_local[idx] = true;
            }
        }
        Self::find_variable_with_max_variance_from_counts_excluded_local(
            scope,
            stats_count,
            marginal_count,
            &excluded_local,
        )
    }

    fn find_variable_with_max_variance_from_counts_excluded_local(
        scope: &[i64],
        stats_count: f64,
        marginal_count: &[f64],
        excluded_local: &[bool],
    ) -> PyResult<(i64, f64)> {
        if stats_count < 1e-9 || scope.is_empty() || marginal_count.is_empty() {
            return Ok((-1, 0.0));
        }

        let len = scope.len().min(marginal_count.len());
        let mut best_idx = 0usize;
        let mut max_val = f64::NEG_INFINITY;
        for i in 0..len {
            if excluded_local.get(i).copied().unwrap_or(false) {
                continue;
            }
            let p = marginal_count[i] / stats_count;
            let score = p * (1.0 - p);
            if score > max_val {
                max_val = score;
                best_idx = i;
            }
        }

        if !max_val.is_finite() || max_val <= 1e-12 {
            return Ok((-1, 0.0));
        }
        Ok((scope[best_idx], max_val))
    }
}
