#[pyclass(module = "rupccl._core", name = "RustCircuitCore")]
#[derive(Debug)]
struct RustCircuitCore {
    root: i64,
    nodes: IndexMap<i64, Node>,
    next_node_id: i64,
    max_flow: Option<MaxFlow>,
    splits_performed: i64,
    max_splits: i64,
    minimum_iterations_until_merge: i64,
    minimum_iterations_until_repeat_split: i64,
    max_merges_per_merge: i64,
    iteration: i64,
    weight_pseudocount: f64,
    traversal_plan_cache: Option<Arc<TraversalPlanCache>>,
    condition_cache_slots: Option<Arc<Vec<ConditionMask>>>,
    transform_timing: TransformTiming,
    forward_scratch: ForwardScratch,
    pending_full_cleanup: bool,
    pending_reset_flows: bool,
    pending_reset_marginal_counts: bool,
    last_split_candidate_was_fallback: bool,
    flow_only_pending_batches: Vec<FlowOnlyPendingBatch>,
    capability_constraints: bool,
}

#[pymethods]
impl RustCircuitCore {
    #[staticmethod]
    #[pyo3(signature = (
        vtree,
        max_splits=200,
        minimum_iterations_until_merge=100,
        minimum_iterations_until_repeat_split=100,
        clt_initialization=false,
        weight_pseudocount=0.0,
        max_merges_per_merge=1,
    ))]
    fn init_from_vtree(
        vtree: &RustVTree,
        max_splits: i64,
        minimum_iterations_until_merge: i64,
        minimum_iterations_until_repeat_split: i64,
        clt_initialization: bool,
        weight_pseudocount: f64,
        max_merges_per_merge: i64,
    ) -> PyResult<Self> {
        if !weight_pseudocount.is_finite() || weight_pseudocount < 0.0 {
            return Err(PyValueError::new_err(
                "weight_pseudocount must be a finite non-negative value",
            ));
        }
        let mut circ = Self {
            root: -1,
            nodes: IndexMap::new(),
            next_node_id: 1,
            max_flow: None,
            splits_performed: 0,
            max_splits,
            minimum_iterations_until_merge,
            minimum_iterations_until_repeat_split,
            max_merges_per_merge,
            iteration: 0,
            weight_pseudocount,
            traversal_plan_cache: None,
            condition_cache_slots: None,
            transform_timing: TransformTiming::default(),
            forward_scratch: ForwardScratch::default(),
            pending_full_cleanup: false,
            pending_reset_flows: false,
            pending_reset_marginal_counts: false,
            last_split_candidate_was_fallback: false,
            flow_only_pending_batches: Vec::new(),
            capability_constraints: false,
        };

        let root = circ.build_from_vtree(vtree, vtree.root, clt_initialization)?;
        circ.root = root;
        circ.refresh_graph_links_after_structure_change()?;
        circ.refresh_all_sum_weights_from_flows_with_conditions()?;
        Ok(circ)
    }

    fn count_nodes(&mut self) -> PyResult<usize> {
        self.sync_structural_state_for_query()?;
        let mut visited = HashSet::new();
        self.count_nodes_helper(self.root, &mut visited)
    }

    fn count_parameters(&mut self) -> PyResult<usize> {
        self.sync_structural_state_for_query()?;
        self.count_parameters_from_node(self.root)
    }

    fn decay_statistics(&mut self, decay_factor: f64) -> PyResult<()> {
        // Paper Algorithm 1, line 14, and Section 3.5: multiply aggregate,
        // marginal, joint, and approximation-error statistics by lambda.
        if decay_factor == 1.0 {
            return Ok(());
        }
        self.materialize_all_flow_only_pending_batches()?;
        let plan = self.get_traversal_plan_cached()?;
        let node_order = plan.node_order.clone();
        for node_id in node_order {
            if self.get_node(node_id)?.is_sum() {
                self.ensure_sum_edge_statistics_shape(node_id)?;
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
                        for x in edge_stats_count.iter_mut() {
                            *x *= decay_factor;
                        }
                        for row in edge_marginal_count.iter_mut() {
                            for x in row.iter_mut() {
                                *x *= decay_factor;
                            }
                        }
                        for mat in edge_joint_count.iter_mut() {
                            for row in mat.iter_mut() {
                                for x in row.iter_mut() {
                                    *x *= decay_factor;
                                }
                            }
                        }
                        for row in edge_var_error_sum.iter_mut() {
                            for x in row.iter_mut() {
                                *x *= decay_factor;
                            }
                        }
                        for x in edge_var_error_count.iter_mut() {
                            *x *= decay_factor;
                        }
                    }
                }
                self.sync_sum_flows_from_edge_statistics(node_id)?;
            } else {
                let node = self.get_node_mut(node_id)?;
                node.tot_flows *= decay_factor;
                if let NodeKind::Product { flows, .. } = &mut node.kind {
                    for flow in flows.iter_mut() {
                        *flow *= decay_factor;
                    }
                }
            }
        }
        Ok(())
    }

    fn forward_log<'py>(
        &mut self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x_data = extract_input_batch(x)?;
        self.apply_pending_flow_reset_if_needed()?;
        let out = py.allow_threads(|| self.forward_log_internal(&x_data))?;
        Ok(PyArray1::from_vec_bound(py, out))
    }

    fn update(
        &mut self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        // Paper Algorithm 1, line 13, and Section 3.2. This fused pass updates
        // F=(a,m,J), re-estimates weights, and stores the next (e*, X*) split
        // candidate. The trainer consumes that candidate on its next step.
        let x_data = extract_input_batch(x)?;
        self.apply_pending_flow_reset_if_needed()?;
        let _ = py.allow_threads(|| {
            self.forward_with_weight_updates_impl(
                &x_data,
                true,
                "flow_only",
                false,
                false,
                None,
            )
        })?;
        Ok(())
    }

    fn split(&mut self, max_depth: i64) -> PyResult<()> {
        // Paper Algorithm 1, lines 4--6, dispatching paper Algorithm 2.
        // ``max_flow`` is the previously selected (e*, X*) pair.
        if max_depth < -1 {
            return Err(PyValueError::new_err(
                "max_depth must be -1 (unbounded) or non-negative",
            ));
        }
        // The historical Python-facing value counted the parent sum as the
        // first level, while LogicCircuits.deepcopy counts the selected
        // product root as depth one.  Translate to the Julia convention and
        // retain both 1 and the former suite value 2 as aliases for copying
        // only that parameter-free product root.
        let julia_copy_depth = if max_depth > 1 {
            max_depth - 1
        } else {
            max_depth
        };
        self.transform_timing.reset();
        if self.pending_full_cleanup
            || self.pending_reset_flows
            || self.pending_reset_marginal_counts
        {
            self.sync_full_internal()?;
        }
        if self.max_flow.is_none()
            || (self.splits_performed >= self.max_splits && self.max_splits != -1)
        {
            return Ok(());
        }
        self.materialize_all_flow_only_pending_batches()?;
        let max_flow = self.max_flow.clone().unwrap();
        self.splits_performed += 1;

        self.split_based_on_edge(
            max_flow.node_id,
            max_flow.child_idx,
            max_flow.var_to_split,
            julia_copy_depth,
        )?;
        self.refresh_graph_links_after_structure_change()?;
        if cleanup_is_lazy() {
            self.mark_cleanup_pending(false, false);
        } else {
            let cleanup_start = Instant::now();
            let cleanup_changed = self.cleanup_graph(false, false)?;
            self.transform_timing.cleanup_s += cleanup_start.elapsed().as_secs_f64();
            if cleanup_changed {
                self.refresh_graph_links_after_structure_change()?;
            }
        }
        self.max_flow = None;
        Ok(())
    }

    fn merge(&mut self) -> PyResult<i64> {
        // Paper Algorithm 1, line 10, dispatching paper Algorithm 3. The
        // Python trainer decides when the parameter budget requires this call.
        self.run_merge_passes()
    }
}

impl RustCircuitCore {
    fn refresh_graph_links_after_structure_change(&mut self) -> PyResult<()> {
        let start = Instant::now();
        self.invalidate_topological_cache();
        self.rebuild_reachable_parent_links()?;
        let _ = self.get_topological_nodes_cached()?;
        self.transform_timing.topo_cache_s += start.elapsed().as_secs_f64();
        Ok(())
    }

    fn sync_structural_state_for_query(&mut self) -> PyResult<()> {
        if self.pending_full_cleanup
            || self.pending_reset_flows
            || self.pending_reset_marginal_counts
        {
            self.sync_full_internal()?;
        }
        Ok(())
    }

    fn run_merge_passes(&mut self) -> PyResult<i64> {
        if self.pending_full_cleanup
            || self.pending_reset_flows
            || self.pending_reset_marginal_counts
        {
            self.sync_full_internal()?;
        }
        self.materialize_all_flow_only_pending_batches()?;
        self.refresh_graph_links_after_structure_change()?;
        let merge_count = self.attempt_merging()?;
        if merge_count > 0 {
            let cleanup_start = Instant::now();
            let _ = self.cleanup_graph(false, false)?;
            self.transform_timing.cleanup_s += cleanup_start.elapsed().as_secs_f64();
            self.refresh_graph_links_after_structure_change()?;
            self.max_flow = None;
        }
        Ok(merge_count)
    }
}
