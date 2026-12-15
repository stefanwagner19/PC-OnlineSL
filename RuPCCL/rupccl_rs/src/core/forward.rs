impl RustCircuitCore {
    fn forward_with_weight_updates_impl(
        &mut self,
        x: &InputBatch,
        compute_mi: bool,
        edge_selection: &str,
        return_output: bool,
        return_log: bool,
        mut timing: Option<&mut UpdateTiming>,
    ) -> PyResult<Option<Vec<f64>>> {
        // Paper Section 3.2 and Paper Algorithm 1, line 13. One deterministic
        // forward/downward-flow pass identifies active edges, then update.rs
        // accumulates F=(aggregate, marginal, joint) sufficient statistics.
        let t_total = if timing.is_some() {
            Some(Instant::now())
        } else {
            None
        };
        self.validate_input_width(x)?;
        if !is_flow_only_selection(edge_selection) {
            self.materialize_all_flow_only_pending_batches()?;
        }

        let plan = self.get_traversal_plan_cached()?;
        let condition_cache_slots = self.get_condition_cache_slots_cached(plan.as_ref())?;

        let t_propagate = if timing.is_some() {
            Some(Instant::now())
        } else {
            None
        };
        let (flow_cache_bits, flow_words_per_slot) =
            self.propagate_flow_bits_with_plan(x, plan.as_ref(), condition_cache_slots.as_ref())?;
        let res = if return_output {
            Some(if return_log {
                self.log_outputs_from_deterministic_flow_bits(
                    plan.as_ref(),
                    &flow_cache_bits,
                    x.rows(),
                    flow_words_per_slot,
                )?
            } else {
                self.outputs_from_deterministic_flow_bits(
                    plan.as_ref(),
                    &flow_cache_bits,
                    x.rows(),
                    flow_words_per_slot,
                )?
            })
        } else {
            None
        };
        if let (Some(ref mut t), Some(start)) = (&mut timing, t_propagate) {
            t.propagate_s = start.elapsed().as_secs_f64();
        }

        let t_hot_path = if timing.is_some() {
            Some(Instant::now())
        } else {
            None
        };
        let downflow_bits = self.compute_downflow_bits_with_plan(
            plan.as_ref(),
            &flow_cache_bits,
            flow_words_per_slot,
            x.rows(),
        )?;
        if edge_selection == "flow_only" {
            self.remember_flow_only_pending_batch(
                plan.as_ref(),
                &flow_cache_bits,
                &downflow_bits,
                flow_words_per_slot,
                x,
            );
        }
        self.increment_hot_path_from_flow_cache_bits(
            plan.as_ref(),
            &flow_cache_bits,
            &downflow_bits,
            flow_words_per_slot,
            x,
            !is_flow_only_selection(edge_selection),
        )?;
        if let (Some(ref mut t), Some(start)) = (&mut timing, t_hot_path) {
            t.hot_path_s = start.elapsed().as_secs_f64();
        }

        let t_weights = if timing.is_some() {
            Some(Instant::now())
        } else {
            None
        };
        self.max_flow = None;
        self.last_split_candidate_was_fallback = false;
        let mut flow_only_candidates = if compute_mi && is_flow_only_selection(edge_selection) {
            Some(FlowOnlyCandidateQueue::default())
        } else {
            None
        };
        if compute_mi {
            self.update_weights(
                self.root,
                &mut HashSet::new(),
                &BTreeSet::new(),
                &ConditionMask::default(),
                true,
                edge_selection,
                flow_only_candidates.as_mut(),
            )?;
            if edge_selection == "flow_only" && self.max_flow.is_none() {
                if let Some(queue) = flow_only_candidates.as_mut() {
                    self.max_flow =
                        self.select_flow_only_best_split_from_bits(plan.as_ref(), true, queue)?;
                }
            } else if is_strudel_flow_only_selection(edge_selection) && self.max_flow.is_none() {
                if let Some(queue) = flow_only_candidates.as_mut() {
                    self.max_flow = self.select_strudel_flow_only_best_split_from_bits(
                        plan.as_ref(),
                        &flow_cache_bits,
                        &downflow_bits,
                        flow_words_per_slot,
                        x,
                        true,
                        queue,
                    )?;
                }
            }
        } else {
            self.update_weights_no_mi()?;
        }
        if compute_mi && self.max_flow.is_none() {
            self.materialize_all_flow_only_pending_batches()?;
            if let Some(fallback) =
                self.select_edge_metric_fallback_split(edge_selection, false)?
            {
                self.max_flow = Some(fallback);
                self.last_split_candidate_was_fallback = true;
            }
        }
        if compute_mi && self.max_flow.is_none() {
            if let Some(fallback) = self.select_edge_variance_fallback_split(edge_selection)? {
                self.max_flow = Some(fallback);
                self.last_split_candidate_was_fallback = true;
            }
        }
        self.iteration += 1;
        if let Some(ref mut t) = timing {
            if let Some(start) = t_weights {
                t.weight_update_s = start.elapsed().as_secs_f64();
            }
            if let Some(start) = t_total {
                t.total_s = start.elapsed().as_secs_f64();
            }
        }

        Ok(res)
    }

    fn forward_log_internal(&mut self, x: &InputBatch) -> PyResult<Vec<f64>> {
        self.validate_input_width(x)?;
        let plan = self.get_traversal_plan_cached()?;
        let condition_cache_slots = self.get_condition_cache_slots_cached(plan.as_ref())?;
        let mut scratch = std::mem::take(&mut self.forward_scratch);
        let result = self.log_outputs_from_active_edge_bits_with_scratch(
            x,
            plan.as_ref(),
            condition_cache_slots.as_ref(),
            &mut scratch,
        );
        self.forward_scratch = scratch;
        result
    }

    fn outputs_from_deterministic_flow_bits(
        &self,
        plan: &TraversalPlanCache,
        flow_cache_bits: &[u64],
        batch: usize,
        words_per_slot: usize,
    ) -> PyResult<Vec<f64>> {
        let root_slot = plan
            .slot_for_node(self.root)
            .ok_or_else(|| PyRuntimeError::new_err("Missing root slot in forward cache"))?;

        let out = if should_parallel_rows(batch) {
            with_thread_pool(|| {
                (0..batch)
                    .into_par_iter()
                    .map(|row| {
                        self.eval_row_from_deterministic_flow_bits(
                            root_slot,
                            row,
                            plan,
                            flow_cache_bits,
                            words_per_slot,
                        )
                    })
                    .collect::<Vec<f64>>()
            })
        } else {
            (0..batch)
                .map(|row| {
                    self.eval_row_from_deterministic_flow_bits(
                        root_slot,
                        row,
                        plan,
                        flow_cache_bits,
                        words_per_slot,
                    )
                })
                .collect::<Vec<f64>>()
        };
        Ok(out)
    }

    fn log_outputs_from_deterministic_flow_bits(
        &self,
        plan: &TraversalPlanCache,
        flow_cache_bits: &[u64],
        batch: usize,
        words_per_slot: usize,
    ) -> PyResult<Vec<f64>> {
        self.log_outputs_from_active_edge_bits(plan, flow_cache_bits, batch, words_per_slot)
    }

    fn log_outputs_from_active_edge_bits_with_scratch(
        &self,
        x: &InputBatch,
        plan: &TraversalPlanCache,
        condition_cache_slots: &[ConditionMask],
        scratch: &mut ForwardScratch,
    ) -> PyResult<Vec<f64>> {
        let batch = x.rows();
        let words_per_slot = batch.div_ceil(64);
        let slots = plan.node_order.len();
        let flow_len = slots * words_per_slot;
        scratch.input_bits.reset_from_input(x, words_per_slot);

        prepare_u64_buffer(&mut scratch.flow_bits, flow_len);
        self.propagate_flow_bits_with_plan_into(
            plan,
            condition_cache_slots,
            &scratch.input_bits,
            batch,
            words_per_slot,
            &mut scratch.flow_bits,
        )?;

        prepare_u64_buffer(&mut scratch.downflow_bits, flow_len);
        prepare_u64_buffer(&mut scratch.edge_bits, words_per_slot);
        prepare_f64_buffer(&mut scratch.out, batch, f64::NEG_INFINITY);
        self.log_outputs_from_active_edge_bits_into(
            plan,
            &scratch.flow_bits,
            batch,
            words_per_slot,
            &mut scratch.downflow_bits,
            &mut scratch.edge_bits,
            &mut scratch.out,
        )?;
        Ok(scratch.out.clone())
    }

    fn log_outputs_from_active_edge_bits(
        &self,
        plan: &TraversalPlanCache,
        flow_cache_bits: &[u64],
        batch: usize,
        words_per_slot: usize,
    ) -> PyResult<Vec<f64>> {
        let slots = plan.node_order.len();
        let mut downflow_bits = vec![0u64; slots * words_per_slot];
        let mut edge_bits = vec![0u64; words_per_slot];
        let mut out = vec![f64::NEG_INFINITY; batch];
        self.log_outputs_from_active_edge_bits_into(
            plan,
            flow_cache_bits,
            batch,
            words_per_slot,
            &mut downflow_bits,
            &mut edge_bits,
            &mut out,
        )?;
        Ok(out)
    }

    fn log_outputs_from_active_edge_bits_into(
        &self,
        plan: &TraversalPlanCache,
        flow_cache_bits: &[u64],
        batch: usize,
        words_per_slot: usize,
        downflow_bits: &mut [u64],
        edge_bits: &mut [u64],
        out: &mut [f64],
    ) -> PyResult<()> {
        let root_slot = plan
            .slot_for_node(self.root)
            .ok_or_else(|| PyRuntimeError::new_err("Missing root slot in forward cache"))?;

        self.compute_downflow_bits_with_plan_into(
            plan,
            flow_cache_bits,
            words_per_slot,
            batch,
            downflow_bits,
        )?;

        let root_base = root_slot * words_per_slot;
        set_active_rows_to_zero(
            out,
            &flow_cache_bits[root_base..(root_base + words_per_slot)],
            batch,
        );

        for node_slot in 0..plan.node_order.len() {
            if !plan.node_is_sum[node_slot] {
                continue;
            }

            let node = self.get_node_by_slot(plan, node_slot)?;
            let weights = match &node.kind {
                NodeKind::Sum { weights, .. } => weights,
                _ => continue,
            };
            let node_base = node_slot * words_per_slot;
            let node_downflow = &downflow_bits[node_base..(node_base + words_per_slot)];
            if node_downflow.iter().all(|word| *word == 0) {
                continue;
            }

            for (edge_idx, child_slot) in plan.child_slots[node_slot].iter().enumerate() {
                let child_base = *child_slot * words_per_slot;
                let mut any_active = false;
                for word_idx in 0..words_per_slot {
                    let bits = node_downflow[word_idx] & flow_cache_bits[child_base + word_idx];
                    edge_bits[word_idx] = bits;
                    any_active |= bits != 0;
                }
                if !any_active {
                    continue;
                }

                let weight = weights.get(edge_idx).copied().unwrap_or(0.0);
                if weight <= 0.0 {
                    set_active_rows_to_neg_inf(out, edge_bits, batch);
                } else {
                    add_log_weight_to_active_rows(out, edge_bits, batch, weight.ln());
                }
            }
        }

        Ok(())
    }

    fn eval_row_from_deterministic_flow_bits(
        &self,
        slot: usize,
        row: usize,
        plan: &TraversalPlanCache,
        flow_cache_bits: &[u64],
        words_per_slot: usize,
    ) -> f64 {
        if !flow_bit_is_set(flow_cache_bits, slot, row, words_per_slot) {
            return 0.0;
        }

        let node_index = plan.node_indices[slot];
        let node = self.nodes.get_index(node_index).map(|(_, n)| n).expect(
            "Traversal plan node index should remain valid while the plan cache is alive",
        );

        if node.is_literal() || node.is_conditional() {
            return 1.0;
        }

        if node.is_product() {
            let mut value = 1.0;
            for child_slot in &plan.child_slots[slot] {
                value *= self.eval_row_from_deterministic_flow_bits(
                    *child_slot,
                    row,
                    plan,
                    flow_cache_bits,
                    words_per_slot,
                );
            }
            return value;
        }

        let weights = match &node.kind {
            NodeKind::Sum { weights, .. } => weights,
            _ => return 0.0,
        };

        let mut value = 0.0;
        for (i, child_slot) in plan.child_slots[slot].iter().enumerate() {
            if flow_bit_is_set(flow_cache_bits, *child_slot, row, words_per_slot) {
                value += weights[i]
                    * self.eval_row_from_deterministic_flow_bits(
                        *child_slot,
                        row,
                        plan,
                        flow_cache_bits,
                        words_per_slot,
                    );
            }
        }
        value
    }

    fn propagate_flow_bits_with_plan(
        &self,
        x: &InputBatch,
        plan: &TraversalPlanCache,
        condition_cache_slots: &[ConditionMask],
    ) -> PyResult<(Vec<u64>, usize)> {
        let batch = x.rows();
        let words_per_slot = batch.div_ceil(64);
        let slots = plan.node_order.len();
        let mut flow_bits_flat = vec![0u64; slots * words_per_slot];
        let input_bits = InputBitsetCache::from_input(x, words_per_slot);

        self.propagate_flow_bits_with_plan_into(
            plan,
            condition_cache_slots,
            &input_bits,
            batch,
            words_per_slot,
            &mut flow_bits_flat,
        )?;

        Ok((flow_bits_flat, words_per_slot))
    }

    fn propagate_flow_bits_with_plan_into(
        &self,
        plan: &TraversalPlanCache,
        condition_cache_slots: &[ConditionMask],
        input_bits: &InputBitsetCache,
        batch: usize,
        words_per_slot: usize,
        flow_bits_flat: &mut [u64],
    ) -> PyResult<()> {

        for level_slots in &plan.levels_rev {
            let do_parallel = should_parallel_level(batch, level_slots.len());

            if do_parallel {
                let results = with_thread_pool(|| {
                    level_slots
                        .par_iter()
                        .map(|slot| {
                            let slot = *slot;
                            let node = self.get_node_by_slot(plan, slot)?;
                            let mut flows = vec![0u64; words_per_slot];

                            if node.is_literal() || node.is_conditional() {
                                let val = node.value().ok_or_else(|| {
                                    PyRuntimeError::new_err("Literal/Conditional without value")
                                })?;
                                let blocked = condition_cache_slots[slot].contains_signed(-val);
                                if !blocked {
                                    let idx = (val.abs() - 1) as usize;
                                    set_literal_flow_bits_from_input_bits(
                                        &mut flows,
                                        input_bits,
                                        idx,
                                        val > 0,
                                    );
                                }
                            } else if node.is_product() {
                                fill_all_row_bits(&mut flows, batch);
                                for child_slot in &plan.child_slots[slot] {
                                    let child_base = *child_slot * words_per_slot;
                                    for w in 0..words_per_slot {
                                        flows[w] &= flow_bits_flat[child_base + w];
                                    }
                                }
                            } else {
                                for child_slot in &plan.child_slots[slot] {
                                    let child_base = *child_slot * words_per_slot;
                                    for w in 0..words_per_slot {
                                        flows[w] |= flow_bits_flat[child_base + w];
                                    }
                                }
                            }

                            Ok((slot, flows))
                        })
                        .collect::<Vec<PyResult<(usize, Vec<u64>)>>>()
                });

                for item in results {
                    let (slot, flows) = item?;
                    let base = slot * words_per_slot;
                    flow_bits_flat[base..(base + words_per_slot)].copy_from_slice(&flows);
                }
            } else {
                for slot in level_slots {
                    let slot = *slot;
                    let node = self.get_node_by_slot(plan, slot)?;
                    let base = slot * words_per_slot;

                    if node.is_literal() || node.is_conditional() {
                        let val = node.value().ok_or_else(|| {
                            PyRuntimeError::new_err("Literal/Conditional without value")
                        })?;
                        let blocked = condition_cache_slots[slot].contains_signed(-val);
                        if !blocked {
                            let idx = (val.abs() - 1) as usize;
                            set_literal_flow_bits_from_input_bits(
                                &mut flow_bits_flat[base..(base + words_per_slot)],
                                input_bits,
                                idx,
                                val > 0,
                            );
                        }
                    } else if node.is_product() {
                        fill_all_row_bits(&mut flow_bits_flat[base..(base + words_per_slot)], batch);
                        for child_slot in &plan.child_slots[slot] {
                            let child_base = *child_slot * words_per_slot;
                            for w in 0..words_per_slot {
                                flow_bits_flat[base + w] &= flow_bits_flat[child_base + w];
                            }
                        }
                    } else {
                        for child_slot in &plan.child_slots[slot] {
                            let child_base = *child_slot * words_per_slot;
                            for w in 0..words_per_slot {
                                flow_bits_flat[base + w] |= flow_bits_flat[child_base + w];
                            }
                        }
                    }
                }
            }
        }

        Ok(())
    }

    fn compute_downflow_bits_with_plan(
        &self,
        plan: &TraversalPlanCache,
        flow_cache_bits: &[u64],
        words_per_slot: usize,
        batch: usize,
    ) -> PyResult<Vec<u64>> {
        let slots = plan.node_order.len();
        let mut downflow_bits_flat = vec![0u64; slots * words_per_slot];
        self.compute_downflow_bits_with_plan_into(
            plan,
            flow_cache_bits,
            words_per_slot,
            batch,
            &mut downflow_bits_flat,
        )?;
        Ok(downflow_bits_flat)
    }

    fn compute_downflow_bits_with_plan_into(
        &self,
        plan: &TraversalPlanCache,
        flow_cache_bits: &[u64],
        words_per_slot: usize,
        batch: usize,
        downflow_bits_flat: &mut [u64],
    ) -> PyResult<()> {

        let root_slot = plan
            .slot_for_node(self.root)
            .ok_or_else(|| PyRuntimeError::new_err("Missing root slot in downflow cache"))?;
        let root_base = root_slot * words_per_slot;
        fill_all_row_bits(
            &mut downflow_bits_flat[root_base..(root_base + words_per_slot)],
            batch,
        );

        for level_slots in plan.levels_rev.iter().rev() {
            for &slot in level_slots {
                let base = slot * words_per_slot;
                if downflow_bits_flat[base..(base + words_per_slot)]
                    .iter()
                    .all(|w| *w == 0)
                {
                    continue;
                }

                let child_slots = &plan.child_slots[slot];
                if child_slots.is_empty() {
                    continue;
                }

                if plan.node_is_product[slot] {
                    for child_slot in child_slots {
                        let child_base = *child_slot * words_per_slot;
                        for word_idx in 0..words_per_slot {
                            downflow_bits_flat[child_base + word_idx] |=
                                downflow_bits_flat[base + word_idx];
                        }
                    }
                } else if plan.node_is_sum[slot] {
                    for child_slot in child_slots {
                        let child_base = *child_slot * words_per_slot;
                        for word_idx in 0..words_per_slot {
                            downflow_bits_flat[child_base + word_idx] |=
                                downflow_bits_flat[base + word_idx]
                                    & flow_cache_bits[child_base + word_idx];
                        }
                    }
                }
            }
        }

        Ok(())
    }

}

fn set_active_rows_to_zero(out: &mut [f64], row_bits: &[u64], batch: usize) {
    for (word_idx, &word) in row_bits.iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            let row = (word_idx << 6) + tz;
            bits &= bits - 1;
            if row < batch {
                out[row] = 0.0;
            }
        }
    }
}

fn set_active_rows_to_neg_inf(out: &mut [f64], row_bits: &[u64], batch: usize) {
    for (word_idx, &word) in row_bits.iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            let row = (word_idx << 6) + tz;
            bits &= bits - 1;
            if row < batch {
                out[row] = f64::NEG_INFINITY;
            }
        }
    }
}

fn add_log_weight_to_active_rows(
    out: &mut [f64],
    row_bits: &[u64],
    batch: usize,
    log_weight: f64,
) {
    for (word_idx, &word) in row_bits.iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            let row = (word_idx << 6) + tz;
            bits &= bits - 1;
            if row < batch {
                out[row] += log_weight;
            }
        }
    }
}

fn flow_bit_is_set(bits: &[u64], slot: usize, row: usize, words_per_slot: usize) -> bool {
    let word = bits[slot * words_per_slot + (row >> 6)];
    (word & (1u64 << (row & 63))) != 0
}

#[inline]
fn prepare_u64_buffer(buffer: &mut Vec<u64>, len: usize) {
    buffer.resize(len, 0);
    buffer.fill(0);
}

#[inline]
fn prepare_f64_buffer(buffer: &mut Vec<f64>, len: usize, value: f64) {
    buffer.resize(len, value);
    buffer.fill(value);
}

#[inline]
fn clear_unused_row_bits(bits: &mut [u64], rows: usize) {
    let valid_bits = rows & 63;
    if valid_bits != 0 {
        let mask = (1u64 << valid_bits) - 1;
        if let Some(last) = bits.last_mut() {
            *last &= mask;
        }
    }
}

#[inline]
fn set_literal_flow_bits_from_input_bits(
    bits: &mut [u64],
    input_bits: &InputBitsetCache,
    idx: usize,
    positive: bool,
) {
    let col_bits = input_bits.col_bits(idx);
    if positive {
        bits.copy_from_slice(col_bits);
    } else {
        for (dst, src) in bits.iter_mut().zip(col_bits.iter()) {
            *dst = !*src;
        }
        clear_unused_row_bits(bits, input_bits.rows());
    }
}

#[inline]
fn fill_all_row_bits(bits: &mut [u64], rows: usize) {
    bits.fill(u64::MAX);
    let extra_bits = bits.len().saturating_mul(64).saturating_sub(rows);
    if extra_bits > 0 {
        if let Some(last) = bits.last_mut() {
            *last >>= extra_bits;
        }
    }
}
