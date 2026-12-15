#[derive(Clone, Debug, Serialize, Deserialize)]
enum NodeKind {
    Literal {
        value: i64,
        #[serde(default)]
        collapsed_from_sum: bool,
    },
    Conditional {
        value: i64,
    },
    Sum {
        weights: Vec<f64>,
        flows: Vec<f64>,
        stats_count: f64,
        marginal_count: Vec<f64>,
        joint_count: Vec<Vec<f64>>,
        #[serde(default)]
        edge_stats_count: Vec<f64>,
        #[serde(default)]
        edge_marginal_count: Vec<Vec<f64>>,
        #[serde(default)]
        edge_joint_count: Vec<Vec<Vec<f64>>>,
        #[serde(default)]
        edge_var_error_sum: Vec<Vec<f64>>,
        #[serde(default)]
        edge_var_error_count: Vec<f64>,
        merged_at_iteration: f64,
        child_scope_split: Option<Vec<Vec<i64>>>,
        mask_mi_matrix: Vec<Vec<i64>>,
    },
    Product {
        flows: Vec<f64>,
        scope_split: Vec<Vec<i64>>,
        conditioned_on: BTreeSet<i64>,
        conditioned_on_valued: BTreeSet<i64>,
        created_at_iteration: f64,
        splits_scope: bool,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Node {
    id: i64,
    scope: Vec<i64>,
    children: Vec<i64>,
    parents: Vec<i64>,
    tot_flows: f64,
    kind: NodeKind,
}

impl Node {
    fn is_literal(&self) -> bool {
        matches!(self.kind, NodeKind::Literal { .. })
    }

    fn is_conditional(&self) -> bool {
        matches!(self.kind, NodeKind::Conditional { .. })
    }

    fn is_sum(&self) -> bool {
        matches!(self.kind, NodeKind::Sum { .. })
    }

    fn is_product(&self) -> bool {
        matches!(self.kind, NodeKind::Product { .. })
    }

    fn value(&self) -> Option<i64> {
        match self.kind {
            NodeKind::Literal { value, .. } | NodeKind::Conditional { value } => Some(value),
            _ => None,
        }
    }

    fn is_collapsed_sum_literal(&self) -> bool {
        matches!(
            self.kind,
            NodeKind::Literal {
                collapsed_from_sum: true,
                ..
            }
        )
    }

    fn clone_shallow(&self, new_id: i64) -> Node {
        let kind = match &self.kind {
            NodeKind::Literal {
                value,
                collapsed_from_sum,
            } => NodeKind::Literal {
                value: *value,
                collapsed_from_sum: *collapsed_from_sum,
            },
            NodeKind::Conditional { value } => NodeKind::Conditional { value: *value },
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
                child_scope_split,
                mask_mi_matrix,
                ..
            } => NodeKind::Sum {
                weights: weights.clone(),
                flows: flows.clone(),
                stats_count: *stats_count,
                marginal_count: marginal_count.clone(),
                joint_count: joint_count.clone(),
                edge_stats_count: edge_stats_count.clone(),
                edge_marginal_count: edge_marginal_count.clone(),
                edge_joint_count: edge_joint_count.clone(),
                edge_var_error_sum: edge_var_error_sum.clone(),
                edge_var_error_count: edge_var_error_count.clone(),
                merged_at_iteration: f64::NEG_INFINITY,
                child_scope_split: child_scope_split.clone(),
                mask_mi_matrix: mask_mi_matrix.clone(),
            },
            NodeKind::Product {
                flows,
                scope_split,
                conditioned_on,
                conditioned_on_valued,
                created_at_iteration,
                splits_scope,
            } => NodeKind::Product {
                flows: flows.clone(),
                scope_split: scope_split.clone(),
                conditioned_on: conditioned_on.clone(),
                conditioned_on_valued: conditioned_on_valued.clone(),
                created_at_iteration: *created_at_iteration,
                splits_scope: *splits_scope,
            },
        };

        let tot_flows = match &kind {
            NodeKind::Literal { .. } => self.tot_flows,
            NodeKind::Conditional { .. } => 0.0,
            NodeKind::Sum { .. } => self.tot_flows,
            NodeKind::Product { flows, .. } => flows.iter().sum(),
        };

        Node {
            id: new_id,
            scope: self.scope.clone(),
            children: self.children.clone(),
            parents: Vec::new(),
            tot_flows,
            kind,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct MaxFlow {
    flow: f64,
    node_id: i64,
    child_idx: usize,
    var_to_split: i64,
    mi_val: f64,
}

#[derive(Clone, Debug)]
struct SumEdgeStatisticsSnapshot {
    stats_count: f64,
    marginal_count: Vec<f64>,
    joint_count: Vec<Vec<f64>>,
    var_error_sum: Vec<f64>,
    var_error_count: f64,
}

const INLINE_BITSET_WORDS: usize = 4;

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
struct VarBitSet {
    inline: [u64; INLINE_BITSET_WORDS],
    overflow: Vec<u64>,
}

impl VarBitSet {
    #[inline]
    fn empty_words() -> [u64; INLINE_BITSET_WORDS] {
        [0; INLINE_BITSET_WORDS]
    }

    #[inline]
    fn var_index(var: i64) -> Option<(usize, u64)> {
        if var < 0 {
            return None;
        }
        let idx = var as usize;
        Some((idx >> 6, 1u64 << (idx & 63)))
    }

    #[inline]
    fn insert(&mut self, var: i64) {
        let Some((word_idx, bit)) = Self::var_index(var) else {
            return;
        };
        if word_idx < INLINE_BITSET_WORDS {
            self.inline[word_idx] |= bit;
            return;
        }
        let overflow_idx = word_idx - INLINE_BITSET_WORDS;
        if self.overflow.len() <= overflow_idx {
            self.overflow.resize(overflow_idx + 1, 0);
        }
        self.overflow[overflow_idx] |= bit;
    }

    #[inline]
    fn contains(&self, var: i64) -> bool {
        let Some((word_idx, bit)) = Self::var_index(var) else {
            return false;
        };
        if word_idx < INLINE_BITSET_WORDS {
            return (self.inline[word_idx] & bit) != 0;
        }
        self.overflow
            .get(word_idx - INLINE_BITSET_WORDS)
            .map(|word| (*word & bit) != 0)
            .unwrap_or(false)
    }

}

impl Default for VarBitSet {
    fn default() -> Self {
        Self {
            inline: Self::empty_words(),
            overflow: Vec::new(),
        }
    }
}

impl From<&[i64]> for VarBitSet {
    fn from(vars: &[i64]) -> Self {
        let mut out = Self::default();
        for var in vars {
            out.insert(*var);
        }
        out
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
struct ConditionMask {
    positive_inline: [u64; INLINE_BITSET_WORDS],
    negative_inline: [u64; INLINE_BITSET_WORDS],
    positive_overflow: Vec<u64>,
    negative_overflow: Vec<u64>,
}

impl ConditionMask {
    #[inline]
    fn signed_index(value: i64) -> Option<(usize, u64, bool)> {
        if value == 0 {
            return None;
        }
        let var_idx = value.abs().checked_sub(1)? as usize;
        let word_idx = var_idx >> 6;
        let bit = 1u64 << (var_idx & 63);
        Some((word_idx, bit, value > 0))
    }

    #[inline]
    fn contains_signed(&self, value: i64) -> bool {
        let Some((word_idx, bit, positive)) = Self::signed_index(value) else {
            return false;
        };
        if word_idx < INLINE_BITSET_WORDS {
            let word = if positive {
                self.positive_inline[word_idx]
            } else {
                self.negative_inline[word_idx]
            };
            return (word & bit) != 0;
        }
        let words = if positive {
            &self.positive_overflow
        } else {
            &self.negative_overflow
        };
        words
            .get(word_idx - INLINE_BITSET_WORDS)
            .map(|word| (*word & bit) != 0)
            .unwrap_or(false)
    }

    #[inline]
    fn insert_signed(&mut self, value: i64) {
        let Some((word_idx, bit, positive)) = Self::signed_index(value) else {
            return;
        };
        if word_idx < INLINE_BITSET_WORDS {
            if positive {
                self.positive_inline[word_idx] |= bit;
            } else {
                self.negative_inline[word_idx] |= bit;
            }
            return;
        }
        let overflow_idx = word_idx - INLINE_BITSET_WORDS;
        let words = if positive {
            &mut self.positive_overflow
        } else {
            &mut self.negative_overflow
        };
        if words.len() <= overflow_idx {
            words.resize(overflow_idx + 1, 0);
        }
        words[overflow_idx] |= bit;
    }

    #[inline]
    fn extend_from(&mut self, other: &Self) {
        for i in 0..INLINE_BITSET_WORDS {
            self.positive_inline[i] |= other.positive_inline[i];
            self.negative_inline[i] |= other.negative_inline[i];
        }

        if self.positive_overflow.len() < other.positive_overflow.len() {
            self.positive_overflow
                .resize(other.positive_overflow.len(), 0);
        }
        for (dst, src) in self
            .positive_overflow
            .iter_mut()
            .zip(other.positive_overflow.iter())
        {
            *dst |= *src;
        }

        if self.negative_overflow.len() < other.negative_overflow.len() {
            self.negative_overflow
                .resize(other.negative_overflow.len(), 0);
        }
        for (dst, src) in self
            .negative_overflow
            .iter_mut()
            .zip(other.negative_overflow.iter())
        {
            *dst |= *src;
        }
    }

    #[inline]
    fn has_contradiction_with(&self, other: &Self) -> bool {
        for i in 0..INLINE_BITSET_WORDS {
            if (self.positive_inline[i] & other.negative_inline[i]) != 0
                || (self.negative_inline[i] & other.positive_inline[i]) != 0
            {
                return true;
            }
        }
        let n_pos = self.positive_overflow.len().min(other.negative_overflow.len());
        for i in 0..n_pos {
            if (self.positive_overflow[i] & other.negative_overflow[i]) != 0 {
                return true;
            }
        }
        let n_neg = self.negative_overflow.len().min(other.positive_overflow.len());
        for i in 0..n_neg {
            if (self.negative_overflow[i] & other.positive_overflow[i]) != 0 {
                return true;
            }
        }
        false
    }

    #[inline]
    fn has_overlap_with(&self, other: &Self) -> bool {
        for i in 0..INLINE_BITSET_WORDS {
            if (self.positive_inline[i] & other.positive_inline[i]) != 0
                || (self.negative_inline[i] & other.negative_inline[i]) != 0
            {
                return true;
            }
        }
        let n_pos = self.positive_overflow.len().min(other.positive_overflow.len());
        for i in 0..n_pos {
            if (self.positive_overflow[i] & other.positive_overflow[i]) != 0 {
                return true;
            }
        }
        let n_neg = self.negative_overflow.len().min(other.negative_overflow.len());
        for i in 0..n_neg {
            if (self.negative_overflow[i] & other.negative_overflow[i]) != 0 {
                return true;
            }
        }
        false
    }

    #[inline]
    fn has_internal_contradiction(&self) -> bool {
        for i in 0..INLINE_BITSET_WORDS {
            if (self.positive_inline[i] & self.negative_inline[i]) != 0 {
                return true;
            }
        }
        let n = self
            .positive_overflow
            .len()
            .min(self.negative_overflow.len());
        for i in 0..n {
            if (self.positive_overflow[i] & self.negative_overflow[i]) != 0 {
                return true;
            }
        }
        false
    }
}

impl Default for ConditionMask {
    fn default() -> Self {
        Self {
            positive_inline: [0; INLINE_BITSET_WORDS],
            negative_inline: [0; INLINE_BITSET_WORDS],
            positive_overflow: Vec::new(),
            negative_overflow: Vec::new(),
        }
    }
}

impl From<&BTreeSet<i64>> for ConditionMask {
    fn from(values: &BTreeSet<i64>) -> Self {
        let mut out = Self::default();
        for value in values {
            out.insert_signed(*value);
        }
        out
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum VTreeNodeKind {
    Outer { var: i64 },
    Inner { children: Vec<i64> },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct VTreeNode {
    id: i64,
    kind: VTreeNodeKind,
}

#[derive(Clone, Debug, Default)]
struct TraversalPlanCache {
    node_order: Vec<i64>,
    node_indices: Vec<usize>,
    node_slots: HashMap<i64, usize>,
    node_slot_dense: Vec<usize>,
    child_slots: Vec<Vec<usize>>,
    levels_rev: Vec<Vec<usize>>,
    node_is_sum: Vec<bool>,
    node_is_product: Vec<bool>,
    sum_slots: Vec<usize>,
    product_slots: Vec<usize>,
    product_created_at: Vec<f64>,
    sum_scope_cols: Vec<Vec<usize>>,
    scope_masks: Vec<VarBitSet>,
    product_condition_masks: Vec<ConditionMask>,
}

impl TraversalPlanCache {
    #[inline]
    fn slot_for_node(&self, node_id: i64) -> Option<usize> {
        if node_id >= 0 {
            if let Some(slot) = self.node_slot_dense.get(node_id as usize) {
                if *slot != usize::MAX {
                    return Some(*slot);
                }
            }
        }
        self.node_slots.get(&node_id).copied()
    }
}

#[derive(Clone, Debug, Default)]
struct TransformTiming {
    split_count_s: f64,
    split_apply_s: f64,
    split_clone_s: f64,
    split_condition_s: f64,
    split_fix_flows_s: f64,
    split_parent_rewire_s: f64,
    split_edge_stats_s: f64,
    split_weight_refresh_s: f64,
    cleanup_s: f64,
    merge_scan_s: f64,
    merge_jd_s: f64,
    merge_apply_s: f64,
    topo_cache_s: f64,
}

impl TransformTiming {
    #[inline]
    fn reset(&mut self) {
        *self = Self::default();
    }
}

#[derive(Clone, Debug, Default)]
struct ForwardScratch {
    input_bits: InputBitsetCache,
    flow_bits: Vec<u64>,
    downflow_bits: Vec<u64>,
    edge_bits: Vec<u64>,
    out: Vec<f64>,
}

#[derive(Clone, Debug, Default)]
struct UpdateTiming {
    total_s: f64,
    propagate_s: f64,
    hot_path_s: f64,
    weight_update_s: f64,
}
