# Pseudocode map

Where the algorithms of *Online Structure Learning of Probabilistic Circuits*
are implemented. Python files are in `rupccl/`, Rust files in
`rupccl_rs/src/core/`.

| Paper | Implementation |
| --- | --- |
| Algorithm 1: Online Structure Learning | [`UpscaleDownscaleTrainer.step`](../rupccl/trainer.py#L59), [`train_circuit_on_data`](../rupccl/trainer.py#L94) |
| Circuit Initialization | [`Circuit.init_from_vtree`](../rupccl/circuit.py#L36), [`Circuit.init_data_clt`](../rupccl/circuit.py#L67), [`VTree.random_vtree`](../rupccl/vtree.py#L16), [`VTree.random_balanced_vtree`](../rupccl/vtree.py#L21) |
| Flow-based Sufficient Statistics | [`forward_with_weight_updates_impl`](../rupccl_rs/src/core/forward.rs#L2), [`update_sum_edge_stats_from_flow_bits`](../rupccl_rs/src/core/update.rs#L589) |
| Algorithm 2: Split | [`split_based_on_edge`](../rupccl_rs/src/core/split.rs#L399), [`split_with_correct_flows`](../rupccl_rs/src/core/split.rs#L1152) |
| Algorithm 3: Merge | [`attempt_merging`](../rupccl_rs/src/core/merge.rs#L143), [`merge_pair`](../rupccl_rs/src/core/merge.rs#L407) |
| Algorithm 4: Find_Edge_to_Split | [`select_flow_only_best_split_from_bits`](../rupccl_rs/src/core/update.rs#L1150), [`find_variable_with_max_mi_from_counts_excluded_local`](../rupccl_rs/src/core/mi.rs#L117) |
| Algorithm 5: Find_Edge_To_Merge | [`attempt_merging`](../rupccl_rs/src/core/merge.rs#L143), [`compute_jd_var`](../rupccl_rs/src/core/merge.rs#L1749) |
| Algorithm 6: Get_Pairs | [`construct_mergeable_pairs`](../rupccl_rs/src/core/merge.rs#L1651) |
| Algorithm 7: Condition | [`conjoin_copy_on_write`](../rupccl_rs/src/core/split.rs#L104) |
| Algorithm 8: Preserve_Flow_Ratios | [`fix_leave_count_for_specified_nodes`](../rupccl_rs/src/core/split.rs#L1309) |
| Algorithm 9: Normalize_Parameters | [`refresh_sum_weights_from_flows`](../rupccl_rs/src/core/graph.rs#L139) |
