"""Answers to the observation questions in the task prompts.

Replace each ``None`` with the value you observed after running that task's
demo.  Types are shown in the comments.  For the ``*_observations`` dicts, set
each entry to ``True`` or ``False``.

Run ``uv run python submit.py <task>`` (or ``make submit-<task>``) to bundle
your code and these answers into ``submission.json``.
"""

# ---------------------------------------------------------------------------
# Task A — MyConv2d timing  (make demo-a)
# ---------------------------------------------------------------------------

# True/false readings of the timing table.
a_observations: dict[str, bool | None] = {
    "compiling_myconv2d_speeds_it_up": None,
    "torch_compile_makes_myconv2d_match_native": None,
    "myconv2d_is_slower_than_native_conv2d": None,
}

# Which variant was fastest?
# Type: str — one of "myconv2d", "myconv2d_compiled", "conv2d", "conv2d_compiled"
a_fastest_variant: str | None = None


# ---------------------------------------------------------------------------
# Task B — TinyCNN training  (make demo-b)
# ---------------------------------------------------------------------------

# Readings of the LR range test (loss vs learning rate).
b_lr_observations: dict[str, bool | None] = {
    "loss_decreases_then_diverges_as_lr_grows": None,
    "very_small_lr_barely_reduces_loss": None,
}

# Upper end of the usable LR band (just below where loss diverges).
# Type: float
b_usable_lr_band_upper: float | None = None

# Readings of the training curves.
b_train_observations: dict[str, bool | None] = {
    "val_loss_stops_improving_before_training_ends": None,
    "training_accuracy_exceeds_validation_accuracy": None,
}

# Did the best validation epoch occur before the last epoch?
# Type: bool
b_best_epoch_is_before_last: bool | None = None

# Readings of the lr history (cosine vs step behavior).
b_schedule_observations: dict[str, bool | None] = {
    "cosine_lr_decreases_smoothly_to_near_zero": None,
    "step_lr_drops_in_discrete_jumps": None,
    "lr_history_first_entry_is_the_base_lr": None,
}


# ---------------------------------------------------------------------------
# Task C — Transforms and regularization  (make demo-c)
# ---------------------------------------------------------------------------

# Readings of the regularization ablation.
c_reg_observations: dict[str, bool | None] = {
    "augmentation_reduces_the_train_val_gap": None,
    "augmentation_can_lower_training_accuracy": None,
    "normalization_changes_the_input_scale": None,
}

# Which single transform most reduced the train/validation gap?
# Type: str — one of "crop", "flip", "noise"
c_strongest_regularizer: str | None = None

# Readings of the leakage demo.
c_leakage_observations: dict[str, bool | None] = {
    "all_data_stats_differ_from_train_only_stats": None,
    "computing_stats_on_test_data_is_leakage": None,
}

# Readings of the input-normalization demo (fig-c-norm).
c_norm_observations: dict[str, bool | None] = {
    "normalized_input_converges_faster_early": None,
    "batchnorm_absorbs_the_input_normalization_benefit": None,
    "without_batchnorm_normalization_matters_more": None,
}


# ---------------------------------------------------------------------------
# Task D — Per-layer gradient/weight norms  (make demo-d)
# ---------------------------------------------------------------------------

# Readings of the per-layer gradient norms.
d_grad_observations: dict[str, bool | None] = {
    "early_layers_have_smaller_gradient_norms": None,
    "removing_batchnorm_worsens_the_effect": None,
    "saturating_activations_worsen_the_effect": None,
}

# Where are the gradients smallest?
# Type: str — one of "early", "middle", "late"
d_smallest_grad_region: str | None = None


# ---------------------------------------------------------------------------
# Task E — Residual connections  (make demo-e)
# ---------------------------------------------------------------------------

e_residual_observations: dict[str, bool | None] = {
    "skip_connection_alone_restores_early_layer_gradients": None,
    "adding_normalization_restores_early_layer_gradients": None,
    "the_residual_no_norm_run_still_shows_early_layer_collapse": None,
    "normalization_is_the_factor_that_recovers_gradient_flow": None,
}

# When normalization is added to the residual net, which region benefits most?
# Type: str — one of "early", "middle", "late"
e_region_most_helped: str | None = None


# ---------------------------------------------------------------------------
# Task F — Quantization  (make demo-f)
# ---------------------------------------------------------------------------

f_quant_observations: dict[str, bool | None] = {
    "int8_reduces_model_size": None,
    "int8_quantization_is_lossless": None,
    "calibration_requires_labels": None,
    "calibration_needs_representative_data": None,
    "per_channel_recovers_more_accuracy_than_per_tensor": None,
    "per_channel_and_per_tensor_give_identical_accuracy": None,
}

# int8 (per-channel) accuracy vs fp32.
# Type: str — one of "improved", "slightly_lower", "much_lower"
f_accuracy_change: str | None = None


# ---------------------------------------------------------------------------
# Task G — Transfer learning  (make demo-g)
# ---------------------------------------------------------------------------

g_transfer_observations: dict[str, bool | None] = {
    "pretrained_features_beat_random_features_on_eurosat": None,
    "random_features_probe_beats_chance_accuracy": None,
    "caching_embeddings_changes_the_probe_accuracy": None,
    "the_probe_trains_fast_with_no_backbone_forward_per_epoch": None,
}

# Whose features gave the higher probe accuracy?
# Type: str — one of "pretrained", "random"
g_better_feature_source: str | None = None


# ---------------------------------------------------------------------------
# Task H — Feature visualization  (make demo-h)
# ---------------------------------------------------------------------------

h_filter_observations: dict[str, bool | None] = {
    "resnet18_first_layer_filters_resemble_edge_and_color_detectors": None,
    "trained_tinycnn_filters_show_learned_structure": None,
    "untrained_filters_show_clear_oriented_structure": None,
    "first_layer_kernels_operate_directly_on_rgb_pixels": None,
    "deeper_layer_kernels_are_equally_easy_to_visualize": None,
}
