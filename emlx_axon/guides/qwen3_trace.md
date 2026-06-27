# Qwen3 Trace And Interventions

`EMLXAxon.Qwen3.Model.forward_trace/5` adds opt-in mech-interp captures to the
native Qwen3 path while preserving the default lazy MLX execution model. The
normal `forward/4` hot path is unchanged. When trace mode is called with no
captures and no interventions, it delegates to `forward/4`.

## Forward Trace

```elixir
alias EMLXAxon.Qwen3.{Loader, Model}

{:ok, state} = Loader.load("~/models/Qwen3-0.6B-MLX-4bit")
input_ids = Nx.tensor([[1, 2, 3]], type: :s64) |> Nx.backend_transfer({EMLX.Backend, device: :gpu})
kv_cache = Model.init_kv_cache(state, 128)

{logits, kv_cache, trace} =
  Model.forward_trace(input_ids, kv_cache, 0, state,
    capture: [
      :cache_metadata,
      :residual_streams,
      :attention_qkv,
      :attention_scores,
      :attention_pattern,
      :attention_z,
      :mlp_activations,
      :norm_telemetry,
      :final_logits
    ]
  )
```

Captured tensors stay on the active backend. Callers decide if and when to move
them to the host with `Nx.backend_transfer/1`.

Canonical activation names include:

- `blocks.N.hook_resid_pre`
- `blocks.N.hook_resid_mid`
- `blocks.N.hook_resid_post`
- `blocks.N.attn.hook_q`
- `blocks.N.attn.hook_k`
- `blocks.N.attn.hook_v`
- `blocks.N.attn.hook_scores`
- `blocks.N.attn.hook_pattern`
- `blocks.N.attn.hook_z`
- `blocks.N.mlp.hook_pre`
- `blocks.N.mlp.hook_up`
- `blocks.N.mlp.hook_post`
- `blocks.N.hook_mlp_out`
- `blocks.N.ln1.hook_normalized`
- `blocks.N.ln2.hook_normalized`
- `ln_final.hook_scale`
- `ln_final.hook_normalized`
- `unembed.hook_logits`

For Qwen3 rotary attention, `hook_q` and `hook_k` are captured after Q/K RMSNorm
and RoPE, because those are the tensors consumed by the fused attention kernel.

## KV Cache Metadata

Use `Model.cache_metadata/3` when only structure is needed:

```elixir
metadata = Model.cache_metadata(state, kv_cache, current_length)
```

The metadata includes layer count, configured layer count, attention head count,
KV head count, head dimension, current length, max length, cache layout, and per
layer key/value shapes. It does not read cache tensor values.

## Residual Interventions

Residual interventions run inside the real forward pass and emit before/after
evidence as lazy tensor refs:

```elixir
intervention =
  Model.residual_intervention(0, :resid_post, :zero,
    id: "zero-block-0-resid-post"
  )

{patched_logits, _kv_cache, patched_trace} =
  Model.forward_trace(input_ids, kv_cache, 0, state,
    capture: [:residual_streams],
    interventions: [intervention]
  )
```

Supported residual stages are `:resid_pre`, `:resid_mid`, and `:resid_post`.
Supported operations are `:zero`, `:add`, `:replace`, `:scale`, and
`:multiply`. `:add`, `:replace`, `:scale`, and `:multiply` require a non-nil
`value`.

## Generation Trace

`Generate.generate_trace/3` uses the same cached decode path as `Generate.generate/3`.
The generated token IDs should match normal generation under the same options.

```elixir
alias EMLXAxon.Qwen3.Generate

{tokens, %{trace: trace}} =
  Generate.generate_trace(input_ids, state,
    max_new_tokens: 32,
    sampler: :greedy,
    capture: [:cache_metadata],
    trace_logits: true
  )
```

Each step includes the generated token ID, logits shape, optional logits tensor
ref, model trace, and cache metadata with the current cache length after the
forward call for that step.

## CPU Test Backend

Production inference uses `{EMLX.Backend, device: :gpu}` by default. Tests and
small deterministic fixtures may pass `backend: {EMLX.Backend, device: :cpu}`
to `Model.init_kv_cache/3`, `Generate.generate/3`, or `Generate.generate_trace/3`.
