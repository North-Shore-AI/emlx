defmodule EMLXAxon.Qwen3.Model do
  @moduledoc """
  Qwen3 quantized model state struct and forward pass.

  ## Defn / JIT strategy

  Every hot-path computation that consists purely of tensor arithmetic is
  wrapped in a `defnp` kernel (declared in `Layers` and `Attention`).
  `defnp` uses `Nx.Defn.Compiler.__jit__` — the same mechanism as
  `Nx.Defn.jit/1` — to compile the function once per unique input shape and
  cache the result.  Subsequent calls skip Nx-side type/shape inference and
  dispatch directly to the compiled kernel.

  Functions that still run eagerly:
  - The quantized `Nx.dot` projections — the `Nx.Defn.Evaluator` (EMLX's
    default compiler) cannot mix jit-argument `Nx.Defn.Expr` nodes with
    captured `EMLX.Backend` tensors in closures.  Wrapping individual ops
    with `Nx.Defn.jit` would require a backend that implements
    `Nx.Defn.Compiler` (e.g. EXLA).
  - `Nx.put_slice` KV-cache update (dynamic start index) and the valid-slice
    read (dynamic end index).

  GPU sync: `EMLX.eval` is called once per token at the sampler boundary so
  the full lazy MLX graph spans all 28 layers before any CPU sync.
  """

  alias EMLXAxon.Qwen3.{Layers, Attention}

  defmodule State do
    @moduledoc "Loaded model weights and config."

    @enforce_keys [:embed_tokens, :layers, :norm, :lm_head, :config]
    defstruct [:embed_tokens, :layers, :norm, :lm_head, :config]

    @type t :: %__MODULE__{
            embed_tokens: Nx.Tensor.t(),
            layers: [map()],
            norm: Nx.Tensor.t(),
            lm_head: Nx.Tensor.t(),
            config: map()
          }
  end

  @doc """
  Initialise a preallocated KV cache for all layers.

  Returns a list of `{k_cache, v_cache}` pairs, one per transformer layer,
  where each cache is pre-allocated to `max_len` positions.
  """
  @spec init_kv_cache(State.t(), pos_integer(), keyword()) :: [{Nx.Tensor.t(), Nx.Tensor.t()}]
  def init_kv_cache(%State{config: cfg, layers: layers}, max_len, opts \\ []) do
    num_kv_heads = cfg.num_key_value_heads
    head_dim = cfg.head_dim

    backend =
      Keyword.get(opts, :backend, {EMLX.Backend, device: Keyword.get(opts, :device, :gpu)})

    # Cache layout: {B, N_kv, max_len, D} — heads-before-sequence so that
    # tensors transposed to {B, N, T, D} for RoPE/SDPA slot in without copies.
    for _layer <- layers do
      k =
        Nx.broadcast(Nx.tensor(0.0, type: :f16), {1, num_kv_heads, max_len, head_dim})
        |> Nx.backend_transfer(backend)

      v =
        Nx.broadcast(Nx.tensor(0.0, type: :f16), {1, num_kv_heads, max_len, head_dim})
        |> Nx.backend_transfer(backend)

      {k, v}
    end
  end

  @doc """
  Full forward pass for a single decode step.

  - `input_ids` — `{1, seq_len}` integer tensor (the prompt or latest token)
  - `kv_cache`  — list of `{k_cache, v_cache}` preallocated tensors
  - `current_len` — number of tokens already written into the KV cache

  Returns `{logits, kv_cache_updated}` where logits has shape `{1, vocab_size}`.
  The cache is updated in-place via `Nx.put_slice`; `kv_cache_updated` is the
  same list with updated slices.
  """
  @spec forward(Nx.Tensor.t(), [{Nx.Tensor.t(), Nx.Tensor.t()}], non_neg_integer(), State.t()) ::
          {Nx.Tensor.t(), [{Nx.Tensor.t(), Nx.Tensor.t()}]}
  def forward(input_ids, kv_cache, current_len, %State{} = state) do
    %State{embed_tokens: embed_tokens, layers: layers, norm: norm, lm_head: lm_head, config: cfg} =
      state

    # Embed input tokens: {1, seq_len} → {1, seq_len, hidden_size}
    ids_shape = Nx.shape(input_ids)

    hidden =
      if elem(ids_shape, 1) == 1 do
        # Decode hot path (single token): avoid full-row slice graph when T==1.
        Nx.take(embed_tokens, Nx.reshape(input_ids[[0, 0]], {1})) |> Nx.new_axis(0)
      else
        Nx.take(embed_tokens, input_ids[[0, ..]]) |> Nx.new_axis(0)
      end

    # Walk layers + KV pairs without Enum.zip (saves a ~28-cell list alloc per forward).
    {hidden, kv_cache_rev} =
      forward_layers(layers, kv_cache, hidden, [], current_len, cfg)

    kv_cache_updated = :lists.reverse(kv_cache_rev)

    # Final norm + lm_head on the last token position only
    last_hidden =
      if elem(ids_shape, 1) == 1 do
        Nx.squeeze(hidden, axes: [1])
      else
        hidden[[.., -1, ..]]
      end

    normed = EMLX.Fast.rms_norm(last_hidden, norm, cfg.rms_norm_eps)
    logits = Nx.dot(normed, [1], lm_head, [1])

    {logits, kv_cache_updated}
  end

  @doc """
  Forward pass with opt-in lazy tracing and residual interventions.

  With no captures and no interventions this delegates to `forward/4`, so the
  hot path and logits are identical to normal inference.

  ## Options

  - `:capture` — capture groups or exact activation names. Supported groups are
    `:cache_metadata`, `:final_logits`, `:residual_streams`, `:attention_qkv`,
    `:attention_scores`, `:attention_pattern`, `:attention_z`,
    `:mlp_activations`, `:norm_telemetry`, and `:all`.
  - `:interventions` — residual interventions from `residual_intervention/4`
    or compatible maps.
  - `:capture_intervention_evidence` — when true, intervention events include
    lazy before/after tensor refs. Defaults to true.
  """
  @spec forward_trace(
          Nx.Tensor.t(),
          [{Nx.Tensor.t(), Nx.Tensor.t()}],
          non_neg_integer(),
          State.t(),
          keyword()
        ) ::
          {Nx.Tensor.t(), [{Nx.Tensor.t(), Nx.Tensor.t()}], map()}
  def forward_trace(input_ids, kv_cache, current_len, %State{} = state, opts \\ []) do
    trace_cfg = trace_config(opts)
    input_len = input_length(input_ids)
    output_len = current_len + input_len

    if fast_trace_path?(trace_cfg) do
      {logits, kv_cache_updated} = forward(input_ids, kv_cache, current_len, state)

      trace =
        base_trace(input_ids, logits, kv_cache_updated, current_len, output_len, state, trace_cfg)

      {logits, kv_cache_updated, trace}
    else
      do_forward_trace(input_ids, kv_cache, current_len, output_len, state, trace_cfg)
    end
  end

  @doc """
  Returns structural metadata for a Qwen3 decoder KV cache without reading tensor values.
  """
  @spec cache_metadata(State.t(), [{Nx.Tensor.t(), Nx.Tensor.t()}], non_neg_integer()) :: map()
  def cache_metadata(%State{config: cfg, layers: layers}, kv_cache, current_length) do
    layer_metadata =
      kv_cache
      |> Enum.with_index()
      |> Enum.map(fn {{k_cache, v_cache}, index} ->
        k_shape = Nx.shape(k_cache)
        v_shape = Nx.shape(v_cache)

        %{
          layer_index: index,
          key_shape: k_shape,
          value_shape: v_shape,
          current_length: current_length,
          max_length: elem(k_shape, 2)
        }
      end)

    max_length =
      case layer_metadata do
        [%{max_length: max_length} | _] -> max_length
        [] -> 0
      end

    %{
      model_family: :qwen3,
      layer_count: length(kv_cache),
      configured_layers: Map.get(cfg, :num_hidden_layers, length(layers)),
      num_attention_heads: cfg.num_attention_heads,
      num_key_value_heads: cfg.num_key_value_heads,
      head_dim: cfg.head_dim,
      current_length: current_length,
      max_length: max_length,
      layout: [:batch, :kv_head, :position, :head_dim],
      layers: layer_metadata
    }
  end

  @doc """
  Builds a residual-stream intervention map for `forward_trace/5`.

  `stage` may be `:resid_pre`, `:resid_mid`, or `:resid_post`.
  Supported ops are `:add`, `:replace`, `:scale`, `:multiply`, and `:zero`.
  """
  @spec residual_intervention(non_neg_integer(), atom(), atom(), keyword()) :: map()
  def residual_intervention(layer_index, stage, op, opts \\ []) when is_list(opts) do
    stage = normalize_residual_stage(stage)

    %{
      id: Keyword.get(opts, :id, default_intervention_id(layer_index, stage, op)),
      type: :residual,
      layer_index: layer_index,
      stage: stage,
      activation_name: residual_activation_name(layer_index, stage),
      op: op,
      value: Keyword.get(opts, :value),
      metadata: Keyword.get(opts, :metadata, %{})
    }
  end

  @spec residual_intervention(non_neg_integer(), atom(), atom(), term(), keyword()) :: map()
  def residual_intervention(layer_index, stage, op, value, opts) when is_list(opts) do
    residual_intervention(layer_index, stage, op, Keyword.put(opts, :value, value))
  end

  defp forward_layers([], [], hidden, acc, _cur_len, _cfg), do: {hidden, acc}

  defp forward_layers(
         [layer_weights | layers_rest],
         [{k_cache, v_cache} | kv_rest],
         hidden,
         acc,
         cur_len,
         cfg
       ) do
    {h_new, k_new, v_new} =
      transformer_layer(hidden, k_cache, v_cache, cur_len, layer_weights, cfg)

    forward_layers(layers_rest, kv_rest, h_new, [{k_new, v_new} | acc], cur_len, cfg)
  end

  @doc false
  def transformer_layer(hidden, k_cache, v_cache, current_len, weights, cfg) do
    %{
      input_layernorm: norm1,
      post_attention_layernorm: norm2,
      q_norm: q_norm,
      k_norm: k_norm,
      q_proj: q_proj,
      k_proj: k_proj,
      v_proj: v_proj,
      o_proj: o_proj,
      gate_proj: gate_proj,
      up_proj: up_proj,
      down_proj: down_proj
    } = weights

    # Self-attention with pre-norm
    xn = Layers.rms_norm(hidden, norm1, cfg.rms_norm_eps)

    {attn_out, k_new, v_new} =
      Attention.forward(
        xn,
        k_cache,
        v_cache,
        current_len,
        q_proj,
        k_proj,
        v_proj,
        o_proj,
        q_norm,
        k_norm,
        cfg
      )

    hidden = Nx.add(hidden, attn_out)

    # MLP with post-norm
    xn2 = Layers.rms_norm(hidden, norm2, cfg.rms_norm_eps)
    gate = Nx.dot(xn2, [2], gate_proj, [1])
    up = Nx.dot(xn2, [2], up_proj, [1])
    mlp = EMLX.Fast.swiglu(gate, up)
    out = Nx.dot(mlp, [2], down_proj, [1])

    hidden = Nx.add(hidden, out)

    {hidden, k_new, v_new}
  end

  defp do_forward_trace(input_ids, kv_cache, current_len, output_len, state, trace_cfg) do
    %State{embed_tokens: embed_tokens, layers: layers, norm: norm, lm_head: lm_head, config: cfg} =
      state

    ids_shape = Nx.shape(input_ids)

    hidden =
      if elem(ids_shape, 1) == 1 do
        Nx.take(embed_tokens, Nx.reshape(input_ids[[0, 0]], {1})) |> Nx.new_axis(0)
      else
        Nx.take(embed_tokens, input_ids[[0, ..]]) |> Nx.new_axis(0)
      end

    trace_acc = %{activations: %{}, captures: [], interventions: []}

    {hidden, kv_cache_rev, trace_acc} =
      forward_layers_trace(
        layers,
        kv_cache,
        hidden,
        [],
        current_len,
        cfg,
        0,
        trace_cfg,
        trace_acc
      )

    kv_cache_updated = :lists.reverse(kv_cache_rev)

    last_hidden =
      if elem(ids_shape, 1) == 1 do
        Nx.squeeze(hidden, axes: [1])
      else
        hidden[[.., -1, ..]]
      end

    {trace_acc, _scale} =
      maybe_capture_final_norm_scale(trace_acc, trace_cfg, last_hidden, cfg.rms_norm_eps)

    normed = EMLX.Fast.rms_norm(last_hidden, norm, cfg.rms_norm_eps)

    trace_acc =
      maybe_capture(
        trace_acc,
        trace_cfg,
        :norm_telemetry,
        "ln_final.hook_normalized",
        normed,
        %{stage: :final_norm, axes: [:batch, :d_model]}
      )

    logits = Nx.dot(normed, [1], lm_head, [1])

    trace =
      input_ids
      |> base_trace(logits, kv_cache_updated, current_len, output_len, state, trace_cfg)
      |> Map.update!(:activations, &Map.merge(&1, trace_acc.activations))
      |> Map.put(:captures, Enum.reverse(trace_acc.captures))
      |> Map.put(:interventions, Enum.reverse(trace_acc.interventions))

    {logits, kv_cache_updated, trace}
  end

  defp forward_layers_trace([], [], hidden, acc, _cur_len, _cfg, _index, _trace_cfg, trace_acc) do
    {hidden, acc, trace_acc}
  end

  defp forward_layers_trace(
         [layer_weights | layers_rest],
         [{k_cache, v_cache} | kv_rest],
         hidden,
         acc,
         cur_len,
         cfg,
         index,
         trace_cfg,
         trace_acc
       ) do
    {h_new, k_new, v_new, trace_acc} =
      transformer_layer_trace(
        hidden,
        k_cache,
        v_cache,
        cur_len,
        layer_weights,
        cfg,
        index,
        trace_cfg,
        trace_acc
      )

    forward_layers_trace(
      layers_rest,
      kv_rest,
      h_new,
      [{k_new, v_new} | acc],
      cur_len,
      cfg,
      index + 1,
      trace_cfg,
      trace_acc
    )
  end

  defp transformer_layer_trace(
         hidden,
         k_cache,
         v_cache,
         current_len,
         weights,
         cfg,
         index,
         trace_cfg,
         trace_acc
       ) do
    %{
      input_layernorm: norm1,
      post_attention_layernorm: norm2,
      q_norm: q_norm,
      k_norm: k_norm,
      q_proj: q_proj,
      k_proj: k_proj,
      v_proj: v_proj,
      o_proj: o_proj,
      gate_proj: gate_proj,
      up_proj: up_proj,
      down_proj: down_proj
    } = weights

    {hidden, trace_acc} =
      apply_residual_interventions(hidden, index, :resid_pre, trace_cfg, trace_acc)

    trace_acc =
      maybe_capture(
        trace_acc,
        trace_cfg,
        :residual_streams,
        residual_activation_name(index, :resid_pre),
        hidden,
        %{layer_index: index, stage: :resid_pre, axes: [:batch, :position, :d_model]}
      )

    xn = Layers.rms_norm(hidden, norm1, cfg.rms_norm_eps)

    trace_acc =
      maybe_capture(
        trace_acc,
        trace_cfg,
        :norm_telemetry,
        "blocks.#{index}.ln1.hook_normalized",
        xn,
        %{layer_index: index, stage: :ln1, axes: [:batch, :position, :d_model]}
      )

    {attn_out, k_new, v_new, attention_trace} =
      Attention.forward_trace(
        xn,
        k_cache,
        v_cache,
        current_len,
        q_proj,
        k_proj,
        v_proj,
        o_proj,
        q_norm,
        k_norm,
        cfg,
        capture: attention_captures(trace_cfg)
      )

    trace_acc = capture_attention_trace(trace_acc, trace_cfg, index, attention_trace)

    hidden = Nx.add(hidden, attn_out)

    {hidden, trace_acc} =
      apply_residual_interventions(hidden, index, :resid_mid, trace_cfg, trace_acc)

    trace_acc =
      maybe_capture(
        trace_acc,
        trace_cfg,
        :residual_streams,
        residual_activation_name(index, :resid_mid),
        hidden,
        %{layer_index: index, stage: :resid_mid, axes: [:batch, :position, :d_model]}
      )

    xn2 = Layers.rms_norm(hidden, norm2, cfg.rms_norm_eps)

    trace_acc =
      maybe_capture(
        trace_acc,
        trace_cfg,
        :norm_telemetry,
        "blocks.#{index}.ln2.hook_normalized",
        xn2,
        %{layer_index: index, stage: :ln2, axes: [:batch, :position, :d_model]}
      )

    gate = Nx.dot(xn2, [2], gate_proj, [1])
    up = Nx.dot(xn2, [2], up_proj, [1])
    mlp = EMLX.Fast.swiglu(gate, up)
    out = Nx.dot(mlp, [2], down_proj, [1])

    trace_acc =
      trace_acc
      |> maybe_capture(trace_cfg, :mlp_activations, "blocks.#{index}.mlp.hook_pre", gate, %{
        layer_index: index,
        stage: :mlp_gate,
        axes: [:batch, :position, :d_mlp]
      })
      |> maybe_capture(trace_cfg, :mlp_activations, "blocks.#{index}.mlp.hook_up", up, %{
        layer_index: index,
        stage: :mlp_up,
        axes: [:batch, :position, :d_mlp]
      })
      |> maybe_capture(trace_cfg, :mlp_activations, "blocks.#{index}.mlp.hook_post", mlp, %{
        layer_index: index,
        stage: :mlp_activation,
        axes: [:batch, :position, :d_mlp]
      })
      |> maybe_capture(trace_cfg, :mlp_activations, "blocks.#{index}.hook_mlp_out", out, %{
        layer_index: index,
        stage: :mlp_out,
        axes: [:batch, :position, :d_model]
      })

    hidden = Nx.add(hidden, out)

    {hidden, trace_acc} =
      apply_residual_interventions(hidden, index, :resid_post, trace_cfg, trace_acc)

    trace_acc =
      maybe_capture(
        trace_acc,
        trace_cfg,
        :residual_streams,
        residual_activation_name(index, :resid_post),
        hidden,
        %{layer_index: index, stage: :resid_post, axes: [:batch, :position, :d_model]}
      )

    {hidden, k_new, v_new, trace_acc}
  end

  defp trace_config(opts) do
    %{
      captures:
        opts |> Keyword.get(:capture, []) |> List.wrap() |> Enum.map(&normalize_capture/1),
      interventions: opts |> Keyword.get(:interventions, []) |> List.wrap(),
      capture_intervention_evidence?: Keyword.get(opts, :capture_intervention_evidence, true)
    }
  end

  defp normalize_capture(capture) when is_binary(capture), do: capture
  defp normalize_capture(capture), do: capture

  defp fast_trace_path?(%{captures: captures, interventions: interventions}) do
    interventions == [] and
      Enum.all?(captures, &(&1 in [:cache_metadata, :final_logits, "unembed.hook_logits"]))
  end

  defp base_trace(input_ids, logits, kv_cache, current_len, output_len, state, trace_cfg) do
    trace = %{
      model_family: :qwen3,
      input_shape: Nx.shape(input_ids),
      logits_shape: Nx.shape(logits),
      current_length: current_len,
      output_length: output_len,
      activations: %{},
      captures: [],
      interventions: []
    }

    trace =
      if capture?(trace_cfg, :cache_metadata) or capture?(trace_cfg, :all) do
        Map.put(trace, :cache_metadata, cache_metadata(state, kv_cache, output_len))
      else
        trace
      end

    if capture?(trace_cfg, :final_logits) or capture?(trace_cfg, "unembed.hook_logits") do
      put_activation(trace, "unembed.hook_logits", logits, %{
        stage: :final_logits,
        axes: [:batch, :d_vocab]
      })
    else
      trace
    end
  end

  defp input_length(input_ids), do: input_ids |> Nx.shape() |> elem(1)

  defp capture?(%{captures: captures}, capture) do
    :all in captures or capture in captures
  end

  defp maybe_capture(trace_acc, trace_cfg, group, activation_name, tensor, metadata) do
    if capture?(trace_cfg, group) or capture?(trace_cfg, activation_name) do
      put_capture(trace_acc, activation_name, tensor, metadata)
    else
      trace_acc
    end
  end

  defp put_capture(trace_acc, activation_name, tensor, metadata) do
    capture = %{
      activation_name: activation_name,
      shape: Nx.shape(tensor),
      metadata: metadata
    }

    %{
      trace_acc
      | activations: Map.put(trace_acc.activations, activation_name, tensor),
        captures: [capture | trace_acc.captures]
    }
  end

  defp put_activation(trace, activation_name, tensor, metadata) do
    capture = %{
      activation_name: activation_name,
      shape: Nx.shape(tensor),
      metadata: metadata
    }

    trace
    |> Map.update!(:activations, &Map.put(&1, activation_name, tensor))
    |> Map.update!(:captures, &[capture | &1])
  end

  defp maybe_capture_final_norm_scale(trace_acc, trace_cfg, last_hidden, eps) do
    if capture?(trace_cfg, :norm_telemetry) or capture?(trace_cfg, "ln_final.hook_scale") do
      scale =
        last_hidden
        |> Nx.pow(2)
        |> Nx.mean(axes: [-1], keep_axes: true)
        |> Nx.add(eps)
        |> Nx.rsqrt()

      {put_capture(trace_acc, "ln_final.hook_scale", scale, %{stage: :final_norm_scale}), scale}
    else
      {trace_acc, nil}
    end
  end

  defp attention_captures(trace_cfg) do
    []
    |> put_capture_group(trace_cfg, :attention_qkv, :qkv)
    |> put_capture_group(trace_cfg, :attention_z, :z)
    |> put_capture_group(trace_cfg, :attention_scores, :attention_scores)
    |> put_capture_group(trace_cfg, :attention_pattern, :attention_pattern)
  end

  defp put_capture_group(groups, trace_cfg, requested, emitted) do
    if capture?(trace_cfg, requested), do: [emitted | groups], else: groups
  end

  defp capture_attention_trace(trace_acc, trace_cfg, index, attention_trace) do
    trace_acc
    |> maybe_capture_attention(
      trace_cfg,
      :attention_qkv,
      attention_trace,
      :q,
      "blocks.#{index}.attn.hook_q",
      %{
        layer_index: index,
        axes: [:batch, :head, :position, :head_dim],
        qk_semantics: :post_qk_norm_rope
      }
    )
    |> maybe_capture_attention(
      trace_cfg,
      :attention_qkv,
      attention_trace,
      :k,
      "blocks.#{index}.attn.hook_k",
      %{
        layer_index: index,
        axes: [:batch, :kv_head, :position, :head_dim],
        qk_semantics: :post_qk_norm_rope
      }
    )
    |> maybe_capture_attention(
      trace_cfg,
      :attention_qkv,
      attention_trace,
      :v,
      "blocks.#{index}.attn.hook_v",
      %{
        layer_index: index,
        axes: [:batch, :kv_head, :position, :head_dim]
      }
    )
    |> maybe_capture_attention(
      trace_cfg,
      :attention_z,
      attention_trace,
      :z,
      "blocks.#{index}.attn.hook_z",
      %{
        layer_index: index,
        axes: [:batch, :head, :position, :head_dim]
      }
    )
    |> maybe_capture_attention(
      trace_cfg,
      :attention_scores,
      attention_trace,
      :attention_scores,
      "blocks.#{index}.attn.hook_scores",
      %{layer_index: index, axes: [:batch, :head, :query_position, :key_position]}
    )
    |> maybe_capture_attention(
      trace_cfg,
      :attention_pattern,
      attention_trace,
      :attention_pattern,
      "blocks.#{index}.attn.hook_pattern",
      %{layer_index: index, axes: [:batch, :head, :query_position, :key_position]}
    )
  end

  defp maybe_capture_attention(
         trace_acc,
         trace_cfg,
         group,
         attention_trace,
         key,
         activation_name,
         metadata
       ) do
    cond do
      not (capture?(trace_cfg, group) or capture?(trace_cfg, activation_name)) ->
        trace_acc

      Map.has_key?(attention_trace, key) ->
        put_capture(trace_acc, activation_name, Map.fetch!(attention_trace, key), metadata)

      true ->
        trace_acc
    end
  end

  defp apply_residual_interventions(hidden, layer_index, stage, trace_cfg, trace_acc) do
    trace_cfg.interventions
    |> Enum.filter(&matches_residual_intervention?(&1, layer_index, stage))
    |> Enum.reduce({hidden, trace_acc}, fn intervention, {current, acc} ->
      after_tensor = apply_intervention_op(current, intervention)

      event =
        intervention_event(intervention, current, after_tensor, layer_index, stage, trace_cfg)

      {after_tensor, %{acc | interventions: [event | acc.interventions]}}
    end)
  end

  defp matches_residual_intervention?(intervention, layer_index, stage)
       when is_map(intervention) do
    intervention_layer = Map.get(intervention, :layer_index, Map.get(intervention, :layer))
    intervention_stage = intervention |> Map.get(:stage) |> normalize_residual_stage()
    activation_name = Map.get(intervention, :activation_name)

    Map.get(intervention, :type, :residual) == :residual and
      intervention_layer == layer_index and
      (intervention_stage == stage or
         activation_name == residual_activation_name(layer_index, stage))
  end

  defp matches_residual_intervention?(_intervention, _layer_index, _stage), do: false

  defp apply_intervention_op(tensor, %{op: :zero}), do: Nx.multiply(tensor, 0)

  defp apply_intervention_op(tensor, %{op: :add} = intervention) do
    Nx.add(tensor, fetch_intervention_value!(intervention))
  end

  defp apply_intervention_op(tensor, %{op: :replace} = intervention) do
    intervention |> fetch_intervention_value!() |> broadcast_like(tensor)
  end

  defp apply_intervention_op(tensor, %{op: :scale} = intervention) do
    Nx.multiply(tensor, Map.fetch!(intervention, :value))
  end

  defp apply_intervention_op(tensor, %{op: :multiply} = intervention) do
    Nx.multiply(tensor, fetch_intervention_value!(intervention))
  end

  defp apply_intervention_op(_tensor, %{op: op}) do
    raise ArgumentError, "unsupported residual intervention op #{inspect(op)}"
  end

  defp fetch_intervention_value!(%{value: nil}) do
    raise ArgumentError, "residual intervention requires a non-nil value"
  end

  defp fetch_intervention_value!(%{value: value}), do: value

  defp broadcast_like(value, tensor) when is_number(value),
    do: Nx.broadcast(value, Nx.shape(tensor))

  defp broadcast_like(%Nx.Tensor{} = value, tensor) do
    if Nx.shape(value) == Nx.shape(tensor) do
      value
    else
      Nx.broadcast(value, Nx.shape(tensor))
    end
  end

  defp intervention_event(intervention, before, after_tensor, layer_index, stage, trace_cfg) do
    event = %{
      id:
        Map.get(
          intervention,
          :id,
          default_intervention_id(layer_index, stage, Map.fetch!(intervention, :op))
        ),
      type: :residual,
      layer_index: layer_index,
      stage: stage,
      activation_name: residual_activation_name(layer_index, stage),
      op: Map.fetch!(intervention, :op),
      before_shape: Nx.shape(before),
      after_shape: Nx.shape(after_tensor),
      metadata: Map.get(intervention, :metadata, %{})
    }

    if trace_cfg.capture_intervention_evidence? do
      event |> Map.put(:before, before) |> Map.put(:after, after_tensor)
    else
      event
    end
  end

  defp normalize_residual_stage(nil), do: nil
  defp normalize_residual_stage(:pre), do: :resid_pre
  defp normalize_residual_stage(:mid), do: :resid_mid
  defp normalize_residual_stage(:post), do: :resid_post
  defp normalize_residual_stage(:hook_resid_pre), do: :resid_pre
  defp normalize_residual_stage(:hook_resid_mid), do: :resid_mid
  defp normalize_residual_stage(:hook_resid_post), do: :resid_post

  defp normalize_residual_stage(stage) when stage in [:resid_pre, :resid_mid, :resid_post],
    do: stage

  defp normalize_residual_stage(stage) when is_binary(stage) do
    case stage do
      "pre" -> :resid_pre
      "mid" -> :resid_mid
      "post" -> :resid_post
      "hook_resid_pre" -> :resid_pre
      "hook_resid_mid" -> :resid_mid
      "hook_resid_post" -> :resid_post
      "resid_pre" -> :resid_pre
      "resid_mid" -> :resid_mid
      "resid_post" -> :resid_post
      _ -> stage
    end
  end

  defp residual_activation_name(layer_index, :resid_pre),
    do: "blocks.#{layer_index}.hook_resid_pre"

  defp residual_activation_name(layer_index, :resid_mid),
    do: "blocks.#{layer_index}.hook_resid_mid"

  defp residual_activation_name(layer_index, :resid_post),
    do: "blocks.#{layer_index}.hook_resid_post"

  defp default_intervention_id(layer_index, stage, op) do
    "#{residual_activation_name(layer_index, stage)}:#{op}"
  end
end
