defmodule EMLXAxon.Qwen3.Attention do
  @moduledoc """
  Grouped-query attention (GQA) for Qwen3, with a preallocated KV cache.

  KV cache layout: `{1, num_kv_heads, max_len, head_dim}` (heads before sequence).
  This layout lets us write `k` (already in `{B, N, T, D}` after transposing) into
  the cache without an extra transpose, and feeds directly into
  `EMLX.Fast.scaled_dot_product_attention` which expects `{B, N, T, D}`.

  RoPE is computed by `EMLX.Fast.rope/6` (single Metal shader, no precomputed
  cos/sin needed). The `offset` is the current cache fill length.
  """

  alias EMLXAxon.Qwen3.Layers

  @doc """
  GQA forward.

  Inputs:
  - `hidden`      — `{1, seq_len, hidden_size}` (post-norm)
  - `k_cache`     — `{1, num_kv_heads, max_len, head_dim}` preallocated
  - `v_cache`     — `{1, num_kv_heads, max_len, head_dim}` preallocated
  - `current_len` — number of valid positions already in the cache
  - `q_proj`, `k_proj`, `v_proj`, `o_proj` — quantized weight tensors
  - `q_norm`, `k_norm` — per-head RMSNorm weights (Qwen3 variant)
  - `cfg`         — model config map

  Returns `{attn_out, k_cache_updated, v_cache_updated}`.
  """
  def forward(
        hidden,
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
      ) do
    {out, k_cache, v_cache, _trace} =
      do_forward(
        hidden,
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
        []
      )

    {out, k_cache, v_cache}
  end

  @doc """
  GQA forward with optional lazy trace tensors.

  Supported captures:
  - `:qkv` stores post-QK-norm, post-RoPE Q/K tensors plus V tensors
  - `:z` stores per-head attention outputs before `o_proj`
  - `:attention_scores` stores masked attention logits
  - `:attention_pattern` stores softmax attention probabilities

  Captured values remain backend tensors; this function does not transfer them
  to the host.
  """
  def forward_trace(
        hidden,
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
        opts \\ []
      ) do
    do_forward(
      hidden,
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
      opts
    )
  end

  defp do_forward(
         hidden,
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
         opts
       ) do
    num_heads = cfg.num_attention_heads
    num_kv_heads = cfg.num_key_value_heads
    head_dim = cfg.head_dim
    scale = 1.0 / :math.sqrt(head_dim)
    theta = cfg.rope_theta

    hidden_shape = Nx.shape(hidden)
    batch = elem(hidden_shape, 0)
    seq_len = elem(hidden_shape, 1)

    # Quantized projections — EMLX dispatches to quantized_matmul via backend
    q = Nx.dot(hidden, [2], q_proj, [1]) |> Nx.reshape({batch, seq_len, num_heads, head_dim})
    k = Nx.dot(hidden, [2], k_proj, [1]) |> Nx.reshape({batch, seq_len, num_kv_heads, head_dim})
    v = Nx.dot(hidden, [2], v_proj, [1]) |> Nx.reshape({batch, seq_len, num_kv_heads, head_dim})

    # Qwen3 per-head QK RMSNorm before RoPE (normalises over last axis = head_dim)
    q = Layers.rms_norm(q, q_norm, cfg.rms_norm_eps)
    k = Layers.rms_norm(k, k_norm, cfg.rms_norm_eps)

    # Transpose to {B, N, T, D} — required by mlx::fast::rope and sdpa
    q = Nx.transpose(q, axes: [0, 2, 1, 3])
    k = Nx.transpose(k, axes: [0, 2, 1, 3])
    v = Nx.transpose(v, axes: [0, 2, 1, 3])

    # Fused RoPE: computes cos/sin internally; offset = tokens already in cache
    q = EMLX.Fast.rope(q, head_dim, false, theta, 1.0, current_len)
    k = EMLX.Fast.rope(k, head_dim, false, theta, 1.0, current_len)

    # Fused cache update + SDPA via kv_cache_sdpa_update.
    #
    # The NIF move-extracts k_cache / v_cache from their ENIF resources before
    # slice_update, enabling MLX's donation optimisation at eval time: the
    # existing 4 MB Metal buffer is reused in-place — no new allocation needed.
    # The slice and SDPA are fused in the same lazy graph, so they land in one
    # Metal command buffer submission.
    #
    # Deliberately still the eager `EMLX.kv_cache_sdpa_update/7` NIF, not the
    # traced `EMLX.Fast.kv_cache_sdpa_update/8` added upstream in
    # elixir-nx/emlx#124: that traced op only pays off inside a *compiled*
    # `:while`-based decode loop (it exists to avoid a host round-trip per
    # iteration of such a loop), which this eager per-token loop is not, and
    # upstream's own PR description says it was built as a spike after
    # concluding donation can't survive `:while`-carry storage anyway — i.e.
    # not expected to help throughput even in its target use case. Adopting
    # it here would mean rewriting this decode loop around a compiled
    # `Nx.Defn`/`:while` graph, a separate, larger, hardware-verifiable-only
    # change, not a drop-in swap.
    {attn_ref, k_cache_ref, v_cache_ref} =
      EMLX.kv_cache_sdpa_update(
        EMLX.Backend.from_nx(q),
        EMLX.Backend.from_nx(k),
        EMLX.Backend.from_nx(v),
        EMLX.Backend.from_nx(k_cache),
        EMLX.Backend.from_nx(v_cache),
        current_len,
        scale
      )

    z = EMLX.Backend.to_nx(attn_ref)
    k_cache = EMLX.Backend.to_nx(k_cache_ref)
    v_cache = EMLX.Backend.to_nx(v_cache_ref)

    # Reshape: {B, N_q, T_q, D} → {B, T_q, N_q, D} → {B, T, hidden}
    attn_out =
      z
      |> Nx.transpose(axes: [0, 2, 1, 3])
      |> Nx.reshape({batch, seq_len, num_heads * head_dim})

    out = Nx.dot(attn_out, [2], o_proj, [1])

    trace = attention_trace(opts, q, k, v, z, k_cache, current_len, seq_len, cfg)

    {out, k_cache, v_cache, trace}
  end

  defp attention_trace(opts, q, k, v, z, k_cache, current_len, seq_len, cfg) do
    captures = Keyword.get(opts, :capture, [])

    %{}
    |> maybe_put_trace(:q, capture?(captures, :qkv), q)
    |> maybe_put_trace(:k, capture?(captures, :qkv), k)
    |> maybe_put_trace(:v, capture?(captures, :qkv), v)
    |> maybe_put_trace(:z, capture?(captures, :z), z)
    |> maybe_put_attention_scores(captures, q, k_cache, current_len, seq_len, cfg)
  end

  defp maybe_put_attention_scores(trace, captures, q, k_cache, current_len, seq_len, cfg) do
    if capture?(captures, :attention_scores) or capture?(captures, :attention_pattern) do
      scores = attention_scores(q, k_cache, current_len, seq_len, cfg)

      trace
      |> maybe_put_trace(:attention_scores, capture?(captures, :attention_scores), scores)
      |> maybe_put_trace(
        :attention_pattern,
        capture?(captures, :attention_pattern),
        softmax_last_axis(scores)
      )
    else
      trace
    end
  end

  defp attention_scores(q, k_cache, current_len, seq_len, cfg) do
    valid_len = current_len + seq_len
    {batch, _num_kv_heads, _max_len, head_dim} = Nx.shape(k_cache)

    keys =
      k_cache
      |> Nx.slice([0, 0, 0, 0], [batch, cfg.num_key_value_heads, valid_len, head_dim])
      |> expand_kv_heads(cfg.num_attention_heads, cfg.num_key_value_heads)

    scores =
      q
      |> Nx.new_axis(-2)
      |> Nx.multiply(Nx.new_axis(keys, -3))
      |> Nx.sum(axes: [-1])
      |> Nx.multiply(1.0 / :math.sqrt(cfg.head_dim))

    scores
    |> apply_causal_mask(current_len, seq_len, valid_len)
  end

  defp expand_kv_heads(kv, num_heads, num_heads), do: kv

  defp expand_kv_heads(kv, num_heads, num_kv_heads) do
    repeats = div(num_heads, num_kv_heads)
    indices = Enum.map(0..(num_heads - 1), &div(&1, repeats))
    Nx.take(kv, Nx.tensor(indices, type: :s64), axis: 1)
  end

  defp apply_causal_mask(scores, current_len, seq_len, valid_len) do
    query_positions = Nx.iota({1, 1, seq_len, 1}) |> Nx.add(current_len)
    key_positions = Nx.iota({1, 1, 1, valid_len})
    mask = key_positions |> Nx.less_equal(query_positions) |> Nx.broadcast(Nx.shape(scores))
    Nx.select(mask, scores, -1.0e9)
  end

  defp softmax_last_axis(tensor) do
    shifted = Nx.subtract(tensor, Nx.reduce_max(tensor, axes: [-1], keep_axes: true))
    exp = Nx.exp(shifted)
    Nx.divide(exp, Nx.sum(exp, axes: [-1], keep_axes: true))
  end

  defp maybe_put_trace(trace, _key, false, _value), do: trace
  defp maybe_put_trace(trace, key, true, value), do: Map.put(trace, key, value)

  defp capture?(captures, capture) do
    :all in captures or capture in captures
  end
end
