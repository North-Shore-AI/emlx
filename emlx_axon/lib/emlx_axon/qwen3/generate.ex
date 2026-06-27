defmodule EMLXAxon.Qwen3.Generate do
  @moduledoc """
  Autoregressive token generation loop.

  `EMLX.eval` is called once per token, at the sampler boundary, so the
  full 28-layer forward runs as a single lazy MLX graph before any CPU
  synchronisation.

  ## Usage

      {:ok, state}     = Loader.load(model_path)
      {:ok, tokenizer} = Bumblebee.load_tokenizer({:hf, "Qwen/Qwen3-0.6B"})

      encoded   = Bumblebee.apply_tokenizer(tokenizer, "Hello")
      input_ids = encoded["input_ids"]

      {tokens, timing} = Generate.generate(input_ids, state,
        max_new_tokens: 100,
        sampler: :greedy
      )
  """

  alias EMLXAxon.Qwen3.{Model, Sampler}

  @cpu_backend Nx.BinaryBackend

  @default_max_new_tokens 100
  @default_max_len 2048

  @doc """
  Run the autoregressive generation loop.

  ## Options

  - `:max_new_tokens` — max number of tokens to generate (default 100)
  - `:max_len`        — KV cache allocation size (default 2048); ignored when `:kv_cache` is given
  - `:kv_cache`       — pre-allocated KV cache from `Model.init_kv_cache/2`; if provided,
                        `Model.init_kv_cache/2` is skipped. The cache is used as-is — callers
                        are responsible for ensuring it is clean (stale K/V beyond `current_len`
                        is never read because `Model.forward/4` slices to the valid prefix).
  - `:sampler`        — `:greedy | :top_p_cpu | :top_p_gpu` (default `:greedy`)
  - `:temperature`    — float, passed to samplers that use it (default 0.95)
  - `:top_p`          — float, passed to nucleus samplers (default 0.9)
  - `:rng_key`        — `Nx.Random.key/1`, used by `:top_p_gpu` (split each step via
                        `Nx.Random.split/2`; avoids host time + transfer per token)
  - `:backend`        — EMLX backend for generated cache/token buffers
                        (default `{EMLX.Backend, device: :gpu}`)
  - `:profile_timing` — when `true` (default), record `per_token_ms` decode samples via
                        `System.monotonic_time/1` each step; set `false` to skip that overhead
                        (prefill/total wall time is still measured)

  ## Returns

  `{generated_token_ids, %{timing: timing_map}}` where `timing_map` has:
  - `:prefill_ms`     — first-token time in milliseconds
  - `:per_token_ms`   — list of per-token decode times (median ≈ steady-state)
  - `:total_ms`       — wall time for the whole call
  """
  @spec generate(Nx.Tensor.t(), Model.State.t(), keyword()) ::
          {[non_neg_integer()], map()}
  def generate(input_ids, %Model.State{} = state, opts \\ []) do
    max_new = Keyword.get(opts, :max_new_tokens, @default_max_new_tokens)
    max_len = Keyword.get(opts, :max_len, @default_max_len)
    sampler = Keyword.get(opts, :sampler, :greedy)
    temp = Keyword.get(opts, :temperature, 0.95)
    top_p = Keyword.get(opts, :top_p, 0.9)
    rng_key = Keyword.get(opts, :rng_key, Nx.Random.key(42))
    profile_timing? = Keyword.get(opts, :profile_timing, true)

    backend =
      Keyword.get(opts, :backend, {EMLX.Backend, device: Keyword.get(opts, :device, :gpu)})

    kv_cache =
      case Keyword.fetch(opts, :kv_cache) do
        {:ok, prealloc} -> prealloc
        :error -> Model.init_kv_cache(state, max_len, backend: backend)
      end

    # Reused {1,1} token buffer for decode steps (avoids reallocating the slot each token).
    decode_slot =
      if max_new > 1 do
        Nx.broadcast(Nx.tensor(0, type: :s64, backend: @cpu_backend), {1, 1})
        |> Nx.backend_transfer(backend)
      else
        nil
      end

    # Prefill: pass the full prompt in one forward
    t0 = System.monotonic_time(:millisecond)

    {rng_key, first_gpu_key} = advance_rng_for_gpu(sampler, rng_key, backend)

    {logits, kv_cache} = Model.forward(input_ids, kv_cache, 0, state)
    first_token = sample(logits, sampler, temp, top_p, first_gpu_key)
    # Sync to GPU here (once per token)
    EMLX.eval(EMLX.Backend.from_nx(first_token))

    t1 = System.monotonic_time(:millisecond)
    prefill_ms = t1 - t0

    # Native path uses `{1, prompt_len}`; KV length tracks sequence dimension.
    current_len = elem(Nx.shape(input_ids), 1)
    eos_id = eos_token_id(state)

    decode_ctx = {eos_id, sampler, temp, top_p, state, profile_timing?, backend}

    # Tail-recursive decode: max_new - 1 steps after prefill (no Enum range / closure).
    remaining_decode = max(max_new - 1, 0)

    {tokens, per_token_ms, _kv, _cur, _rng, _decode_slot} =
      decode_tokens(
        remaining_decode,
        [Nx.to_number(first_token)],
        [],
        kv_cache,
        current_len,
        rng_key,
        decode_slot,
        decode_ctx
      )

    t_end = System.monotonic_time(:millisecond)

    timing = %{
      prefill_ms: prefill_ms,
      per_token_ms: :lists.reverse(per_token_ms),
      total_ms: t_end - t0
    }

    {:lists.reverse(tokens), %{timing: timing}}
  end

  @doc """
  Run autoregressive generation and return per-token lazy trace records.

  The generated token sequence follows the same cached decode path as
  `generate/3`. Trace step tensors remain on the configured backend unless a
  caller explicitly transfers them.

  Additional options:

  - `:capture` — model trace capture groups passed to `Model.forward_trace/5`;
    `:cache_metadata` is always included.
  - `:interventions` — residual interventions passed to `Model.forward_trace/5`.
  - `:trace_logits` — include per-step logits tensor refs (default `true`).
  """
  @spec generate_trace(Nx.Tensor.t(), Model.State.t(), keyword()) ::
          {[non_neg_integer()], map()}
  def generate_trace(input_ids, %Model.State{} = state, opts \\ []) do
    max_new = Keyword.get(opts, :max_new_tokens, @default_max_new_tokens)
    max_len = Keyword.get(opts, :max_len, @default_max_len)
    sampler = Keyword.get(opts, :sampler, :greedy)
    temp = Keyword.get(opts, :temperature, 0.95)
    top_p = Keyword.get(opts, :top_p, 0.9)
    rng_key = Keyword.get(opts, :rng_key, Nx.Random.key(42))
    profile_timing? = Keyword.get(opts, :profile_timing, true)

    backend =
      Keyword.get(opts, :backend, {EMLX.Backend, device: Keyword.get(opts, :device, :gpu)})

    trace_logits? = Keyword.get(opts, :trace_logits, true)
    model_trace_opts = model_trace_opts(opts)

    kv_cache =
      case Keyword.fetch(opts, :kv_cache) do
        {:ok, prealloc} -> prealloc
        :error -> Model.init_kv_cache(state, max_len, backend: backend)
      end

    decode_slot =
      if max_new > 1 do
        Nx.broadcast(Nx.tensor(0, type: :s64, backend: @cpu_backend), {1, 1})
        |> Nx.backend_transfer(backend)
      else
        nil
      end

    t0 = System.monotonic_time(:millisecond)
    {rng_key, first_gpu_key} = advance_rng_for_gpu(sampler, rng_key, backend)

    {logits, kv_cache, model_trace} =
      Model.forward_trace(input_ids, kv_cache, 0, state, model_trace_opts)

    first_token = sample(logits, sampler, temp, top_p, first_gpu_key)
    EMLX.eval(EMLX.Backend.from_nx(first_token))

    t1 = System.monotonic_time(:millisecond)
    prefill_ms = t1 - t0

    prompt_len = elem(Nx.shape(input_ids), 1)
    eos_id = eos_token_id(state)

    first_step =
      generation_step(
        1,
        :prefill,
        prompt_len,
        0,
        prompt_len,
        first_token,
        logits,
        model_trace,
        trace_logits?
      )

    remaining_decode = max(max_new - 1, 0)

    decode_ctx =
      {eos_id, sampler, temp, top_p, state, profile_timing?, backend, model_trace_opts,
       trace_logits?}

    {tokens, per_token_ms, steps, _kv, _cur, _rng, _decode_slot} =
      decode_tokens_trace(
        remaining_decode,
        [Nx.to_number(first_token)],
        [],
        [first_step],
        kv_cache,
        prompt_len,
        rng_key,
        decode_slot,
        decode_ctx
      )

    t_end = System.monotonic_time(:millisecond)

    timing = %{
      prefill_ms: prefill_ms,
      per_token_ms: :lists.reverse(per_token_ms),
      total_ms: t_end - t0
    }

    generated_tokens = :lists.reverse(tokens)
    ordered_steps = :lists.reverse(steps)

    {generated_tokens,
     %{
       timing: timing,
       trace: %{
         steps: ordered_steps,
         generated_token_ids: generated_tokens,
         prompt_length: prompt_len,
         requested_max_new_tokens: max_new,
         emitted_steps: length(ordered_steps),
         cache_offset_source: :emlx_qwen3_generation_trace
       }
     }}
  end

  # ── Helpers ───────────────────────────────────────────────────────────────

  defp decode_tokens(0, acc_tokens, acc_times, kv, cur, rng_key, decode_slot, _ctx) do
    {acc_tokens, acc_times, kv, cur, rng_key, decode_slot}
  end

  defp decode_tokens(n, acc_tokens, acc_times, kv, cur, rng_key, decode_slot, ctx)
       when is_integer(n) and n > 0 do
    {eos_id, _, _, _, _, _, _} = ctx
    [last_id | _] = acc_tokens

    if last_id == eos_id do
      {acc_tokens, acc_times, kv, cur, rng_key, decode_slot}
    else
      decode_step_timed(n, acc_tokens, acc_times, kv, cur, rng_key, decode_slot, ctx, last_id)
    end
  end

  defp decode_step_timed(n, acc_tokens, acc_times, kv, cur, rng_key, decode_slot, ctx, last_id) do
    {_eos_id, sampler, temp, top_p, state, profile_timing?, backend} = ctx

    ts = if profile_timing?, do: System.monotonic_time(:millisecond)

    # Host {1,1} slice; put_slice uploads into the GPU decode_slot (no separate transfer).
    id_patch = Nx.tensor([[last_id]], type: :s64, backend: @cpu_backend)

    decode_slot = Nx.put_slice(decode_slot, [0, 0], id_patch)

    {logits, kv_new} = Model.forward(decode_slot, kv, cur, state)

    {rng_key, gpu_key} = advance_rng_for_gpu(sampler, rng_key, backend)
    next_token = sample(logits, sampler, temp, top_p, gpu_key)
    EMLX.eval(EMLX.Backend.from_nx(next_token))

    acc_times =
      if profile_timing? do
        te = System.monotonic_time(:millisecond)
        [te - ts | acc_times]
      else
        acc_times
      end

    decode_tokens(
      n - 1,
      [Nx.to_number(next_token) | acc_tokens],
      acc_times,
      kv_new,
      cur + 1,
      rng_key,
      decode_slot,
      ctx
    )
  end

  defp decode_tokens_trace(
         0,
         acc_tokens,
         acc_times,
         acc_steps,
         kv,
         cur,
         rng_key,
         decode_slot,
         _ctx
       ) do
    {acc_tokens, acc_times, acc_steps, kv, cur, rng_key, decode_slot}
  end

  defp decode_tokens_trace(
         n,
         acc_tokens,
         acc_times,
         acc_steps,
         kv,
         cur,
         rng_key,
         decode_slot,
         ctx
       )
       when is_integer(n) and n > 0 do
    {eos_id, _, _, _, _, _, _, _, _} = ctx
    [last_id | _] = acc_tokens

    if last_id == eos_id do
      {acc_tokens, acc_times, acc_steps, kv, cur, rng_key, decode_slot}
    else
      decode_step_trace(
        n,
        acc_tokens,
        acc_times,
        acc_steps,
        kv,
        cur,
        rng_key,
        decode_slot,
        ctx,
        last_id
      )
    end
  end

  defp decode_step_trace(
         n,
         acc_tokens,
         acc_times,
         acc_steps,
         kv,
         cur,
         rng_key,
         decode_slot,
         ctx,
         last_id
       ) do
    {_eos_id, sampler, temp, top_p, state, profile_timing?, _backend, model_trace_opts,
     trace_logits?} = ctx

    ts = if profile_timing?, do: System.monotonic_time(:millisecond)

    id_patch = Nx.tensor([[last_id]], type: :s64, backend: @cpu_backend)
    decode_slot = Nx.put_slice(decode_slot, [0, 0], id_patch)

    {logits, kv_new, model_trace} =
      Model.forward_trace(decode_slot, kv, cur, state, model_trace_opts)

    {rng_key, gpu_key} = advance_rng_for_gpu(sampler, rng_key, elem(ctx, 6))
    next_token = sample(logits, sampler, temp, top_p, gpu_key)
    EMLX.eval(EMLX.Backend.from_nx(next_token))

    acc_times =
      if profile_timing? do
        te = System.monotonic_time(:millisecond)
        [te - ts | acc_times]
      else
        acc_times
      end

    step_index = length(acc_tokens) + 1
    current_after = cur + 1

    step =
      generation_step(
        step_index,
        :decode,
        1,
        cur,
        current_after,
        next_token,
        logits,
        model_trace,
        trace_logits?
      )

    decode_tokens_trace(
      n - 1,
      [Nx.to_number(next_token) | acc_tokens],
      acc_times,
      [step | acc_steps],
      kv_new,
      current_after,
      rng_key,
      decode_slot,
      ctx
    )
  end

  defp generation_step(
         step_index,
         phase,
         input_length,
         current_length_before,
         current_length_after,
         token,
         logits,
         model_trace,
         trace_logits?
       ) do
    step = %{
      step_index: step_index,
      phase: phase,
      input_length: input_length,
      token_index: current_length_after,
      token_id: Nx.to_number(token),
      logits_shape: Nx.shape(logits),
      cache_metadata: Map.fetch!(model_trace, :cache_metadata),
      current_length_before: current_length_before,
      current_length_after: current_length_after,
      model_trace: model_trace
    }

    if trace_logits?, do: Map.put(step, :logits, logits), else: step
  end

  defp model_trace_opts(opts) do
    captures =
      opts
      |> Keyword.get(:capture, [])
      |> List.wrap()
      |> then(&[:cache_metadata | &1])
      |> Enum.uniq()

    [
      capture: captures,
      interventions: Keyword.get(opts, :interventions, []),
      capture_intervention_evidence: Keyword.get(opts, :capture_intervention_evidence, true)
    ]
  end

  defp sample(logits, :greedy, _temp, _top_p, _key), do: Sampler.greedy(logits)

  defp sample(logits, :top_p_cpu, temp, top_p, _key),
    do: Sampler.top_p_cpu(logits, temp, top_p)

  defp sample(logits, :top_p_gpu, temp, _top_p, gpu_key) do
    Sampler.top_p_gpu(logits, gpu_key, temperature: temp)
  end

  defp advance_rng_for_gpu(:top_p_gpu, key, backend) do
    keys = Nx.Random.split(key, parts: 2)

    k_this =
      keys[[0..0, ..]]
      |> Nx.squeeze(axes: [0])
      |> Nx.backend_transfer(backend)

    k_next = keys[[1..1, ..]] |> Nx.squeeze(axes: [0])
    {k_next, k_this}
  end

  defp advance_rng_for_gpu(_sampler, key, _backend), do: {key, nil}

  defp eos_token_id(%Model.State{config: cfg}) do
    cfg[:eos_token_id] || 151_645
  end
end
