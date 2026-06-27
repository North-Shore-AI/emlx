defmodule EMLXAxon.Qwen3TraceTest do
  use ExUnit.Case, async: false

  alias EMLXAxon.Qwen3.{Generate, Model}

  @backend {EMLX.Backend, device: :cpu}

  test "forward_trace returns the same logits as forward with no captures or interventions" do
    state = tiny_state()
    input_ids = to_backend(Nx.tensor([[1, 2]], type: :s64))

    {expected_logits, _kv} = Model.forward(input_ids, tiny_kv_cache(state, 8), 0, state)

    {actual_logits, _kv, trace} =
      Model.forward_trace(input_ids, tiny_kv_cache(state, 8), 0, state)

    assert_all_close(actual_logits, expected_logits)
    assert trace.activations == %{}
    assert trace.interventions == []
  end

  test "cache_metadata describes the configured Qwen3 KV cache without reading cache values" do
    state = tiny_state()
    metadata = Model.cache_metadata(state, tiny_kv_cache(state, 8), 3)

    assert metadata.model_family == :qwen3
    assert metadata.layer_count == 1
    assert metadata.configured_layers == 1
    assert metadata.num_attention_heads == 2
    assert metadata.num_key_value_heads == 1
    assert metadata.head_dim == 2
    assert metadata.current_length == 3
    assert metadata.max_length == 8
    assert metadata.layout == [:batch, :kv_head, :position, :head_dim]

    assert [
             %{
               layer_index: 0,
               key_shape: {1, 1, 8, 2},
               value_shape: {1, 1, 8, 2},
               current_length: 3,
               max_length: 8
             }
           ] = metadata.layers
  end

  test "generate_trace emits the same greedy token ids as generate" do
    state = tiny_state()
    input_ids = to_backend(Nx.tensor([[1, 2]], type: :s64))

    opts = [
      backend: @backend,
      max_len: 8,
      max_new_tokens: 4,
      profile_timing: false,
      sampler: :greedy
    ]

    {expected_tokens, _timing} = Generate.generate(input_ids, state, opts)
    {actual_tokens, %{trace: trace}} = Generate.generate_trace(input_ids, state, opts)

    assert actual_tokens == expected_tokens
    assert Enum.map(trace.steps, & &1.token_id) == expected_tokens
    assert Enum.map(trace.steps, & &1.step_index) == [1, 2, 3, 4]
    assert hd(trace.steps).phase == :prefill
    assert hd(trace.steps).cache_metadata.current_length == 2
    assert List.last(trace.steps).cache_metadata.current_length == 5
  end

  test "residual intervention changes logits and emits before/after evidence" do
    state = tiny_state()
    input_ids = to_backend(Nx.tensor([[1, 2]], type: :s64))

    {expected_logits, _kv, _trace} =
      Model.forward_trace(input_ids, tiny_kv_cache(state, 8), 0, state)

    intervention = Model.residual_intervention(0, :resid_post, :zero, id: "zero-final-residual")

    {patched_logits, _kv, trace} =
      Model.forward_trace(input_ids, tiny_kv_cache(state, 8), 0, state,
        capture: [:residual_streams],
        interventions: [intervention]
      )

    refute_all_close(patched_logits, expected_logits)

    assert [
             %{
               id: "zero-final-residual",
               activation_name: "blocks.0.hook_resid_post",
               op: :zero,
               before_shape: {1, 2, 4},
               after_shape: {1, 2, 4}
             }
           ] = trace.interventions

    assert %Nx.Tensor{} = trace.activations["blocks.0.hook_resid_post"]
  end

  test "forward_trace captures Qwen3 internals as lazy tensors with canonical names" do
    state = tiny_state()
    input_ids = to_backend(Nx.tensor([[1, 2]], type: :s64))

    {_logits, _kv, trace} =
      Model.forward_trace(input_ids, tiny_kv_cache(state, 8), 0, state,
        capture: [
          :attention_pattern,
          :attention_qkv,
          :attention_scores,
          :attention_z,
          :final_logits,
          :mlp_activations,
          :norm_telemetry,
          :residual_streams
        ]
      )

    assert Nx.shape(trace.activations["blocks.0.hook_resid_pre"]) == {1, 2, 4}
    assert Nx.shape(trace.activations["blocks.0.hook_resid_mid"]) == {1, 2, 4}
    assert Nx.shape(trace.activations["blocks.0.hook_resid_post"]) == {1, 2, 4}
    assert Nx.shape(trace.activations["blocks.0.attn.hook_q"]) == {1, 2, 2, 2}
    assert Nx.shape(trace.activations["blocks.0.attn.hook_k"]) == {1, 1, 2, 2}
    assert Nx.shape(trace.activations["blocks.0.attn.hook_v"]) == {1, 1, 2, 2}
    assert Nx.shape(trace.activations["blocks.0.attn.hook_z"]) == {1, 2, 2, 2}
    assert Nx.shape(trace.activations["blocks.0.attn.hook_scores"]) == {1, 2, 2, 2}
    assert Nx.shape(trace.activations["blocks.0.attn.hook_pattern"]) == {1, 2, 2, 2}
    assert Nx.shape(trace.activations["blocks.0.mlp.hook_pre"]) == {1, 2, 6}
    assert Nx.shape(trace.activations["blocks.0.mlp.hook_post"]) == {1, 2, 6}
    assert Nx.shape(trace.activations["blocks.0.hook_mlp_out"]) == {1, 2, 4}
    assert Nx.shape(trace.activations["blocks.0.ln1.hook_normalized"]) == {1, 2, 4}
    assert Nx.shape(trace.activations["blocks.0.ln2.hook_normalized"]) == {1, 2, 4}
    assert Nx.shape(trace.activations["ln_final.hook_scale"]) == {1, 1}
    assert Nx.shape(trace.activations["ln_final.hook_normalized"]) == {1, 4}
    assert Nx.shape(trace.activations["unembed.hook_logits"]) == {1, 7}
  end

  defp tiny_state do
    cfg = %{
      hidden_size: 4,
      intermediate_size: 6,
      num_attention_heads: 2,
      num_key_value_heads: 1,
      head_dim: 2,
      num_hidden_layers: 1,
      vocab_size: 7,
      rms_norm_eps: 1.0e-6,
      rope_theta: 10_000.0,
      tie_word_embeddings: false,
      eos_token_id: 999
    }

    layer = %{
      input_layernorm: to_backend(Nx.tensor([1.0, 1.0, 1.0, 1.0])),
      post_attention_layernorm: to_backend(Nx.tensor([1.0, 1.0, 1.0, 1.0])),
      q_norm: to_backend(Nx.tensor([1.0, 1.0])),
      k_norm: to_backend(Nx.tensor([1.0, 1.0])),
      q_proj: to_backend(Nx.iota({4, 4}) |> Nx.add(1) |> Nx.divide(100)),
      k_proj: to_backend(Nx.iota({2, 4}) |> Nx.add(1) |> Nx.divide(100)),
      v_proj: to_backend(Nx.iota({2, 4}) |> Nx.add(1) |> Nx.divide(80)),
      o_proj: to_backend(Nx.iota({4, 4}) |> Nx.add(1) |> Nx.divide(90)),
      gate_proj: to_backend(Nx.iota({6, 4}) |> Nx.add(1) |> Nx.divide(70)),
      up_proj: to_backend(Nx.iota({6, 4}) |> Nx.add(1) |> Nx.divide(60)),
      down_proj: to_backend(Nx.iota({4, 6}) |> Nx.add(1) |> Nx.divide(50))
    }

    %Model.State{
      embed_tokens: to_backend(Nx.iota({7, 4}) |> Nx.add(1) |> Nx.divide(10)),
      layers: [layer],
      norm: to_backend(Nx.tensor([1.0, 1.0, 1.0, 1.0])),
      lm_head: to_backend(Nx.iota({7, 4}) |> Nx.add(1) |> Nx.divide(40)),
      config: cfg
    }
  end

  defp tiny_kv_cache(%Model.State{config: cfg, layers: layers}, max_len) do
    for _layer <- layers do
      {
        to_backend(Nx.broadcast(0.0, {1, cfg.num_key_value_heads, max_len, cfg.head_dim})),
        to_backend(Nx.broadcast(0.0, {1, cfg.num_key_value_heads, max_len, cfg.head_dim}))
      }
    end
  end

  defp to_backend(tensor), do: Nx.backend_transfer(tensor, @backend)

  defp assert_all_close(left, right) do
    assert Nx.all_close(Nx.backend_transfer(left), Nx.backend_transfer(right), atol: 1.0e-4)
           |> Nx.to_number() == 1
  end

  defp refute_all_close(left, right) do
    refute Nx.all_close(Nx.backend_transfer(left), Nx.backend_transfer(right), atol: 1.0e-4)
           |> Nx.to_number() == 1
  end
end
