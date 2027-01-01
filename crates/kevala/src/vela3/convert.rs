//! Converts an upstream `vllm-sr/vela3.1-pico-150m` (or `vela3.1-pico-380m`) checkpoint
//! (`model.safetensors`, `config.json`, `tokenizer.json`) into a `.kevala` pack.

use crate::convert::{quantize, validate_tokenizer_vocab};
use crate::json::Value;
use crate::pack::Writer;
use crate::tokenizer::Tokenizer;

pub struct Options {
    pub block: usize,
    pub q8: bool,
    pub model: Value,
}

fn read_f32_tensor(st_bytes: &[u8], data_start: usize, header: &Value, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
    let t = header.get(name).ok_or_else(|| format!("safetensors missing tensor {name}"))?;
    let dtype = t.get("dtype").and_then(Value::as_str).unwrap_or("");
    if dtype != "F32" {
        return Err(format!("tensor {name}: expected F32, got {dtype:?}"));
    }
    let shape: Vec<usize> = t
        .get("shape")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("{name}: missing shape"))?
        .iter()
        .map(|d| d.as_usize().ok_or_else(|| format!("{name}: bad shape")))
        .collect::<Result<_, _>>()?;
    let offs = t
        .get("data_offsets")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("{name}: missing data_offsets"))?;
    let start = data_start + offs[0].as_usize().ok_or("bad offset start")?;
    let end = data_start + offs[1].as_usize().ok_or("bad offset end")?;
    let raw = st_bytes.get(start..end).ok_or_else(|| format!("{name}: data range out of bounds"))?;
    let vals: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Ok((shape, vals))
}

fn push_f32(w: &mut Writer, name: &str, shape: Vec<usize>, data: Vec<f32>, out_tensors: &mut Vec<(String, Vec<u8>)>) {
    w.add_f32(name, &shape);
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    out_tensors.push((name.to_string(), bytes));
}

fn push_mat(
    w: &mut Writer,
    name: &str,
    shape: Vec<usize>,
    data: Vec<f32>,
    q8: bool,
    block: usize,
    out_tensors: &mut Vec<(String, Vec<u8>)>,
) {
    if q8 && shape.len() == 2 && shape[1] % block == 0 {
        let (rows, cols) = (shape[0], shape[1]);
        let (q, scales) = quantize(&data, rows, cols, block);
        w.add_q8(name, rows, cols, block);
        let q_bytes: Vec<u8> = q.into_iter().map(|b| b as u8).collect();
        let mut s_bytes = Vec::with_capacity(scales.len() * 4);
        for s in scales {
            s_bytes.extend_from_slice(&s.to_le_bytes());
        }
        out_tensors.push((name.to_string(), q_bytes));
        out_tensors.push((format!("{name}.scales"), s_bytes));
    } else {
        push_f32(w, name, shape, data, out_tensors);
    }
}

pub fn convert(
    st_bytes: &[u8],
    config_json: &str,
    tokenizer_json: &str,
    opt: &Options,
) -> Result<Vec<u8>, String> {
    if st_bytes.len() < 8 {
        return Err("safetensors too short".into());
    }
    let hlen = u64::from_le_bytes(st_bytes[..8].try_into().unwrap()) as usize;
    let htext = std::str::from_utf8(st_bytes.get(8..8 + hlen).ok_or("truncated safetensors header")?)
        .map_err(|_| "safetensors header not UTF-8")?;
    let header = Value::parse(htext).map_err(|e| format!("safetensors header: {e}"))?;
    let data_start = 8 + hlen;

    let cfg = Value::parse(config_json).map_err(|e| format!("config.json: {e}"))?;
    let dec = cfg.get("decision").ok_or("config.json: missing decision section")?;
    let tok = Tokenizer::from_hf_json(tokenizer_json)?;

    let layers = cfg.get("num_hidden_layers").and_then(Value::as_usize).ok_or("no num_hidden_layers")?;
    let vocab = cfg.get("vocab_size").and_then(Value::as_usize).ok_or("no vocab_size")?;
    let n_vocab_base = dec.get("n_vocab_base").and_then(Value::as_usize).unwrap_or(vocab);
    validate_tokenizer_vocab(tok.vocab_size(), n_vocab_base, vocab)?;

    let (_, log_tau_v) = read_f32_tensor(st_bytes, data_start, &header, "log_tau")?;
    let tau = log_tau_v[0].exp() as f64;

    let pack_cfg = Value::Object(vec![
        ("arch".into(), Value::Str("vela3".into())),
        ("modalities".into(), Value::Array(vec![Value::Str("text".into())])),
        ("hidden_size".into(), cfg.get("hidden_size").cloned().unwrap_or(Value::Null)),
        ("intermediate_size".into(), cfg.get("intermediate_size").cloned().unwrap_or(Value::Null)),
        ("num_hidden_layers".into(), Value::Float(layers as f64)),
        ("num_attention_heads".into(), cfg.get("num_attention_heads").cloned().unwrap_or(Value::Null)),
        ("head_dim".into(), cfg.get("head_dim").cloned().unwrap_or(Value::Null)),
        ("rms_norm_eps".into(), cfg.get("rms_norm_eps").cloned().unwrap_or(Value::Float(1e-6))),
        ("attention_windows".into(), cfg.get("attention_windows").cloned().unwrap_or(Value::Null)),
        ("rope_theta".into(), cfg.get("rope_theta").cloned().unwrap_or(Value::Null)),
        ("proj_dim".into(), dec.get("proj_dim").cloned().unwrap_or(Value::Float(256.0))),
        ("tau".into(), Value::Float(tau)),
        ("bos_token_id".into(), cfg.get("bos_token_id").cloned().unwrap_or(Value::Float(0.0))),
        ("eos_token_id".into(), cfg.get("eos_token_id").cloned().unwrap_or(Value::Float(0.0))),
        ("marker_ids".into(), dec.get("marker_ids").cloned().unwrap_or(Value::Null)),
        ("max_len".into(), dec.get("max_len").cloned().unwrap_or(Value::Float(32768.0))),
        ("vocab_size".into(), Value::Float(vocab as f64)),
    ]);

    let mut w = Writer::new(opt.model.clone(), pack_cfg, tok.to_bytes());
    let mut blobs: Vec<(String, Vec<u8>)> = Vec::new();

    // Embeddings (keep q8 or f32; q8 saves ~110 MB!)
    let (sh, d) = read_f32_tensor(st_bytes, data_start, &header, "encoder.embed_tokens.weight")?;
    push_mat(&mut w, "enc.embed", sh, d, opt.q8, opt.block, &mut blobs);

    for l in 0..layers {
        let p = format!("encoder.layers.{l}");
        let (sh, d) = read_f32_tensor(st_bytes, data_start, &header, &format!("{p}.input_layernorm.weight"))?;
        push_f32(&mut w, &format!("L.{l}.ln1"), sh, d, &mut blobs);
        for (src, dst) in [
            ("self_attn.q_proj.weight", "q"),
            ("self_attn.k_proj.weight", "k"),
            ("self_attn.v_proj.weight", "v"),
            ("self_attn.o_proj.weight", "o"),
            ("mlp.gate_proj.weight", "gate"),
            ("mlp.up_proj.weight", "up"),
            ("mlp.down_proj.weight", "down"),
        ] {
            let (sh, d) = read_f32_tensor(st_bytes, data_start, &header, &format!("{p}.{src}"))?;
            push_mat(&mut w, &format!("L.{l}.{dst}"), sh, d, opt.q8, opt.block, &mut blobs);
        }
        let (sh, d) = read_f32_tensor(st_bytes, data_start, &header, &format!("{p}.post_attention_layernorm.weight"))?;
        push_f32(&mut w, &format!("L.{l}.ln2"), sh, d, &mut blobs);
    }

    let (sh, d) = read_f32_tensor(st_bytes, data_start, &header, "encoder.norm.weight")?;
    push_f32(&mut w, "enc.norm", sh, d, &mut blobs);

    // Decision readout head — keep f32 for exact logits & calibration.
    for (src, dst) in [
        ("norm.weight", "head.norm.w"),
        ("norm.bias", "head.norm.b"),
        ("w_p.weight", "head.w_p.w"),
        ("w_p.bias", "head.w_p.b"),
        ("w_q.weight", "head.w_q.w"),
        ("w_q.bias", "head.w_q.b"),
        ("w_o.weight", "head.w_o.w"),
        ("w_o.bias", "head.w_o.b"),
        ("cls_mlp.0.weight", "head.cls_mlp.0.w"),
        ("cls_mlp.0.bias", "head.cls_mlp.0.b"),
        ("cls_mlp.3.weight", "head.cls_mlp.3.w"),
        ("cls_mlp.3.bias", "head.cls_mlp.3.b"),
    ] {
        let (sh, d) = read_f32_tensor(st_bytes, data_start, &header, src)?;
        push_f32(&mut w, dst, sh, d, &mut blobs);
    }

    let (prefix, tensors, total) = w.layout();
    let mut pack_bytes = vec![0u8; total];
    pack_bytes[..prefix.len()].copy_from_slice(&prefix);

    let mut blob_idx = 0usize;
    for t in &tensors {
        let (_, q_or_f) = &blobs[blob_idx];
        blob_idx += 1;
        pack_bytes[t.offset..t.offset + q_or_f.len()].copy_from_slice(q_or_f);
        if t.scales_size > 0 {
            let (_, s_bytes) = &blobs[blob_idx];
            blob_idx += 1;
            pack_bytes[t.scales_offset..t.scales_offset + s_bytes.len()].copy_from_slice(s_bytes);
        }
    }
    Ok(pack_bytes)
}
