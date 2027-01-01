//! Crivo (`tardellirs/crivo-68m`, `crivo-150m`, etc.): ModernBERT/Ettin bidirectional encoder
//! with `[OPT]` marker readout (`LayerNorm -> Linear -> GELU -> Linear`) + learned question-type embedding.
//!
//! Sequence format (matches `crivo/model.py`):
//! `[CLS] instructions [SEP] state [SEP] [OPT] opt_1 [OPT] opt_2 ... [OPT] opt_n`

use crate::content::{Modality, Request};
use crate::convert::{quantize, validate_tokenizer_vocab};
use crate::json::Value;
use crate::kernels::{self, Rope};
use crate::math::{argmax, softmax};
use crate::pack::Writer;
use crate::store::{load_store, AlignedBuf, Store};
use crate::tokenizer::Tokenizer;
use std::any::Any;

#[derive(Clone, Debug)]
pub struct Config {
    pub hidden: usize,
    pub inter: usize,
    pub layers: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub norm_eps: f32,
    pub window: usize,
    pub is_global: Vec<bool>,
    pub global_theta: f32,
    pub local_theta: f32,
    pub cls_id: u32,
    pub sep_id: u32,
    pub opt_id: u32,
    pub max_len: usize,
}

impl Config {
    pub fn from_json(cfg: &Value) -> Result<Config, String> {
        let u = |k: &str| cfg.get(k).and_then(Value::as_usize).ok_or_else(|| format!("crivo config: missing {k}"));
        let hidden = u("hidden_size")?;
        let heads = u("num_attention_heads")?;
        let layers = u("num_hidden_layers")?;
        let lt = cfg
            .get("layer_types")
            .and_then(Value::as_array)
            .ok_or("crivo config: missing layer_types")?;
        let is_global: Vec<bool> = lt.iter().map(|v| v.as_str() == Some("full_attention")).collect();
        if is_global.len() != layers {
            return Err("crivo config: layer_types len mismatch".into());
        }
        Ok(Config {
            hidden,
            inter: u("intermediate_size")?,
            layers,
            heads,
            head_dim: hidden / heads,
            norm_eps: cfg.get("norm_eps").and_then(Value::as_f64).unwrap_or(1e-5) as f32,
            window: u("local_attention")? / 2,
            is_global,
            global_theta: cfg.get("global_rope_theta").and_then(Value::as_f64).unwrap_or(160000.0) as f32,
            local_theta: cfg.get("local_rope_theta").and_then(Value::as_f64).unwrap_or(160000.0) as f32,
            cls_id: u("cls_token_id")? as u32,
            sep_id: u("sep_token_id")? as u32,
            opt_id: u("opt_token_id")? as u32,
            max_len: cfg.get("max_len").and_then(Value::as_usize).unwrap_or(32768),
        })
    }
}

fn render(v: &Value) -> String {
    match v {
        Value::Null => String::new(),
        Value::Str(s) => s.trim().to_string(),
        other => other.to_json(),
    }
}

pub struct CrivoEngine {
    pub cfg: Config,
    pub info: Value,
    pub modalities: Vec<Modality>,
    pub tok: Tokenizer,
    store: Store,
    global_rope: Rope,
    local_rope: Rope,
    panel: Vec<f32>,
}

impl CrivoEngine {
    pub fn load(buf: AlignedBuf) -> Result<CrivoEngine, String> {
        let (store, header) = load_store(buf)?;
        let cfg = Config::from_json(header.config())?;
        let tok_bytes = &store.bytes()[header.tokenizer_offset..header.tokenizer_offset + header.tokenizer_size];
        let tok = Tokenizer::from_bytes(tok_bytes)?;
        let info = header.json.get("model").cloned().unwrap_or(Value::Null);
        let init_pos = 2048.min(cfg.max_len);
        let global_rope = Rope::new(cfg.global_theta, cfg.head_dim, init_pos);
        let local_rope = Rope::new(cfg.local_theta, cfg.head_dim, init_pos);
        Ok(CrivoEngine {
            cfg,
            info,
            modalities: vec![Modality::Text],
            tok,
            store,
            global_rope,
            local_rope,
            panel: Vec::new(),
        })
    }

    fn ensure_ropes(&mut self, len: usize) {
        let have = self.global_rope.cos.len() / self.global_rope.half;
        if len <= have {
            return;
        }
        let target = len.next_power_of_two().min(self.cfg.max_len).max(len);
        self.global_rope = Rope::new(self.cfg.global_theta, self.cfg.head_dim, target);
        self.local_rope = Rope::new(self.cfg.local_theta, self.cfg.head_dim, target);
    }

    fn forward_and_logits(&mut self, ids: &[u32], opt_pos: &[usize], qtype: usize) -> Result<Vec<f32>, String> {
        let t = ids.len();
        let d = self.cfg.hidden;
        let inter = self.cfg.inter;
        let heads = self.cfg.heads;
        let hd = self.cfg.head_dim;
        let w = heads * hd;

        self.ensure_ropes(t);

        let emb = self.store.info("enc.embed")?;
        let mut x = vec![0.0f32; t * d];
        for (r, &id) in ids.iter().enumerate() {
            self.store.row(emb, id as usize, &mut x[r * d..(r + 1) * d]);
        }
        let emb_norm = self.store.f32s(self.store.info("enc.embed_norm")?);
        let mut norm_buf = vec![0.0f32; t * d];
        kernels::layer_norm(&x, t, d, emb_norm, None, self.cfg.norm_eps, &mut norm_buf);
        x.copy_from_slice(&norm_buf);

        let mut qkv = vec![0.0f32; t * 3 * w];
        let mut ctx = vec![0.0f32; t * w];
        let mut proj = vec![0.0f32; t * d];
        let mut wi = vec![0.0f32; t * 2 * inter];
        let mut glu = vec![0.0f32; t * inter];
        let mut kbuf = Vec::new();
        let mut vbuf = Vec::new();
        let mut scores = Vec::new();

        for l in 0..self.cfg.layers {
            let attn_in = if l == 0 {
                &x
            } else {
                let ln = self.store.f32s(self.store.info(&format!("L.{l}.attn_norm"))?);
                kernels::layer_norm(&x, t, d, ln, None, self.cfg.norm_eps, &mut norm_buf);
                &norm_buf
            };
            let wqkv = self.store.mat(self.store.info(&format!("L.{l}.qkv"))?);
            let wo = self.store.mat(self.store.info(&format!("L.{l}.wo"))?);
            kernels::linear(attn_in, t, wqkv, None, &mut qkv, &mut self.panel);

            let rope = if self.cfg.is_global[l] { &self.global_rope } else { &self.local_rope };
            let stride = 3 * w;
            for r in 0..t {
                let row = &mut qkv[r * stride..(r + 1) * stride];
                for h in 0..heads {
                    rope.apply(&mut row[h * hd..(h + 1) * hd], r);
                    rope.apply(&mut row[w + h * hd..w + (h + 1) * hd], r);
                }
            }
            let win = if self.cfg.is_global[l] { None } else { Some(self.cfg.window) };
            kernels::attention(&qkv, 0, t, heads, hd, win, &mut ctx, &mut kbuf, &mut vbuf, &mut scores);
            kernels::linear(&ctx, t, wo, None, &mut proj, &mut self.panel);
            for i in 0..t * d {
                x[i] += proj[i];
            }

            let mlp_norm = self.store.f32s(self.store.info(&format!("L.{l}.mlp_norm"))?);
            kernels::layer_norm(&x, t, d, mlp_norm, None, self.cfg.norm_eps, &mut norm_buf);
            let mwi = self.store.mat(self.store.info(&format!("L.{l}.wi"))?);
            let mwo = self.store.mat(self.store.info(&format!("L.{l}.mwo"))?);
            kernels::linear(&norm_buf, t, mwi, None, &mut wi, &mut self.panel);
            kernels::geglu(&wi, t, inter, &mut glu);
            kernels::linear(&glu, t, mwo, None, &mut proj, &mut self.panel);
            for i in 0..t * d {
                x[i] += proj[i];
            }
        }

        let final_norm = self.store.f32s(self.store.info("enc.final_norm")?);
        let mut h = vec![0.0f32; t * d];
        kernels::layer_norm(&x, t, d, final_norm, None, self.cfg.norm_eps, &mut h);

        let te_info = self.store.info("head.type_emb")?;
        let mut te = vec![0.0f32; d];
        self.store.row(te_info, qtype, &mut te);

        let s0w = self.store.f32s(self.store.info("head.s0.w")?);
        let s0b = self.store.f32s(self.store.info("head.s0.b")?);
        let s1w = self.store.mat(self.store.info("head.s1.w")?);
        let s1b = self.store.f32s(self.store.info("head.s1.b")?);
        let s3w = self.store.mat(self.store.info("head.s3.w")?);
        let s3b = self.store.f32s(self.store.info("head.s3.b")?);

        let mut g = vec![0.0f32; d];
        let mut gn = vec![0.0f32; d];
        let mut hid = vec![0.0f32; d];
        let mut out1 = vec![0.0f32; 1];
        let mut logits = Vec::with_capacity(opt_pos.len());

        for &pos in opt_pos {
            let row = &h[pos * d..(pos + 1) * d];
            for i in 0..d {
                g[i] = row[i] + te[i];
            }
            kernels::layer_norm(&g, 1, d, s0w, Some(s0b), 1e-5, &mut gn);
            kernels::linear(&gn, 1, s1w, Some(s1b), &mut hid, &mut self.panel);
            for v in &mut hid {
                *v = kernels::gelu(*v);
            }
            kernels::linear(&hid, 1, s3w, Some(s3b), &mut out1, &mut self.panel);
            logits.push(out1[0]);
        }
        Ok(logits)
    }
}

impl crate::runtime::Model for CrivoEngine {
    fn arch(&self) -> &'static str {
        "crivo"
    }
    fn info(&self) -> &Value {
        &self.info
    }
    fn modalities(&self) -> &[Modality] {
        &self.modalities
    }
    fn tokenizer(&self) -> &Tokenizer {
        &self.tok
    }
    fn decide(&mut self, requests: &[Request]) -> Result<Vec<Value>, String> {
        let prepared = crate::runtime::text_requests("crivo", &self.modalities, requests, render)?;
        let mut responses = Vec::with_capacity(prepared.len());
        for (state_val, questions_val) in prepared {
            let state_text = render(&state_val);
            let state_ids = if state_text.is_empty() { Vec::new() } else { self.tok.encode(&state_text) };
            let q_entries = questions_val.as_object().ok_or("crivo: questions must be object")?;
            let mut answers = Vec::with_capacity(q_entries.len());
            let mut total_tokens = 0usize;

            for (qkey, qval) in q_entries {
                let qtype_str = qval.get("type").and_then(Value::as_str).unwrap_or("choice");
                let (qtype_id, opt_texts, keys): (usize, Vec<String>, Option<Vec<String>>) = match qtype_str {
                    "noul" => {
                        let c = qval.get("criteria");
                        let f = c.and_then(|x| x.get("false")).map(render).unwrap_or_default();
                        let t = c.and_then(|x| x.get("true")).map(render).unwrap_or_default();
                        (
                            0,
                            vec![
                                if f.is_empty() { "No.".into() } else { format!("false: {f}") },
                                if t.is_empty() { "Yes.".into() } else { format!("true: {t}") },
                            ],
                            None,
                        )
                    }
                    "choice" => {
                        let mut ks = Vec::new();
                        let mut ts = Vec::new();
                        match qval.get("criteria").ok_or("crivo: missing criteria")? {
                            Value::Object(entries) => {
                                for (k, v) in entries {
                                    let d = render(v);
                                    ts.push(if !d.is_empty() && d != *k { format!("{k}: {d}") } else { k.clone() });
                                    ks.push(k.clone());
                                }
                            }
                            Value::Array(items) => {
                                for v in items {
                                    let k = render(v);
                                    ts.push(k.clone());
                                    ks.push(k);
                                }
                            }
                            _ => return Err("crivo: criteria must be object or array".into()),
                        }
                        (1, ts, Some(ks))
                    }
                    _ => return Err(format!("crivo: unsupported question type {qtype_str:?}")),
                };

                let instr = render(qval.get("instructions").unwrap_or(&Value::Null));
                let mut ids = Vec::with_capacity(state_ids.len() + 64);
                ids.push(self.cfg.cls_id);
                if !instr.is_empty() {
                    ids.extend(self.tok.encode(&instr));
                }
                ids.push(self.cfg.sep_id);
                ids.extend_from_slice(&state_ids);
                ids.push(self.cfg.sep_id);
                let mut opt_pos = Vec::with_capacity(opt_texts.len());
                for ot in &opt_texts {
                    opt_pos.push(ids.len());
                    ids.push(self.cfg.opt_id);
                    if !ot.is_empty() {
                        ids.extend(self.tok.encode(ot));
                    }
                }
                total_tokens += ids.len();
                let logits = self.forward_and_logits(&ids, &opt_pos, qtype_id)?;
                let probs = softmax(&logits);

                if let Some(ks) = keys {
                    let best = argmax(&probs);
                    let pr_obj = Value::Object(
                        ks.iter().zip(probs.iter()).map(|(k, &p)| (k.clone(), Value::Float(p as f64))).collect(),
                    );
                    answers.push((
                        qkey.clone(),
                        Value::Object(vec![
                            ("type".into(), Value::Str("choice".into())),
                            ("choice".into(), Value::Str(ks[best].clone())),
                            ("probabilities".into(), pr_obj),
                        ]),
                    ));
                } else {
                    answers.push((
                        qkey.clone(),
                        Value::Object(vec![
                            ("type".into(), Value::Str("noul".into())),
                            ("noul".into(), Value::Float(probs[1] as f64)),
                        ]),
                    ));
                }
            }
            responses.push(Value::Object(vec![
                ("answers".into(), Value::Object(answers)),
                ("usage".into(), Value::Object(vec![("total_tokens".into(), Value::Float(total_tokens as f64))])),
            ]));
        }
        Ok(responses)
    }
    fn as_any(&mut self) -> &mut dyn Any {
        self
    }
}

pub fn convert_crivo(
    st_bytes: &[u8],
    config_json: &str,
    tokenizer_json: &str,
    q8: bool,
    block: usize,
    model_meta: Value,
) -> Result<Vec<u8>, String> {
    let hlen = u64::from_le_bytes(st_bytes[..8].try_into().unwrap()) as usize;
    let htext = std::str::from_utf8(st_bytes.get(8..8 + hlen).ok_or("bad st header")?).map_err(|_| "utf8")?;
    let header = Value::parse(htext).map_err(|e| format!("st header: {e}"))?;
    let data_start = 8 + hlen;

    let read_f32 = |name: &str| -> Result<(Vec<usize>, Vec<f32>), String> {
        let t = header.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
        let shape: Vec<usize> = t.get("shape").and_then(Value::as_array).unwrap().iter().map(|d| d.as_usize().unwrap()).collect();
        let offs = t.get("data_offsets").and_then(Value::as_array).unwrap();
        let raw = &st_bytes[data_start + offs[0].as_usize().unwrap()..data_start + offs[1].as_usize().unwrap()];
        Ok((shape, raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()))
    };

    let cfg = Value::parse(config_json).map_err(|e| format!("config.json: {e}"))?;
    let dec = cfg.get("decision").ok_or("missing decision in config.json")?;
    let tok = Tokenizer::from_hf_json(tokenizer_json)?;
    let layers = cfg.get("num_hidden_layers").and_then(Value::as_usize).unwrap();
    let vocab = cfg.get("vocab_size").and_then(Value::as_usize).unwrap();
    validate_tokenizer_vocab(tok.vocab_size(), vocab, vocab)?;

    let rp = cfg.get("rope_parameters");
    let g_theta = rp.and_then(|r| r.get("full_attention")).and_then(|r| r.get("rope_theta")).and_then(Value::as_f64).unwrap_or(160000.0);
    let l_theta = rp.and_then(|r| r.get("sliding_attention")).and_then(|r| r.get("rope_theta")).and_then(Value::as_f64).unwrap_or(160000.0);

    let pack_cfg = Value::Object(vec![
        ("arch".into(), Value::Str("crivo".into())),
        ("modalities".into(), Value::Array(vec![Value::Str("text".into())])),
        ("hidden_size".into(), cfg.get("hidden_size").cloned().unwrap()),
        ("intermediate_size".into(), cfg.get("intermediate_size").cloned().unwrap()),
        ("num_hidden_layers".into(), Value::Float(layers as f64)),
        ("num_attention_heads".into(), cfg.get("num_attention_heads").cloned().unwrap()),
        ("norm_eps".into(), cfg.get("norm_eps").cloned().unwrap_or(Value::Float(1e-5))),
        ("local_attention".into(), cfg.get("local_attention").cloned().unwrap()),
        ("layer_types".into(), cfg.get("layer_types").cloned().unwrap()),
        ("global_rope_theta".into(), Value::Float(g_theta)),
        ("local_rope_theta".into(), Value::Float(l_theta)),
        ("cls_token_id".into(), cfg.get("cls_token_id").cloned().unwrap()),
        ("sep_token_id".into(), cfg.get("sep_token_id").cloned().unwrap()),
        ("opt_token_id".into(), dec.get("opt_token_id").cloned().unwrap()),
        ("max_len".into(), Value::Float(32768.0)),
    ]);

    let mut w = Writer::new(model_meta, pack_cfg, tok.to_bytes());
    let mut blobs: Vec<Vec<u8>> = Vec::new();
    let push_f32 = |w: &mut Writer, blobs: &mut Vec<Vec<u8>>, name: &str, sh: Vec<usize>, d: Vec<f32>| {
        w.add_f32(name, &sh);
        let mut b = Vec::with_capacity(d.len() * 4);
        for v in d { b.extend_from_slice(&v.to_le_bytes()); }
        blobs.push(b);
    };
    let push_mat = |w: &mut Writer, blobs: &mut Vec<Vec<u8>>, name: &str, sh: Vec<usize>, d: Vec<f32>| {
        if q8 && sh.len() == 2 && sh[1] % block == 0 {
            let (q, sc) = quantize(&d, sh[0], sh[1], block);
            w.add_q8(name, sh[0], sh[1], block);
            blobs.push(q.into_iter().map(|v| v as u8).collect());
            let mut sb = Vec::with_capacity(sc.len() * 4);
            for s in sc { sb.extend_from_slice(&s.to_le_bytes()); }
            blobs.push(sb);
        } else {
            push_f32(w, blobs, name, sh, d);
        }
    };

    let (sh, d) = read_f32("encoder.embeddings.tok_embeddings.weight")?;
    push_mat(&mut w, &mut blobs, "enc.embed", sh, d);
    let (sh, d) = read_f32("encoder.embeddings.norm.weight")?;
    push_f32(&mut w, &mut blobs, "enc.embed_norm", sh, d);

    for l in 0..layers {
        let p = format!("encoder.layers.{l}");
        if l > 0 {
            let (sh, d) = read_f32(&format!("{p}.attn_norm.weight"))?;
            push_f32(&mut w, &mut blobs, &format!("L.{l}.attn_norm"), sh, d);
        }
        for (src, dst) in [
            ("attn.Wqkv.weight", "qkv"),
            ("attn.Wo.weight", "wo"),
            ("mlp.Wi.weight", "wi"),
            ("mlp.Wo.weight", "mwo"),
        ] {
            let (sh, d) = read_f32(&format!("{p}.{src}"))?;
            push_mat(&mut w, &mut blobs, &format!("L.{l}.{dst}"), sh, d);
        }
        let (sh, d) = read_f32(&format!("{p}.mlp_norm.weight"))?;
        push_f32(&mut w, &mut blobs, &format!("L.{l}.mlp_norm"), sh, d);
    }
    let (sh, d) = read_f32("encoder.final_norm.weight")?;
    push_f32(&mut w, &mut blobs, "enc.final_norm", sh, d);

    for (src, dst) in [
        ("type_embedding.weight", "head.type_emb"),
        ("scorer.0.weight", "head.s0.w"),
        ("scorer.0.bias", "head.s0.b"),
        ("scorer.1.weight", "head.s1.w"),
        ("scorer.1.bias", "head.s1.b"),
        ("scorer.3.weight", "head.s3.w"),
        ("scorer.3.bias", "head.s3.b"),
    ] {
        let (sh, d) = read_f32(src)?;
        push_f32(&mut w, &mut blobs, dst, sh, d);
    }

    let (prefix, tensors, total) = w.layout();
    let mut out = vec![0u8; total];
    out[..prefix.len()].copy_from_slice(&prefix);
    let mut bi = 0usize;
    for t in &tensors {
        out[t.offset..t.offset + blobs[bi].len()].copy_from_slice(&blobs[bi]);
        bi += 1;
        if t.scales_size > 0 {
            out[t.scales_offset..t.scales_offset + blobs[bi].len()].copy_from_slice(&blobs[bi]);
            bi += 1;
        }
    }
    Ok(out)
}
