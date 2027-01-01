use std::fs;
use std::time::Instant;
use kevala::json::Value;
use kevala::pack;
use kevala::tokenizer::Tokenizer;

const ALIGN: usize = 64;
fn align_up(n: usize) -> usize {
    (n + ALIGN - 1) & !(ALIGN - 1)
}

fn repack_file(src_path: &str, dst_path: &str) -> Result<(), String> {
    let raw = fs::read(src_path).map_err(|e| e.to_string())?;
    let h = pack::parse_header(&raw)?;
    let tok_bytes = &raw[h.tokenizer_offset..h.tokenizer_offset + h.tokenizer_size];
    if !tok_bytes.starts_with(b"{") {
        println!("{src_path}: already binary tokenizer ({} B)", tok_bytes.len());
        return Ok(());
    }
    let t0 = Instant::now();
    let json_str = std::str::from_utf8(tok_bytes).map_err(|e| e.to_string())?;
    let tok = Tokenizer::from_hf_json(json_str)?;
    let json_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let bin = tok.to_bytes();
    let t1 = Instant::now();
    let tok2 = Tokenizer::from_bytes(&bin)?;
    let bin_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let test = "Question: What is the capital of France?\nAnswer:";
    let ids1 = tok.encode(test);
    let ids2 = tok2.encode(test);
    if ids1 != ids2 {
        return Err(format!("encode mismatch: {ids1:?} vs {ids2:?}"));
    }
    let dec1 = tok.decode(&ids1)?;
    let dec2 = tok2.decode(&ids2)?;
    if dec1 != dec2 {
        return Err(format!("decode mismatch: {dec1:?} vs {dec2:?}"));
    }

    println!(
        "{src_path}: json={} B ({json_ms:.1} ms) -> KVLATOK v2={} B ({bin_ms:.1} ms, {:.1}x faster, {:.1}x smaller)",
        tok_bytes.len(),
        bin.len(),
        json_ms / bin_ms.max(0.01),
        tok_bytes.len() as f64 / bin.len() as f64,
    );

    let first_off = h
        .tensors
        .iter()
        .map(|t| if t.scales_size > 0 { t.offset.min(t.scales_offset) } else { t.offset })
        .min()
        .ok_or("no tensors")?;

    let mut room = 0usize;
    let (header_bytes, tok_off, new_first_off) = loop {
        let tok_off = align_up(16 + room);
        let new_first = align_up(tok_off + bin.len());
        let delta = new_first as isize - first_off as isize;

        let mut root_entries = Vec::new();
        let orig_obj = h.json.as_object().ok_or("header not object")?;
        for (k, v) in orig_obj {
            if k == "tokenizer" {
                root_entries.push((
                    "tokenizer".into(),
                    Value::Object(vec![
                        ("offset".into(), Value::Int((tok_off as i64).to_string())),
                        ("size".into(), Value::Int((bin.len() as i64).to_string())),
                    ]),
                ));
            } else if k == "tensors" {
                let arr = v.as_array().ok_or("tensors not array")?;
                let mut new_arr = Vec::with_capacity(arr.len());
                for tv in arr {
                    let tobj = tv.as_object().ok_or("tensor not object")?;
                    let mut nobj = Vec::with_capacity(tobj.len());
                    for (tk, tval) in tobj {
                        if tk == "offset" || tk == "scales_offset" {
                            let old_o = tval.as_i64().ok_or("offset not int")?;
                            if old_o > 0 {
                                nobj.push((tk.clone(), Value::Int((old_o + delta as i64).to_string())));
                            } else {
                                nobj.push((tk.clone(), tval.clone()));
                            }
                        } else {
                            nobj.push((tk.clone(), tval.clone()));
                        }
                    }
                    new_arr.push(Value::Object(nobj));
                }
                root_entries.push(("tensors".into(), Value::Array(new_arr)));
            } else {
                root_entries.push((k.clone(), v.clone()));
            }
        }
        let s = Value::Object(root_entries).to_json();
        if s.len() <= room {
            break (s.into_bytes(), tok_off, new_first);
        }
        room = s.len() + 256;
    };

    let mut out = Vec::with_capacity(new_first_off + (raw.len() - first_off));
    out.extend_from_slice(&raw[..8]);
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.resize(tok_off, 0);
    out.extend_from_slice(&bin);
    out.resize(new_first_off, 0);
    out.extend_from_slice(&raw[first_off..]);

    let h2 = pack::parse_header(&out)?;
    if h2.tensors.len() != h.tensors.len() {
        return Err("tensor count mismatch after repack".into());
    }
    fs::write(dst_path, &out).map_err(|e| e.to_string())?;
    println!(
        "  wrote {dst_path}: {} B ({:.2} MiB, was {:.2} MiB, saved {:.2} MiB)",
        out.len(),
        out.len() as f64 / 1048576.0,
        raw.len() as f64 / 1048576.0,
        (raw.len() as i64 - out.len() as i64) as f64 / 1048576.0
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: repack_tok_v2 <in.kevala> <out.kevala>");
        std::process::exit(1);
    }
    if let Err(e) = repack_file(&args[1], &args[2]) {
        eprintln!("ERROR: {e}");
        std::process::exit(1);
    }
}
