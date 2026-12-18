use crate::MlError;

/// Rewrite a YuNet ONNX model's static `input` (`[1, 3, H, W]`) and stride-based `output`
/// (`cls_*`, `obj_*`, `bbox_*`, `kps_*`) tensor shapes in-memory to `(pad_w, pad_h)`,
/// stripping intermediate `value_info` entries (field 13) so ONNX Runtime re-infers them cleanly.
///
/// Both `pad_w` and `pad_h` must be multiples of 32 and >= 32.
pub fn patch_yunet_input_shape(
    model_bytes: &[u8],
    pad_w: u32,
    pad_h: u32,
) -> Result<Vec<u8>, MlError> {
    if pad_w < 32 || pad_h < 32 || !pad_w.is_multiple_of(32) || !pad_h.is_multiple_of(32) {
        return Err(MlError::Runtime(format!(
            "YuNet dimensions must be multiples of 32 and >= 32, got {pad_w}x{pad_h}"
        )));
    }

    let mut out = Vec::with_capacity(model_bytes.len());
    let mut pos = 0;
    let mut found_graph = false;

    while pos < model_bytes.len() {
        let field_start = pos;
        let (tag, after_tag) = read_varint(model_bytes, pos)?;
        let field_num = tag >> 3;
        let wire_type = tag & 7;
        pos = after_tag;

        if field_num == 7 && wire_type == 2 {
            let (len, data_start) = read_varint(model_bytes, pos)?;
            let data_end = checked_end(data_start, len, model_bytes.len())?;
            let patched_graph = patch_graph_proto(&model_bytes[data_start..data_end], pad_w, pad_h)?;
            write_bytes_field(&mut out, 7, &patched_graph);
            pos = data_end;
            found_graph = true;
        } else {
            let field_end = skip_field_value(model_bytes, pos, wire_type)?;
            out.extend_from_slice(&model_bytes[field_start..field_end]);
            pos = field_end;
        }
    }

    if !found_graph {
        return Err(MlError::Runtime(
            "ONNX ModelProto missing graph field (7)".to_owned(),
        ));
    }

    Ok(out)
}

fn patch_graph_proto(graph: &[u8], pad_w: u32, pad_h: u32) -> Result<Vec<u8>, MlError> {
    let mut out = Vec::with_capacity(graph.len());
    let mut pos = 0;
    let mut patched_input = false;

    while pos < graph.len() {
        let field_start = pos;
        let (tag, after_tag) = read_varint(graph, pos)?;
        let field_num = tag >> 3;
        let wire_type = tag & 7;
        pos = after_tag;

        match (field_num, wire_type) {
            // GraphProto.input = 11 (ValueInfoProto)
            (11, 2) => {
                let (len, data_start) = read_varint(graph, pos)?;
                let data_end = checked_end(data_start, len, graph.len())?;
                let vi = &graph[data_start..data_end];
                if value_info_name(vi)? == Some("input") {
                    let dims = [1u64, 3, pad_h as u64, pad_w as u64];
                    let patched = patch_value_info_dims(vi, &dims)?;
                    write_bytes_field(&mut out, 11, &patched);
                    patched_input = true;
                } else {
                    out.extend_from_slice(&graph[field_start..data_end]);
                }
                pos = data_end;
            }
            // GraphProto.output = 12 (ValueInfoProto)
            (12, 2) => {
                let (len, data_start) = read_varint(graph, pos)?;
                let data_end = checked_end(data_start, len, graph.len())?;
                let vi = &graph[data_start..data_end];
                if let Some(name) = value_info_name(vi)? {
                    if let Some(stride) = stride_from_output_name(name) {
                        let cells = ((pad_w / stride) as u64) * ((pad_h / stride) as u64);
                        let patched = patch_value_info_dim_at(vi, 1, cells)?;
                        write_bytes_field(&mut out, 12, &patched);
                        pos = data_end;
                        continue;
                    }
                }
                out.extend_from_slice(&graph[field_start..data_end]);
                pos = data_end;
            }
            // GraphProto.value_info = 13: drop stale intermediate shapes so ORT re-infers them.
            (13, 2) => {
                let (len, data_start) = read_varint(graph, pos)?;
                pos = checked_end(data_start, len, graph.len())?;
            }
            _ => {
                let field_end = skip_field_value(graph, pos, wire_type)?;
                out.extend_from_slice(&graph[field_start..field_end]);
                pos = field_end;
            }
        }
    }

    if !patched_input {
        return Err(MlError::Runtime(
            "ONNX GraphProto missing 'input' ValueInfoProto".to_owned(),
        ));
    }

    Ok(out)
}

fn stride_from_output_name(name: &str) -> Option<u32> {
    if name.ends_with("_8") {
        Some(8)
    } else if name.ends_with("_16") {
        Some(16)
    } else if name.ends_with("_32") {
        Some(32)
    } else {
        None
    }
}

fn value_info_name(vi: &[u8]) -> Result<Option<&str>, MlError> {
    let mut pos = 0;
    while pos < vi.len() {
        let (tag, after_tag) = read_varint(vi, pos)?;
        let field_num = tag >> 3;
        let wire_type = tag & 7;
        pos = after_tag;

        if field_num == 1 && wire_type == 2 {
            let (len, data_start) = read_varint(vi, pos)?;
            let data_end = checked_end(data_start, len, vi.len())?;
            return Ok(std::str::from_utf8(&vi[data_start..data_end]).ok());
        }
        pos = skip_field_value(vi, pos, wire_type)?;
    }
    Ok(None)
}

fn patch_value_info_dims(vi: &[u8], new_dims: &[u64]) -> Result<Vec<u8>, MlError> {
    rewrite_value_info_shape(vi, |shape| {
        let _ = shape;
        let mut out = Vec::new();
        for &d in new_dims {
            let mut dim_msg = Vec::new();
            write_varint_field(&mut dim_msg, 1, d);
            write_bytes_field(&mut out, 1, &dim_msg);
        }
        Ok(out)
    })
}

fn patch_value_info_dim_at(vi: &[u8], target_idx: usize, new_val: u64) -> Result<Vec<u8>, MlError> {
    rewrite_value_info_shape(vi, |shape| {
        let mut out = Vec::with_capacity(shape.len());
        let mut pos = 0;
        let mut dim_idx = 0usize;
        while pos < shape.len() {
            let field_start = pos;
            let (tag, after_tag) = read_varint(shape, pos)?;
            let field_num = tag >> 3;
            let wire_type = tag & 7;
            pos = after_tag;

            if field_num == 1 && wire_type == 2 {
                let (len, data_start) = read_varint(shape, pos)?;
                let data_end = checked_end(data_start, len, shape.len())?;
                if dim_idx == target_idx {
                    let mut dim_msg = Vec::new();
                    write_varint_field(&mut dim_msg, 1, new_val);
                    write_bytes_field(&mut out, 1, &dim_msg);
                } else {
                    out.extend_from_slice(&shape[field_start..data_end]);
                }
                dim_idx += 1;
                pos = data_end;
            } else {
                let field_end = skip_field_value(shape, pos, wire_type)?;
                out.extend_from_slice(&shape[field_start..field_end]);
                pos = field_end;
            }
        }
        Ok(out)
    })
}

fn rewrite_value_info_shape(
    vi: &[u8],
    rewrite_shape: impl FnOnce(&[u8]) -> Result<Vec<u8>, MlError>,
) -> Result<Vec<u8>, MlError> {
    let mut rewrite_shape = Some(rewrite_shape);
    let mut out = Vec::with_capacity(vi.len());
    let mut pos = 0;

    while pos < vi.len() {
        let field_start = pos;
        let (tag, after_tag) = read_varint(vi, pos)?;
        let field_num = tag >> 3;
        let wire_type = tag & 7;
        pos = after_tag;

        if field_num == 2 && wire_type == 2 {
            let (len, data_start) = read_varint(vi, pos)?;
            let data_end = checked_end(data_start, len, vi.len())?;
            let f = rewrite_shape
                .take()
                .ok_or_else(|| MlError::Runtime("duplicate TypeProto in ValueInfo".to_owned()))?;
            let patched_type = rewrite_type_proto(&vi[data_start..data_end], f)?;
            write_bytes_field(&mut out, 2, &patched_type);
            pos = data_end;
        } else {
            let field_end = skip_field_value(vi, pos, wire_type)?;
            out.extend_from_slice(&vi[field_start..field_end]);
            pos = field_end;
        }
    }

    Ok(out)
}

fn rewrite_type_proto(
    tp: &[u8],
    rewrite_shape: impl FnOnce(&[u8]) -> Result<Vec<u8>, MlError>,
) -> Result<Vec<u8>, MlError> {
    let mut rewrite_shape = Some(rewrite_shape);
    let mut out = Vec::with_capacity(tp.len());
    let mut pos = 0;

    while pos < tp.len() {
        let field_start = pos;
        let (tag, after_tag) = read_varint(tp, pos)?;
        let field_num = tag >> 3;
        let wire_type = tag & 7;
        pos = after_tag;

        // TypeProto.tensor_type = 1
        if field_num == 1 && wire_type == 2 {
            let (len, data_start) = read_varint(tp, pos)?;
            let data_end = checked_end(data_start, len, tp.len())?;
            let f = rewrite_shape
                .take()
                .ok_or_else(|| MlError::Runtime("duplicate Tensor in TypeProto".to_owned()))?;
            let patched_tensor = rewrite_tensor_type(&tp[data_start..data_end], f)?;
            write_bytes_field(&mut out, 1, &patched_tensor);
            pos = data_end;
        } else {
            let field_end = skip_field_value(tp, pos, wire_type)?;
            out.extend_from_slice(&tp[field_start..field_end]);
            pos = field_end;
        }
    }

    Ok(out)
}

fn rewrite_tensor_type(
    tt: &[u8],
    rewrite_shape: impl FnOnce(&[u8]) -> Result<Vec<u8>, MlError>,
) -> Result<Vec<u8>, MlError> {
    let mut rewrite_shape = Some(rewrite_shape);
    let mut out = Vec::with_capacity(tt.len());
    let mut pos = 0;

    while pos < tt.len() {
        let field_start = pos;
        let (tag, after_tag) = read_varint(tt, pos)?;
        let field_num = tag >> 3;
        let wire_type = tag & 7;
        pos = after_tag;

        // TypeProto.Tensor.shape = 2
        if field_num == 2 && wire_type == 2 {
            let (len, data_start) = read_varint(tt, pos)?;
            let data_end = checked_end(data_start, len, tt.len())?;
            let f = rewrite_shape.take().ok_or_else(|| {
                MlError::Runtime("duplicate TensorShapeProto in Tensor".to_owned())
            })?;
            let patched_shape = f(&tt[data_start..data_end])?;
            write_bytes_field(&mut out, 2, &patched_shape);
            pos = data_end;
        } else {
            let field_end = skip_field_value(tt, pos, wire_type)?;
            out.extend_from_slice(&tt[field_start..field_end]);
            pos = field_end;
        }
    }

    Ok(out)
}

fn checked_end(start: usize, len: u64, limit: usize) -> Result<usize, MlError> {
    let len_usize = usize::try_from(len)
        .map_err(|_| MlError::Runtime("ONNX protobuf length overflow".to_owned()))?;
    let end = start
        .checked_add(len_usize)
        .ok_or_else(|| MlError::Runtime("ONNX protobuf offset overflow".to_owned()))?;
    if end > limit {
        return Err(MlError::Runtime(
            "ONNX protobuf truncated field".to_owned(),
        ));
    }
    Ok(end)
}

fn read_varint(buf: &[u8], mut pos: usize) -> Result<(u64, usize), MlError> {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        let &b = buf
            .get(pos)
            .ok_or_else(|| MlError::Runtime("ONNX protobuf unexpected EOF".to_owned()))?;
        pos += 1;
        val |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            return Ok((val, pos));
        }
        shift += 7;
        if shift >= 64 {
            return Err(MlError::Runtime("ONNX protobuf varint too long".to_owned()));
        }
    }
}

fn skip_field_value(buf: &[u8], pos: usize, wire_type: u64) -> Result<usize, MlError> {
    match wire_type {
        0 => Ok(read_varint(buf, pos)?.1),
        1 => checked_end(pos, 8, buf.len()),
        2 => {
            let (len, data_start) = read_varint(buf, pos)?;
            checked_end(data_start, len, buf.len())
        }
        5 => checked_end(pos, 4, buf.len()),
        other => Err(MlError::Runtime(format!(
            "unsupported ONNX protobuf wire type {other}"
        ))),
    }
}

fn write_varint(out: &mut Vec<u8>, mut val: u64) {
    loop {
        let mut byte = (val & 0x7f) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

fn write_varint_field(out: &mut Vec<u8>, field_num: u64, val: u64) {
    write_varint(out, field_num << 3);
    write_varint(out, val);
}

fn write_bytes_field(out: &mut Vec<u8>, field_num: u64, payload: &[u8]) {
    write_varint(out, (field_num << 3) | 2);
    write_varint(out, payload.len() as u64);
    out.extend_from_slice(payload);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_value_info(name: &str, elem_type: u64, dims: &[u64]) -> Vec<u8> {
        let mut shape = Vec::new();
        for &d in dims {
            let mut dim = Vec::new();
            write_varint_field(&mut dim, 1, d);
            write_bytes_field(&mut shape, 1, &dim);
        }
        let mut tensor_type = Vec::new();
        write_varint_field(&mut tensor_type, 1, elem_type);
        write_bytes_field(&mut tensor_type, 2, &shape);

        let mut type_proto = Vec::new();
        write_bytes_field(&mut type_proto, 1, &tensor_type);

        let mut vi = Vec::new();
        write_bytes_field(&mut vi, 1, name.as_bytes());
        write_bytes_field(&mut vi, 2, &type_proto);
        vi
    }

    fn read_dims_from_model(model: &[u8]) -> (Vec<(String, Vec<u64>)>, Vec<(String, Vec<u64>)>, usize) {
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        let mut value_infos = 0usize;

        let mut pos = 0;
        while pos < model.len() {
            let (tag, after_tag) = read_varint(model, pos).unwrap();
            let fn_num = tag >> 3;
            let wt = tag & 7;
            pos = after_tag;
            if fn_num == 7 && wt == 2 {
                let (len, start) = read_varint(model, pos).unwrap();
                let g = &model[start..start + len as usize];
                let mut gpos = 0;
                while gpos < g.len() {
                    let (gtag, gafter) = read_varint(g, gpos).unwrap();
                    let gfn = gtag >> 3;
                    let gwt = gtag & 7;
                    gpos = gafter;
                    if (gfn == 11 || gfn == 12 || gfn == 13) && gwt == 2 {
                        let (vlen, vstart) = read_varint(g, gpos).unwrap();
                        let vi = &g[vstart..vstart + vlen as usize];
                        if gfn == 13 {
                            value_infos += 1;
                        } else {
                            let name = value_info_name(vi).unwrap().unwrap().to_owned();
                            let dims = extract_dims(vi);
                            if gfn == 11 {
                                inputs.push((name, dims));
                            } else {
                                outputs.push((name, dims));
                            }
                        }
                        gpos = vstart + vlen as usize;
                    } else {
                        gpos = skip_field_value(g, gpos, gwt).unwrap();
                    }
                }
                pos = start + len as usize;
            } else {
                pos = skip_field_value(model, pos, wt).unwrap();
            }
        }
        (inputs, outputs, value_infos)
    }

    fn extract_dims(vi: &[u8]) -> Vec<u64> {
        let mut dims = Vec::new();
        let mut pos = 0;
        while pos < vi.len() {
            let (tag, after) = read_varint(vi, pos).unwrap();
            if (tag >> 3) == 2 && (tag & 7) == 2 {
                let (l, s) = read_varint(vi, after).unwrap();
                let tp = &vi[s..s + l as usize];
                let mut p2 = 0;
                while p2 < tp.len() {
                    let (t2, a2) = read_varint(tp, p2).unwrap();
                    if (t2 >> 3) == 1 && (t2 & 7) == 2 {
                        let (l2, s2) = read_varint(tp, a2).unwrap();
                        let tt = &tp[s2..s2 + l2 as usize];
                        let mut p3 = 0;
                        while p3 < tt.len() {
                            let (t3, a3) = read_varint(tt, p3).unwrap();
                            if (t3 >> 3) == 2 && (t3 & 7) == 2 {
                                let (l3, s3) = read_varint(tt, a3).unwrap();
                                let sh = &tt[s3..s3 + l3 as usize];
                                let mut p4 = 0;
                                while p4 < sh.len() {
                                    let (t4, a4) = read_varint(sh, p4).unwrap();
                                    if (t4 >> 3) == 1 && (t4 & 7) == 2 {
                                        let (l4, s4) = read_varint(sh, a4).unwrap();
                                        let d = &sh[s4..s4 + l4 as usize];
                                        let (dt, da) = read_varint(d, 0).unwrap();
                                        assert_eq!(dt, 1 << 3);
                                        let (dv, _) = read_varint(d, da).unwrap();
                                        dims.push(dv);
                                        p4 = s4 + l4 as usize;
                                    } else {
                                        p4 = skip_field_value(sh, a4, t4 & 7).unwrap();
                                    }
                                }
                                p3 = s3 + l3 as usize;
                            } else {
                                p3 = skip_field_value(tt, a3, t3 & 7).unwrap();
                            }
                        }
                        p2 = s2 + l2 as usize;
                    } else {
                        p2 = skip_field_value(tp, a2, t2 & 7).unwrap();
                    }
                }
                pos = s + l as usize;
            } else {
                pos = skip_field_value(vi, after, tag & 7).unwrap();
            }
        }
        dims
    }

    #[test]
    fn patch_synthetic_yunet_model_updates_shapes_and_drops_value_info() {
        let mut graph = Vec::new();
        write_bytes_field(&mut graph, 2, b"test_yunet");
        write_bytes_field(&mut graph, 11, &encode_value_info("input", 1, &[1, 3, 640, 640]));
        write_bytes_field(&mut graph, 12, &encode_value_info("cls_8", 1, &[1, 6400, 1]));
        write_bytes_field(&mut graph, 12, &encode_value_info("bbox_16", 1, &[1, 1600, 4]));
        write_bytes_field(&mut graph, 12, &encode_value_info("kps_32", 1, &[1, 400, 10]));
        write_bytes_field(&mut graph, 13, &encode_value_info("mid_tensor", 1, &[1, 16, 80, 80]));

        let mut model = Vec::new();
        write_varint_field(&mut model, 1, 8);
        write_bytes_field(&mut model, 7, &graph);

        let patched = patch_yunet_input_shape(&model, 480, 288).unwrap();
        let (inputs, outputs, vis) = read_dims_from_model(&patched);

        assert_eq!(vis, 0);
        assert_eq!(inputs, vec![("input".to_owned(), vec![1, 3, 288, 480])]);
        assert_eq!(
            outputs,
            vec![
                ("cls_8".to_owned(), vec![1, 60 * 36, 1]),
                ("bbox_16".to_owned(), vec![1, 30 * 18, 4]),
                ("kps_32".to_owned(), vec![1, 15 * 9, 10]),
            ]
        );
    }

    #[test]
    fn rejects_non_multiple_of_32_dimensions() {
        assert!(patch_yunet_input_shape(&[], 480, 270).is_err());
        assert!(patch_yunet_input_shape(&[], 16, 32).is_err());
    }

    #[test]
    fn patches_real_yunet_if_present_on_disk() {
        for rel in [
            "../../models/face_detection_yunet_2023mar.onnx",
            "../../models/face_detection_yunet_2023mar_int8.onnx",
        ] {
            let path = std::path::Path::new(rel);
            if !path.is_file() {
                continue;
            }
            let bytes = std::fs::read(path).unwrap();
            let p1 = patch_yunet_input_shape(&bytes, 320, 192).unwrap();
            let (in1, out1, vi1) = read_dims_from_model(&p1);
            assert_eq!(vi1, 0);
            assert_eq!(in1, vec![("input".to_owned(), vec![1, 3, 192, 320])]);
            assert!(out1.iter().any(|(n, d)| n == "cls_8" && d == &[1, 40 * 24, 1]));
            assert!(out1.iter().any(|(n, d)| n == "bbox_16" && d == &[1, 20 * 12, 4]));
            assert!(out1.iter().any(|(n, d)| n == "kps_32" && d == &[1, 10 * 6, 10]));

            let p2 = patch_yunet_input_shape(&bytes, 480, 288).unwrap();
            let (in2, out2, vi2) = read_dims_from_model(&p2);
            assert_eq!(vi2, 0);
            assert_eq!(in2, vec![("input".to_owned(), vec![1, 3, 288, 480])]);
            assert!(out2.iter().any(|(n, d)| n == "cls_8" && d == &[1, 60 * 36, 1]));
        }
    }
}
