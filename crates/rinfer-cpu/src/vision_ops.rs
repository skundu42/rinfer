use crate::allocator::{cpu_bytes, cpu_bytes_mut};
use rayon::prelude::*;
use rinfer_core::{read_f32_elem, write_f32_elem, Conv2dParams, Result, RinferError, Tensor};

/// `input [B, Cin, H, W]`, `weight [Cout, Cin/groups, KH, KW]`, `bias [Cout]` -> `out [B, Cout, OH, OW]`.
pub fn conv2d(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    params: Conv2dParams,
    out: &mut Tensor,
) -> Result<()> {
    if input.shape.rank() != 4 || weight.shape.rank() != 4 || out.shape.rank() != 4 {
        return Err(RinferError::ShapeMismatch(
            "conv2d expects 4D NCHW tensors".into(),
        ));
    }
    let b = input.shape.dim(0)?;
    let cin = input.shape.dim(1)?;
    let h = input.shape.dim(2)?;
    let w = input.shape.dim(3)?;

    let cout = weight.shape.dim(0)?;
    let cin_g = weight.shape.dim(1)?;
    let kh = weight.shape.dim(2)?;
    let kw = weight.shape.dim(3)?;

    let ob = out.shape.dim(0)?;
    let oc = out.shape.dim(1)?;
    let oh = out.shape.dim(2)?;
    let ow = out.shape.dim(3)?;

    let groups = params.groups.max(1);
    if ob != b || oc != cout || cin != cin_g * groups {
        return Err(RinferError::ShapeMismatch("conv2d channel/batch mismatch".into()));
    }
    let cout_g = cout / groups;

    let in_bytes = cpu_bytes(input)?;
    let w_bytes = cpu_bytes(weight)?;
    let bias_opt = match bias {
        Some(bt) => Some((cpu_bytes(bt)?, bt.dtype)),
        None => None,
    };
    let in_dt = input.dtype;
    let w_dt = weight.dtype;
    let out_dt = out.dtype;
    let out_bytes = cpu_bytes_mut(out)?;

    let hw_out = oh * ow;
    let ch_out_bytes = hw_out * out_dt.size_bytes();

    out_bytes
        .par_chunks_mut(ch_out_bytes)
        .enumerate()
        .for_each(|(bc, dst_plane)| {
            let bi = bi_of(bc, cout);
            let co = bc % cout;
            let grp = co / cout_g;
            let cin_start = grp * cin_g;
            let b_val = bias_opt.map_or(0.0, |(bb, bdt)| read_f32_elem(bb, co, bdt));

            for oy in 0..oh {
                for ox in 0..ow {
                    let mut sum = b_val;
                    for ci in 0..cin_g {
                        let ic = cin_start + ci;
                        for ky in 0..kh {
                            let iy = (oy * params.stride[0] + ky * params.dilation[0]) as isize
                                - params.padding[0] as isize;
                            if iy < 0 || iy >= h as isize {
                                continue;
                            }
                            let iy = iy as usize;
                            for kx in 0..kw {
                                let ix = (ox * params.stride[1] + kx * params.dilation[1]) as isize
                                    - params.padding[1] as isize;
                                if ix < 0 || ix >= w as isize {
                                    continue;
                                }
                                let ix = ix as usize;
                                let in_idx = ((bi * cin + ic) * h + iy) * w + ix;
                                let w_idx = ((co * cin_g + ci) * kh + ky) * kw + kx;
                                sum += read_f32_elem(in_bytes, in_idx, in_dt)
                                    * read_f32_elem(w_bytes, w_idx, w_dt);
                            }
                        }
                    }
                    write_f32_elem(dst_plane, oy * ow + ox, out_dt, sum);
                }
            }
        });
    Ok(())
}

#[inline]
fn bi_of(bc: usize, cout: usize) -> usize {
    bc / cout
}

pub fn upsample_nearest_2x(input: &Tensor, out: &mut Tensor) -> Result<()> {
    if input.shape.rank() != 4 || out.shape.rank() != 4 {
        return Err(RinferError::ShapeMismatch(
            "upsample_nearest_2x expects 4D NCHW".into(),
        ));
    }
    let b = input.shape.dim(0)?;
    let c = input.shape.dim(1)?;
    let h = input.shape.dim(2)?;
    let w = input.shape.dim(3)?;
    let oh = out.shape.dim(2)?;
    let ow = out.shape.dim(3)?;
    if out.shape.dim(0)? != b || out.shape.dim(1)? != c || oh != h * 2 || ow != w * 2 {
        return Err(RinferError::ShapeMismatch(
            "upsample_nearest_2x dimension mismatch".into(),
        ));
    }
    let in_bytes = cpu_bytes(input)?;
    let in_dt = input.dtype;
    let out_dt = out.dtype;
    let out_bytes = cpu_bytes_mut(out)?;
    let plane_out_bytes = oh * ow * out_dt.size_bytes();

    out_bytes
        .par_chunks_mut(plane_out_bytes)
        .enumerate()
        .for_each(|(bc, dst_plane)| {
            let in_base = bc * h * w;
            for oy in 0..oh {
                let iy = oy / 2;
                for ox in 0..ow {
                    let ix = ox / 2;
                    let v = read_f32_elem(in_bytes, in_base + iy * w + ix, in_dt);
                    write_f32_elem(dst_plane, oy * ow + ox, out_dt, v);
                }
            }
        });
    Ok(())
}
