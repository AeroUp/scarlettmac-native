//! Unordered access clears (`ClearUnorderedAccessViewUint` / `...Float`): a buffer range or a
//! texture region set to one element, on the GPU. The kernel is Metal's own compiler's work, like
//! the ambient stand-in (`ambient.rs`), and the pipeline is made once.
//!
//! A clear value whose bytes are all the same (the all-zero clear of the title's counters,
//! histograms and scene targets) is Metal's own fill, which needs no kernel. Any other value is
//! written a byte at a time by the kernel below: an element is at most 16 bytes, so the pattern
//! repeats every few bytes and no per-format kernel is needed.
//!
//! Textures are cleared through a buffer of our own: the kernel (or the fill) writes one image of
//! the value, and the blit copies it into the texture's level, slices and rectangles. That is the
//! only way to write a texture no render pass can attach (a view made for unordered access alone),
//! and it is what reaches a 3D texture's volume.

use crate::backend::ComputeBackend;
use crate::gfx::Texture;
use crate::metal::Metal;
use crate::resources::{BlitOp, ClearRect, ClearUav, ClearUavTarget};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;
use std::ptr::NonNull;

/// Compiled by Metal's own compiler at run time, like the ambient stand-in.
const SHADER: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct ClearArgs {
    // Bytes into the buffer, how many of them take the value, and the element's byte count.
    uint offset;
    uint len;
    uint n;
};

// One byte a thread: `at` counts from the start of the cleared range. `pattern` holds the
// element's bytes, `n` of them repeating.
kernel void clear_bytes(device uchar *dst [[buffer(0)]],
                        constant ClearArgs &a [[buffer(1)]],
                        constant uint4 &pattern [[buffer(2)]],
                        uint at [[thread_position_in_grid]]) {
    if (at >= a.len) return;
    uint k = at % a.n;
    uint word = pattern[k >> 2];
    dst[a.offset + at] = (uchar)((word >> ((k & 3) * 8)) & 0xff);
}
"#;

/// Bytes one dispatch clears at most (a dispatch past the host's group cap would be clamped).
const CHUNK: usize = 64 * (1 << 18);
/// Rows of a buffer-to-texture copy start this far apart: `sourceBytesPerRow`, which Metal wants
/// aligned for every pixel format.
const PITCH: usize = 256;

impl Metal {
    /// The clear kernel, made at first use; `None`'s reason if Metal refuses it.
    fn uav_pipeline(&self) -> Result<&Retained<ProtocolObject<dyn MTLComputePipelineState>>, String> {
        self.uav
            .get_or_init(|| {
                let lib = self
                    .dev
                    .newLibraryWithSource_options_error(&NSString::from_str(SHADER), None)
                    .map_err(|e| e.localizedDescription().to_string())?;
                let f = lib
                    .newFunctionWithName(&NSString::from_str("clear_bytes"))
                    .ok_or("no clear_bytes function")?;
                self.dev
                    .newComputePipelineStateWithFunction_error(&f)
                    .map_err(|e| e.localizedDescription().to_string())
            })
            .as_ref()
            .map_err(Clone::clone)
    }

    /// Encodes a clear of one unordered access view into `cb`, after whatever it has run already.
    pub(crate) fn encode_clear_uav(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        clear: &ClearUav<'_, Self>,
        set_on_queue: bool,
        order: Option<(&ProtocolObject<dyn MTLFence>, &std::cell::Cell<bool>)>,
    ) -> Result<(), String> {
        match &clear.target {
            ClearUavTarget::Buffer { dst, len } => {
                if *len == 0 || clear.size == 0 {
                    return Ok(());
                }
                // Every byte the same: Metal's own fill, which needs no kernel.
                if let Some(value) = uniform_byte(&clear.texel, clear.size) {
                    let fill = [BlitOp::Fill {
                        dst: *dst,
                        len: *len,
                        value,
                    }];
                    return self.encode_blit(cb, &fill, order);
                }
                let offset = dst.1 as usize - dst.0.base as usize;
                let e = cb.computeCommandEncoder().ok_or("no compute encoder")?;
                if let Some((f, started)) = order
                    && started.get()
                {
                    e.waitForFence(f);
                }
                if self.names(dst.0, set_on_queue) {
                    e.useResource_usage(ProtocolObject::from_ref(&*dst.0.buf), MTLResourceUsage::Write);
                }
                let pattern = self.encode_pattern(&e, &dst.0.buf, offset, *len, clear);
                if let Err(error) = pattern {
                    e.endEncoding();
                    return Err(error);
                }
                if let Some((f, started)) = order {
                    e.updateFence(f);
                    started.set(true);
                }
                e.endEncoding();
                Ok(())
            }
            ClearUavTarget::Texture {
                target,
                mip,
                images,
                dimensions,
                volume,
                rects,
            } => self.encode_clear_texture(
                cb,
                target,
                (*mip, *images, *dimensions, *volume),
                rects,
                clear,
                order,
            ),
        }
    }

    /// A texture's clear: one image of the value in a buffer of ours, copied into each of the
    /// view's slices and rectangles.
    fn encode_clear_texture(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        target: &Texture,
        (mip, images, dimensions, volume): (usize, usize, [usize; 2], bool),
        rects: &[ClearRect],
        clear: &ClearUav<'_, Self>,
        order: Option<(&ProtocolObject<dyn MTLFence>, &std::cell::Cell<bool>)>,
    ) -> Result<(), String> {
        if clear.size == 0 || images == 0 || mip >= target.tex.mipmapLevelCount() {
            return Ok(());
        }
        let regions = regions(rects, dimensions[0], dimensions[1]);
        let mut shape = (0usize, 0usize);
        for (_, size) in &regions {
            shape = (shape.0.max(size[1]), shape.1.max(size[0]));
        }
        if shape.0 == 0 || shape.1 == 0 {
            return Ok(());
        }
        // Every row starts on a whole element (the pitch is [`PITCH`], the element at most 16
        // bytes), so one image of the value is the whole buffer.
        let (rows, columns) = shape;
        let pitch = (columns * clear.size).next_multiple_of(PITCH);
        let bytes = pitch
            .checked_mul(rows)
            .ok_or("a clear region too large for one buffer")?;
        let (scratch, at) = self.host_buffer(bytes)?;
        if let Some(value) = uniform_byte(&clear.texel, clear.size) {
            let fill = [BlitOp::Fill {
                dst: (&scratch, at.cast_const()),
                len: bytes,
                value,
            }];
            self.encode_blit(cb, &fill, order)?;
        } else {
            let e = cb.computeCommandEncoder().ok_or("no compute encoder")?;
            if let Some((f, started)) = order
                && started.get()
            {
                e.waitForFence(f);
            }
            let pattern = self.encode_pattern(&e, &scratch.buf, 0, bytes, clear);
            if let Err(error) = pattern {
                e.endEncoding();
                return Err(error);
            }
            if let Some((f, started)) = order {
                e.updateFence(f);
                started.set(true);
            }
            e.endEncoding();
        }
        let source = (&scratch, at.cast_const());
        let copies: Vec<BlitOp<'_, Self>> = (0..images)
            .flat_map(|image| {
                regions.iter().map(move |&(origin, size)| BlitOp::CopyBufferToTexture {
                    src: source,
                    len: bytes,
                    row_pitch: pitch,
                    slice_pitch: pitch * rows,
                    size,
                    dst: target,
                    dst_mip: mip,
                    dst_slice: if volume { 0 } else { image },
                    dst_origin: if volume {
                        [origin[0], origin[1], image]
                    } else {
                        origin
                    },
                })
            })
            .collect();
        self.encode_blit(cb, &copies, order)
    }

    /// Writes the element `clear` holds (its bytes repeating) over `len` bytes of `buffer` from
    /// `offset`, in dispatches of at most [`CHUNK`] bytes.
    fn encode_pattern(
        &self,
        e: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        buffer: &ProtocolObject<dyn MTLBuffer>,
        offset: usize,
        len: usize,
        clear: &ClearUav<'_, Self>,
    ) -> Result<(), String> {
        let pipeline = self.uav_pipeline()?.clone();
        e.setComputePipelineState(&pipeline);
        let mut words = [0u32; 4];
        for (w, word) in words.iter_mut().enumerate() {
            for (k, byte) in clear.texel[w * 4..][..4].iter().enumerate() {
                *word |= u32::from(*byte) << (k * 8);
            }
        }
        let mut done = 0;
        while done < len {
            let left = (len - done).min(CHUNK);
            let args = [done as u32, left as u32, clear.size as u32];
            // SAFETY: `buffer` holds `offset..offset+len` (the caller resolved that range; a
            // texture's clear owns its buffer), and the argument bytes are copied before the
            // call returns.
            unsafe {
                e.setBuffer_offset_atIndex(Some(buffer), offset + done, 0);
                e.setBytes_length_atIndex(NonNull::new(args.as_ptr().cast_mut().cast()).unwrap(), 12, 1);
                e.setBytes_length_atIndex(NonNull::new(words.as_ptr().cast_mut().cast()).unwrap(), 16, 2);
            }
            e.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: left.div_ceil(64),
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 64,
                    height: 1,
                    depth: 1,
                },
            );
            done += left;
        }
        Ok(())
    }
}

/// The byte a clear repeats, when every one of the element's bytes is the same.
fn uniform_byte(texel: &[u8; 16], size: usize) -> Option<u8> {
    let first = *texel.first()?;
    (size > 0 && texel[..size.min(16)].iter().all(|&b| b == first)).then_some(first)
}

/// The rectangles of a clear in view texels, clipped to `(width, height)`, with exclusive right and
/// bottom edges: all of the view when `rects` is empty.
fn regions(rects: &[ClearRect], width: usize, height: usize) -> Vec<([usize; 3], [usize; 3])> {
    let clip = |p: i32, limit: usize| usize::try_from(p).unwrap_or_default().min(limit);
    if rects.is_empty() {
        return if width > 0 && height > 0 {
            vec![([0, 0, 0], [width, height, 1])]
        } else {
            Vec::new()
        };
    }
    rects
        .iter()
        .filter_map(|r| {
            let (left, right) = (clip(r.left, width), clip(r.right, width));
            let (top, bottom) = (clip(r.top, height), clip(r.bottom, height));
            (left < right && top < bottom).then(|| ([left, top, 0], [right - left, bottom - top, 1]))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{ClearRect, Metal, regions, uniform_byte};

    /// A clear of bytes that are all the same takes Metal's fill; one that is not does not.
    #[test]
    fn only_a_uniform_element_takes_the_fill() {
        let texel = [0u8; 16];
        assert_eq!(uniform_byte(&texel, 4), Some(0), "the all-zero clear of a counter");
        assert_eq!(uniform_byte(&[0xff; 16], 16), Some(0xff));
        let mut pattern = [0u8; 16];
        for (k, byte) in pattern.iter_mut().enumerate() {
            *byte = k as u8 % 4 + 1;
        }
        assert_eq!(uniform_byte(&pattern, 16), None, "a pattern no fill writes");
    }

    /// Empty rectangles mean the whole view; others are clipped to it and empty ones dropped.
    #[test]
    fn the_rectangles_of_a_clear_are_clipped_to_the_view() {
        assert_eq!(regions(&[], 8, 4), vec![([0, 0, 0], [8, 4, 1])]);
        assert!(regions(&[], 0, 4).is_empty());
        let rects = [
            ClearRect {
                left: -2,
                top: 1,
                right: 3,
                bottom: 2,
            },
            ClearRect {
                left: 4,
                top: 4,
                right: 9,
                bottom: 9,
            },
            ClearRect {
                left: 2,
                top: 0,
                right: 2,
                bottom: 3,
            },
        ];
        assert_eq!(
            regions(&rects, 8, 4),
            vec![([0, 1, 0], [3, 1, 1])],
            "the second and third are outside the view"
        );
    }

    /// Metal's compiler takes the clear kernel and the host takes the pipeline.
    #[test]
    fn the_clear_kernel_builds() {
        let Ok(metal) = Metal::new() else { return };
        metal.uav_pipeline().expect("the clear pipeline");
    }
}
