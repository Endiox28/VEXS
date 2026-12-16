//! Non-blocking double/triple-buffered GPU texture readback for hardware/software encoding.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

/// A completed CPU-side RGBA8 frame read back asynchronously from the compositor's GPU texture.
#[derive(Debug)]
pub struct ReadbackFrame {
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Monotonic capture timestamp in nanoseconds relative to recording start.
    pub timestamp_ns: u64,
    /// Tightly packed `Rgba8` pixel bytes (`width * height * 4`).
    pub rgba: Vec<u8>,
}

const MAP_PENDING: u8 = 0;
const MAP_READY: u8 = 1;
const MAP_FAILED: u8 = 2;

enum SlotState {
    Idle,
    Mapping(Arc<AtomicU8>),
}

struct StagingSlot {
    buffer: wgpu::Buffer,
    width: u32,
    height: u32,
    padded_bytes_per_row: u32,
    timestamp_ns: u64,
    state: SlotState,
}

/// Asynchronous multi-slot `wgpu::Buffer` readback pool that never stalls the UI render thread.
pub struct AsyncFrameReadback {
    slots: Vec<StagingSlot>,
    recycled_buffers: Vec<Vec<u8>>,
    slot_count: usize,
}

impl AsyncFrameReadback {
    /// Creates an async readback ring with `slot_count` staging buffers (clamped to `2..=4`).
    #[must_use]
    pub fn new(slot_count: usize) -> Self {
        let count = slot_count.clamp(2, 4);
        Self {
            slots: Vec::with_capacity(count),
            recycled_buffers: Vec::with_capacity(count),
            slot_count: count,
        }
    }

    /// Returns a consumed CPU pixel buffer to the pool to reuse allocations.
    pub fn recycle(&mut self, mut buf: Vec<u8>) {
        buf.clear();
        if self.recycled_buffers.len() < self.slot_count + 2 {
            self.recycled_buffers.push(buf);
        }
    }

    /// Polls pending GPU map callbacks without blocking and returns the oldest completed frame.
    pub fn try_collect_frame(&mut self, device: &wgpu::Device) -> Option<ReadbackFrame> {
        let _ = device.poll(wgpu::PollType::Poll);

        // Find the oldest mapped slot that has finished.
        let mut ready_idx: Option<usize> = None;
        let mut oldest_ts = u64::MAX;

        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if let SlotState::Mapping(flag) = &slot.state {
                let status = flag.load(Ordering::Acquire);
                if status == MAP_FAILED {
                    slot.state = SlotState::Idle;
                } else if status == MAP_READY && slot.timestamp_ns < oldest_ts {
                    oldest_ts = slot.timestamp_ns;
                    ready_idx = Some(idx);
                }
            }
        }

        let idx = ready_idx?;
        let slot = &mut self.slots[idx];

        let tight_row_bytes = (slot.width as usize).saturating_mul(4);
        let padded_row_bytes = slot.padded_bytes_per_row as usize;
        let total_tight = tight_row_bytes.saturating_mul(slot.height as usize);

        let mut rgba = self.recycled_buffers.pop().unwrap_or_default();
        rgba.resize(total_tight, 0);

        let mapped_ok = {
            let slice = slot.buffer.slice(..);
            if let Ok(mapped) = slice.get_mapped_range() {
                if padded_row_bytes == tight_row_bytes {
                    rgba.copy_from_slice(&mapped[..total_tight]);
                } else {
                    for row in 0..slot.height as usize {
                        let src_start = row * padded_row_bytes;
                        let dst_start = row * tight_row_bytes;
                        rgba[dst_start..dst_start + tight_row_bytes]
                            .copy_from_slice(&mapped[src_start..src_start + tight_row_bytes]);
                    }
                }
                true
            } else {
                false
            }
        };
        slot.buffer.unmap();
        slot.state = SlotState::Idle;

        if !mapped_ok {
            self.recycle(rgba);
            return None;
        }

        Some(ReadbackFrame {
            width: slot.width,
            height: slot.height,
            timestamp_ns: slot.timestamp_ns,
            rgba,
        })
    }

    /// Schedules an asynchronous GPU->CPU copy of `texture` into an idle staging buffer.
    ///
    /// Returns `true` if the copy was enqueued, or `false` if all staging slots are busy
    /// (back-pressure drop without blocking the UI thread).
    pub fn schedule_copy(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        width: u32,
        height: u32,
        timestamp_ns: u64,
    ) -> bool {
        if width == 0 || height == 0 {
            return false;
        }

        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let tight_row = width.saturating_mul(4);
        let padded_row = tight_row.div_ceil(align) * align;
        let byte_size = u64::from(padded_row).saturating_mul(u64::from(height));

        // Grow pool up to `slot_count` if needed.
        if self.slots.len() < self.slot_count
            && !self
                .slots
                .iter()
                .any(|s| matches!(s.state, SlotState::Idle))
        {
            let buffer = create_staging_buffer(device, byte_size);
            self.slots.push(StagingSlot {
                buffer,
                width,
                height,
                padded_bytes_per_row: padded_row,
                timestamp_ns: 0,
                state: SlotState::Idle,
            });
        }

        let Some(slot) = self
            .slots
            .iter_mut()
            .find(|s| matches!(s.state, SlotState::Idle))
        else {
            return false;
        };

        if slot.buffer.size() < byte_size {
            slot.buffer = create_staging_buffer(device, byte_size);
        }
        slot.width = width;
        slot.height = height;
        slot.padded_bytes_per_row = padded_row;
        slot.timestamp_ns = timestamp_ns;

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("compositor_readback_encoder"),
        });

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &slot.buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );

        queue.submit(std::iter::once(encoder.finish()));

        let ready_flag = Arc::new(AtomicU8::new(MAP_PENDING));
        let cb_flag = Arc::clone(&ready_flag);
        slot.buffer
            .slice(..byte_size)
            .map_async(wgpu::MapMode::Read, move |res| {
                let code = if res.is_ok() { MAP_READY } else { MAP_FAILED };
                cb_flag.store(code, Ordering::Release);
            });
        slot.state = SlotState::Mapping(ready_flag);

        true
    }
}

fn create_staging_buffer(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("compositor_readback_staging"),
        size: size.max(256),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    })
}
