//! Non-blocking ring-buffered GPU texture readback with GPU-side RGBA -> NV12 / YUV420P conversion.

use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use bytemuck::{Pod, Zeroable};

/// Pixel format delivered by [`AsyncFrameReadback`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadbackPixelFormat {
    /// Tightly packed `Rgba8` (`width * height * 4` bytes).
    Rgba8,
    /// Planar YUV 4:2:0 converted directly in WGSL on the GPU.
    Yuv420p,
    /// Semi-planar NV12 (`Y` + interleaved `UV`) converted directly in WGSL on the GPU.
    Nv12,
}

/// Byte offsets within GPU-converted YUV readback buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct YuvBufferLayout {
    /// Even width used for 4:2:0 chroma subsampling.
    pub width: u32,
    /// Even height used for 4:2:0 chroma subsampling.
    pub height: u32,
    /// Total 4-byte-aligned buffer byte size.
    pub total_bytes: usize,
    /// Starting byte offset of the `U` (YUV420P) or interleaved `UV` (NV12) plane.
    pub chroma_offset: usize,
    /// Starting byte offset of the `V` plane (only used for `Yuv420p`).
    pub v_offset: usize,
    /// Total 32-bit storage words written by `yuv.wgsl`.
    pub total_words: u32,
}

/// Computes the exact planar byte offsets produced by `yuv.wgsl`.
#[must_use]
pub const fn yuv_buffer_layout(
    width: u32,
    height: u32,
    format: ReadbackPixelFormat,
) -> YuvBufferLayout {
    let w = (width & !1) as usize;
    let h = (height & !1) as usize;
    let y_bytes = w.saturating_mul(h);
    let y_words = y_bytes.div_ceil(4);
    let chroma_quads = (w / 2).saturating_mul(h / 2);

    match format {
        ReadbackPixelFormat::Nv12 => {
            let uv_bytes = chroma_quads.saturating_mul(2);
            let uv_words = uv_bytes.div_ceil(4);
            let total_words = y_words.saturating_add(uv_words);
            YuvBufferLayout {
                width: w as u32,
                height: h as u32,
                total_bytes: total_words.saturating_mul(4),
                chroma_offset: y_words.saturating_mul(4),
                v_offset: 0,
                total_words: total_words as u32,
            }
        }
        ReadbackPixelFormat::Yuv420p | ReadbackPixelFormat::Rgba8 => {
            let plane_words = chroma_quads.div_ceil(4);
            let total_words = y_words.saturating_add(plane_words.saturating_mul(2));
            let chroma_offset = y_words.saturating_mul(4);
            let v_offset = chroma_offset.saturating_add(plane_words.saturating_mul(4));
            YuvBufferLayout {
                width: w as u32,
                height: h as u32,
                total_bytes: total_words.saturating_mul(4),
                chroma_offset,
                v_offset,
                total_words: total_words as u32,
            }
        }
    }
}

/// A completed CPU-side frame read back asynchronously from the GPU compositor.
#[derive(Debug)]
pub struct ReadbackFrame {
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Monotonic capture timestamp in nanoseconds relative to recording start.
    pub timestamp_ns: u64,
    /// Pixel memory layout (`Rgba8`, `Yuv420p`, or `Nv12`).
    pub format: ReadbackPixelFormat,
    /// Tightly packed frame payload ready for the encoder thread.
    pub data: Vec<u8>,
}

/// Telemetry reported by [`AsyncFrameReadback`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReadbackStats {
    /// Configured ring capacity (`2..=4`).
    pub slot_count: usize,
    /// Staging buffers currently awaiting GPU completion / mapping.
    pub in_flight_slots: usize,
    /// Frames skipped because all staging buffers were still in flight.
    pub dropped_backpressure: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct YuvConvertUniforms {
    width: u32,
    height: u32,
    mode: u32,
    _pad: u32,
}

struct GpuYuvConverter {
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    uniform_buffer: wgpu::Buffer,
    storage_buffer: wgpu::Buffer,
    storage_bytes: u64,
}

impl GpuYuvConverter {
    fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vexs_yuv_compute_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("yuv.wgsl").into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vexs_yuv_compute_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<YuvConvertUniforms>() as u64,
                        ),
                    },
                    count: None,
                },
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vexs_yuv_compute_layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("vexs_yuv_compute_pipeline"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("cs_rgba_to_yuv"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vexs_yuv_uniforms"),
            size: std::mem::size_of::<YuvConvertUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Pre-allocate storage sized cleanly for 1080p NV12/YUV420P (~3.11 MB), auto-growing for 4K.
        let initial_bytes = 1920_u64 * 1080 * 3 / 2;
        let storage_buffer = create_yuv_storage_buffer(device, initial_bytes);

        Self {
            pipeline,
            bgl,
            uniform_buffer,
            storage_buffer,
            storage_bytes: initial_bytes,
        }
    }

    fn ensure_storage(&mut self, device: &wgpu::Device, required_bytes: u64) {
        if self.storage_bytes < required_bytes {
            self.storage_buffer = create_yuv_storage_buffer(device, required_bytes);
            self.storage_bytes = required_bytes;
        }
    }
}

fn create_yuv_storage_buffer(device: &wgpu::Device, byte_size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("vexs_yuv_storage_buffer"),
        size: byte_size.max(256),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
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
    tight_byte_len: usize,
    format: ReadbackPixelFormat,
    timestamp_ns: u64,
    state: SlotState,
}

/// Asynchronous rotating `wgpu::Buffer` readback pool (`MAP_READ | COPY_DST`) that never blocks rendering.
pub struct AsyncFrameReadback {
    slots: Vec<StagingSlot>,
    recycled_buffers: Vec<Vec<u8>>,
    slot_count: usize,
    next_slot: usize,
    dropped_backpressure: u64,
    yuv_converter: Option<GpuYuvConverter>,
}

impl AsyncFrameReadback {
    /// Creates an async readback ring with `slot_count` staging buffers (clamped to `2..=4`).
    #[must_use]
    pub fn new(slot_count: usize) -> Self {
        let count = slot_count.clamp(2, 4);
        Self {
            slots: Vec::with_capacity(count),
            recycled_buffers: Vec::with_capacity(count + 2),
            slot_count: count,
            next_slot: 0,
            dropped_backpressure: 0,
            yuv_converter: None,
        }
    }

    /// Creates an async readback ring with pre-initialized GPU WGSL YUV compute shaders
    /// (`RGBA8 -> NV12 / YUV420P`) and pre-allocated staging buffers.
    #[must_use]
    pub fn new_with_gpu(device: &wgpu::Device, slot_count: usize) -> Self {
        let mut rb = Self::new(slot_count);
        rb.yuv_converter = Some(GpuYuvConverter::new(device));
        rb
    }

    /// Pre-allocates all `slot_count` staging buffers for `width × height` in `format`.
    pub fn preallocate(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        format: ReadbackPixelFormat,
    ) {
        if width < 2 || height < 2 {
            return;
        }
        let byte_size = match format {
            ReadbackPixelFormat::Rgba8 => {
                let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
                let padded_row = width.saturating_mul(4).div_ceil(align) * align;
                u64::from(padded_row).saturating_mul(u64::from(height))
            }
            ReadbackPixelFormat::Yuv420p | ReadbackPixelFormat::Nv12 => {
                yuv_buffer_layout(width, height, format).total_bytes as u64
            }
        };
        while self.slots.len() < self.slot_count {
            self.slots.push(StagingSlot {
                buffer: create_staging_buffer(device, byte_size),
                width,
                height,
                padded_bytes_per_row: width.saturating_mul(4),
                tight_byte_len: byte_size as usize,
                format,
                timestamp_ns: 0,
                state: SlotState::Idle,
            });
        }
    }

    /// Returns a consumed CPU pixel buffer to the pool, preserving length/capacity to avoid `memset(0)`.
    pub fn recycle(&mut self, buf: Vec<u8>) {
        if buf.capacity() == 0 {
            return;
        }
        if self.recycled_buffers.len() < self.slot_count + 4 {
            self.recycled_buffers.push(buf);
        }
    }

    /// Returns current ring-buffer slot utilization and back-pressure drop telemetry.
    #[must_use]
    pub fn stats(&self) -> ReadbackStats {
        let in_flight_slots = self
            .slots
            .iter()
            .filter(|s| matches!(s.state, SlotState::Mapping(_)))
            .count();
        ReadbackStats {
            slot_count: self.slot_count,
            in_flight_slots,
            dropped_backpressure: self.dropped_backpressure,
        }
    }

    /// Polls pending GPU map callbacks without blocking and returns the oldest completed frame.
    pub fn try_collect_frame(&mut self, device: &wgpu::Device) -> Option<ReadbackFrame> {
        let _ = device.poll(wgpu::PollType::Poll);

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

        let mut data = self.recycled_buffers.pop().unwrap_or_default();
        if data.len() != slot.tight_byte_len {
            data.resize(slot.tight_byte_len, 0);
        }

        let mapped_ok = {
            let slice = slot.buffer.slice(..);
            if let Ok(mapped) = slice.get_mapped_range() {
                match slot.format {
                    ReadbackPixelFormat::Yuv420p | ReadbackPixelFormat::Nv12 => {
                        let copy_len = slot.tight_byte_len.min(mapped.len());
                        data[..copy_len].copy_from_slice(&mapped[..copy_len]);
                    }
                    ReadbackPixelFormat::Rgba8 => {
                        let tight_row_bytes = (slot.width as usize).saturating_mul(4);
                        let padded_row_bytes = slot.padded_bytes_per_row as usize;
                        if padded_row_bytes == tight_row_bytes {
                            data.copy_from_slice(&mapped[..slot.tight_byte_len]);
                        } else {
                            for row in 0..slot.height as usize {
                                let src_start = row * padded_row_bytes;
                                let dst_start = row * tight_row_bytes;
                                data[dst_start..dst_start + tight_row_bytes].copy_from_slice(
                                    &mapped[src_start..src_start + tight_row_bytes],
                                );
                            }
                        }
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
            self.recycle(data);
            return None;
        }

        Some(ReadbackFrame {
            width: slot.width,
            height: slot.height,
            timestamp_ns: slot.timestamp_ns,
            format: slot.format,
            data,
        })
    }

    /// Schedules a non-blocking RGBA8 GPU->CPU texture copy into the next idle ring slot.
    pub fn schedule_copy(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        width: u32,
        height: u32,
        timestamp_ns: u64,
    ) -> bool {
        self.schedule_copy_with_format(
            device,
            queue,
            texture,
            None,
            width,
            height,
            timestamp_ns,
            ReadbackPixelFormat::Rgba8,
        )
    }

    /// Schedules an asynchronous GPU->CPU copy, optionally converting `Rgba8 -> Nv12 / Yuv420p`
    /// in a WGSL compute pass before copying into the next rotating `MAP_READ` staging buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn schedule_copy_with_format(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        texture_view: Option<&wgpu::TextureView>,
        width: u32,
        height: u32,
        timestamp_ns: u64,
        requested_format: ReadbackPixelFormat,
    ) -> bool {
        if width < 2 || height < 2 {
            return false;
        }

        let effective_format = match requested_format {
            ReadbackPixelFormat::Yuv420p | ReadbackPixelFormat::Nv12
                if self.yuv_converter.is_some() && texture_view.is_some() =>
            {
                requested_format
            }
            _ => ReadbackPixelFormat::Rgba8,
        };

        let (padded_row, tight_byte_len, staging_byte_size) = match effective_format {
            ReadbackPixelFormat::Rgba8 => {
                let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
                let tight_row = width.saturating_mul(4);
                let padded_row = tight_row.div_ceil(align) * align;
                let byte_size = u64::from(padded_row).saturating_mul(u64::from(height));
                (
                    padded_row,
                    (tight_row as usize).saturating_mul(height as usize),
                    byte_size,
                )
            }
            ReadbackPixelFormat::Yuv420p | ReadbackPixelFormat::Nv12 => {
                let layout = yuv_buffer_layout(width, height, effective_format);
                (layout.width, layout.total_bytes, layout.total_bytes as u64)
            }
        };

        // Ensure ring grows smoothly up to `slot_count` before dropping.
        if self.slots.len() < self.slot_count
            && !self
                .slots
                .iter()
                .any(|s| matches!(s.state, SlotState::Idle))
        {
            self.slots.push(StagingSlot {
                buffer: create_staging_buffer(device, staging_byte_size),
                width,
                height,
                padded_bytes_per_row: padded_row,
                tight_byte_len,
                format: effective_format,
                timestamp_ns: 0,
                state: SlotState::Idle,
            });
        }

        let Some(chosen_idx) = self.pick_next_idle_slot() else {
            self.dropped_backpressure += 1;
            return false;
        };

        let slot = &mut self.slots[chosen_idx];
        if slot.buffer.size() < staging_byte_size {
            slot.buffer = create_staging_buffer(device, staging_byte_size);
        }

        let (out_w, out_h) = match effective_format {
            ReadbackPixelFormat::Rgba8 => (width, height),
            ReadbackPixelFormat::Yuv420p | ReadbackPixelFormat::Nv12 => (width & !1, height & !1),
        };
        slot.width = out_w;
        slot.height = out_h;
        slot.padded_bytes_per_row = padded_row;
        slot.tight_byte_len = tight_byte_len;
        slot.format = effective_format;
        slot.timestamp_ns = timestamp_ns;

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("compositor_readback_encoder"),
        });

        match effective_format {
            ReadbackPixelFormat::Yuv420p | ReadbackPixelFormat::Nv12 => {
                let Some(conv) = self.yuv_converter.as_mut() else {
                    return false;
                };
                let Some(view) = texture_view else {
                    return false;
                };
                let layout = yuv_buffer_layout(out_w, out_h, effective_format);
                conv.ensure_storage(device, layout.total_bytes as u64);

                let mode = if effective_format == ReadbackPixelFormat::Nv12 {
                    1_u32
                } else {
                    0_u32
                };
                let uniforms = YuvConvertUniforms {
                    width: layout.width,
                    height: layout.height,
                    mode,
                    _pad: 0,
                };
                queue.write_buffer(&conv.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

                let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("vexs_yuv_compute_bg"),
                    layout: &conv.bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: conv.storage_buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: conv.uniform_buffer.as_entire_binding(),
                        },
                    ],
                });

                {
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("vexs_yuv_compute_pass"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&conv.pipeline);
                    cpass.set_bind_group(0, &bind_group, &[]);
                    let groups = layout.total_words.div_ceil(256).max(1);
                    cpass.dispatch_workgroups(groups, 1, 1);
                }

                encoder.copy_buffer_to_buffer(
                    &conv.storage_buffer,
                    0,
                    &slot.buffer,
                    0,
                    layout.total_bytes as u64,
                );
            }
            ReadbackPixelFormat::Rgba8 => {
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
            }
        }

        queue.submit(std::iter::once(encoder.finish()));

        let ready_flag = Arc::new(AtomicU8::new(MAP_PENDING));
        let cb_flag = Arc::clone(&ready_flag);
        slot.buffer
            .slice(..staging_byte_size)
            .map_async(wgpu::MapMode::Read, move |res| {
                let code = if res.is_ok() { MAP_READY } else { MAP_FAILED };
                cb_flag.store(code, Ordering::Release);
            });
        slot.state = SlotState::Mapping(ready_flag);
        self.next_slot = (chosen_idx + 1) % self.slots.len();

        true
    }

    fn pick_next_idle_slot(&self) -> Option<usize> {
        let len = self.slots.len();
        if len == 0 {
            return None;
        }
        let start = self.next_slot % len;
        for offset in 0..len {
            let idx = (start + offset) % len;
            if matches!(self.slots[idx].state, SlotState::Idle) {
                return Some(idx);
            }
        }
        None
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
