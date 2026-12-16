//! Off-screen `wgpu` scene compositor with dynamic uniform batching.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::num::NonZeroU64;
use std::path::PathBuf;
use std::time::{Duration, Instant, SystemTime};

use bytemuck::{Pod, Zeroable};
use tracing::warn;
use vexs_core::{
    CanvasConfig, Scene, SceneId, SceneItem, SourceId, SourceKind, TransitionConfig,
    TransitionKind, VideoFilter,
};
use vexs_platform::VideoFrame;

use crate::error::{CompositorError, Result};
use crate::overlay::{
    DEFAULT_TEXT_SOURCE_SIZE, TextRasterConfig, rasterize_frame_rgba, rasterize_text_rgba,
};
use crate::texture::{
    DEFAULT_COLOR_SOURCE_SIZE, DEFAULT_VIDEO_SOURCE_SIZE, GpuTexture, RgbaUploadDesc,
    create_gpu_texture_from_frame, create_white_pixel_texture, load_image_texture,
    upload_rgba_texture,
};

/// Texture format used for the off-screen composited output.
///
/// Matches `egui_wgpu::Renderer::register_native_texture` requirements.
pub const OUTPUT_TEXTURE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// Per-item uniform payload matching `shader.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct DrawUniforms {
    /// `[x, y, width, height]` in canvas pixel coordinates.
    pub dest_rect: [f32; 4],
    /// `[u_min, v_min, u_max, v_max]` after cropping and flipping.
    pub uv_bounds: [f32; 4],
    /// `[r, g, b, a]` color tint and opacity multiplier.
    pub tint_color: [f32; 4],
    /// `[canvas_width, canvas_height, rotation_radians, force_opaque]`.
    pub canvas_params: [f32; 4],
    /// `[chroma_enabled, color_corr_enabled, border_radius_px, 0.0]`.
    pub filter_flags: [f32; 4],
    /// `[key_r, key_g, key_b, similarity]`.
    pub chroma_params: [f32; 4],
    /// `[smoothness, spill_reduction, 0.0, 0.0]`.
    pub chroma_extra: [f32; 4],
    /// `[brightness, contrast, saturation, gamma]`.
    pub color_corr: [f32; 4],
}

impl DrawUniforms {
    /// Computes shader uniforms for `item` on `canvas` given its natural `[width, height]`.
    #[must_use]
    pub fn from_scene_item(
        item: &SceneItem,
        natural_size: [f32; 2],
        canvas: &CanvasConfig,
    ) -> Self {
        Self::from_scene_item_with_opaque(item, natural_size, canvas, false)
    }

    /// Computes shader uniforms for `item` with optional opaque alpha override (`BGRx`/`RGBx`).
    #[must_use]
    pub fn from_scene_item_with_opaque(
        item: &SceneItem,
        natural_size: [f32; 2],
        canvas: &CanvasConfig,
        force_opaque: bool,
    ) -> Self {
        let rect = item.transform.canvas_rect(natural_size);
        let [mut u0, mut v0, mut u1, mut v1] = item.transform.crop.uv_bounds();
        if item.transform.flip_x {
            std::mem::swap(&mut u0, &mut u1);
        }
        if item.transform.flip_y {
            std::mem::swap(&mut v0, &mut v1);
        }

        let tint_color = match item.kind {
            SourceKind::Color { rgba } => {
                [rgba[0], rgba[1], rgba[2], rgba[3] * item.transform.opacity]
            }
            SourceKind::Image { .. }
            | SourceKind::Frame { .. }
            | SourceKind::Text { .. }
            | SourceKind::ScreenCapture { .. }
            | SourceKind::Webcam { .. }
            | SourceKind::NestedScene { .. }
            | SourceKind::MediaFile { .. }
            | SourceKind::Group { .. } => [1.0, 1.0, 1.0, item.transform.opacity],
        };

        let mut chroma_enabled = 0.0_f32;
        let mut chroma_params = [0.0, 0.72, 0.25, 0.18];
        let mut chroma_extra = [0.08, 0.35, 0.0, 0.0];
        let mut color_corr_enabled = 0.0_f32;
        let mut color_corr = [0.0, 1.0, 1.0, 1.0];
        let mut border_radius_px = 0.0_f32;

        for filter in &item.filters {
            match *filter {
                VideoFilter::ChromaKey {
                    enabled,
                    key_color,
                    similarity,
                    smoothness,
                    spill_reduction,
                } if enabled => {
                    chroma_enabled = 1.0;
                    chroma_params = [key_color[0], key_color[1], key_color[2], similarity];
                    chroma_extra = [smoothness, spill_reduction, 0.0, 0.0];
                }
                VideoFilter::ColorCorrection {
                    enabled,
                    brightness,
                    contrast,
                    saturation,
                    gamma,
                } if enabled => {
                    color_corr_enabled = 1.0;
                    color_corr = [brightness, contrast, saturation, gamma];
                }
                VideoFilter::RoundedMask {
                    enabled,
                    border_radius,
                } if enabled => {
                    border_radius_px = border_radius_px.max(border_radius);
                }
                _ => {}
            }
        }

        Self {
            dest_rect: [rect.x, rect.y, rect.width, rect.height],
            uv_bounds: [u0, v0, u1, v1],
            tint_color,
            canvas_params: [
                canvas.width as f32,
                canvas.height as f32,
                item.transform.rotation_deg.to_radians(),
                if force_opaque { 1.0 } else { 0.0 },
            ],
            filter_flags: [chroma_enabled, color_corr_enabled, border_radius_px, 0.0],
            chroma_params,
            chroma_extra,
            color_corr,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FrameCacheKey {
    rgba_bits: [u32; 4],
    size: [u32; 2],
    thickness_bits: u32,
    radius_bits: u32,
}

impl FrameCacheKey {
    fn from_params(rgba: [f32; 4], size: [u32; 2], thickness: f32, radius: f32) -> Self {
        Self {
            rgba_bits: rgba.map(f32::to_bits),
            size,
            thickness_bits: thickness.to_bits(),
            radius_bits: radius.to_bits(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TextCacheKey {
    resolved_text: String,
    font_size_bits: u32,
    color_bits: [u32; 4],
    drop_shadow: bool,
    shadow_color_bits: [u32; 4],
    monospace: bool,
}

#[derive(Debug)]
enum CachedEntry {
    Image {
        path: PathBuf,
        texture: GpuTexture,
    },
    Video {
        texture: GpuTexture,
        force_opaque: bool,
    },
    Frame {
        key: FrameCacheKey,
        texture: GpuTexture,
    },
    Text {
        key: TextCacheKey,
        read_from_file: bool,
        file_path: Option<PathBuf>,
        last_file_poll: Instant,
        last_mtime: Option<SystemTime>,
        cached_file_text: Option<String>,
        texture: GpuTexture,
    },
}

impl CachedEntry {
    const fn texture(&self) -> &GpuTexture {
        match self {
            Self::Image { texture, .. }
            | Self::Video { texture, .. }
            | Self::Frame { texture, .. }
            | Self::Text { texture, .. } => texture,
        }
    }

    const fn force_opaque(&self) -> bool {
        match self {
            Self::Image { .. } | Self::Frame { .. } | Self::Text { .. } => false,
            Self::Video { force_opaque, .. } => *force_opaque,
        }
    }
}

/// Uniform payload for [`crossfade.wgsl`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct CrossfadeUniforms {
    /// Blend progress in `[0.0, 1.0]`.
    pub progress: f32,
    /// Padding for 16-byte uniform alignment.
    pub _pad: [f32; 3],
}

/// Active GPU scene transition state.
#[derive(Debug, Clone, Copy)]
pub struct TransitionState {
    /// Transition effect kind.
    pub kind: TransitionKind,
    /// Monotonic start timestamp.
    pub started_at: Instant,
    /// Total transition duration.
    pub duration: Duration,
}

impl TransitionState {
    /// Computes smoothstepped blend factor in `[0.0, 1.0]` at `elapsed`, returning `None` once finished.
    #[must_use]
    pub fn evaluate_progress(
        kind: TransitionKind,
        elapsed: Duration,
        duration: Duration,
    ) -> Option<f32> {
        if kind == TransitionKind::Cut || duration.is_zero() {
            return None;
        }
        let raw = elapsed.as_secs_f32() / duration.as_secs_f32().max(1e-4);
        if raw >= 1.0 {
            None
        } else {
            let t = raw.clamp(0.0, 1.0);
            // Smoothstep curve for pleasing studio crossfade.
            Some(t * t * (3.0 - 2.0 * t))
        }
    }
}

#[derive(Debug)]
struct GpuRenderTarget {
    #[allow(dead_code)]
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    bind_group: wgpu::BindGroup,
}

/// Real-time GPU compositor rendering scenes into an off-screen `wgpu::Texture`.
pub struct Compositor {
    pipeline: wgpu::RenderPipeline,
    crossfade_pipeline: wgpu::RenderPipeline,
    crossfade_tex_bgl: wgpu::BindGroupLayout,
    crossfade_bind_group: wgpu::BindGroup,
    crossfade_uniform_buffer: wgpu::Buffer,
    crossfade_uniform_bg: wgpu::BindGroup,
    texture_bind_group_layout: wgpu::BindGroupLayout,
    uniform_bind_group_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    uniform_alignment: u32,
    uniform_capacity_slots: usize,
    uniform_buffer: wgpu::Buffer,
    uniform_bind_group: wgpu::BindGroup,
    uniform_staging: Vec<u8>,
    white_texture: GpuTexture,
    cached_sources: HashMap<SourceId, CachedEntry>,
    nested_targets: HashMap<SceneId, GpuRenderTarget>,
    multiview_targets: HashMap<SceneId, GpuRenderTarget>,
    multiview_size: [u32; 2],
    preview_target: GpuRenderTarget,
    outgoing_texture: wgpu::Texture,
    incoming_texture: wgpu::Texture,
    incoming_view: wgpu::TextureView,
    output_texture: wgpu::Texture,
    output_view: wgpu::TextureView,
    output_size: [u32; 2],
    transition: Option<TransitionState>,
    fps_window_start: Instant,
    fps_window_frames: u32,
    measured_fps: f32,
}

impl Compositor {
    /// Creates a new compositor pipeline and off-screen canvas target on `device`.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, canvas: &CanvasConfig) -> Result<Self> {
        canvas.validate()?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vexs_compositor_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });

        let texture_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("compositor_texture_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });

        let uniform_size = NonZeroU64::new(std::mem::size_of::<DrawUniforms>() as u64);
        let uniform_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("compositor_uniform_bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: uniform_size,
                    },
                    count: None,
                }],
            });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("compositor_pipeline_layout"),
            bind_group_layouts: &[
                Some(&texture_bind_group_layout),
                Some(&uniform_bind_group_layout),
            ],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("compositor_render_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: OUTPUT_TEXTURE_FORMAT,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            multiview_mask: None,
            cache: None,
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("compositor_linear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        let min_align = device.limits().min_uniform_buffer_offset_alignment.max(1);
        let raw_size = std::mem::size_of::<DrawUniforms>() as u32;
        let uniform_alignment = raw_size.div_ceil(min_align) * min_align;
        let initial_slots = 16usize;
        let (uniform_buffer, uniform_bind_group) = Self::allocate_uniform_buffer(
            device,
            &uniform_bind_group_layout,
            uniform_alignment,
            initial_slots,
        );

        let white_texture =
            create_white_pixel_texture(device, queue, &texture_bind_group_layout, &sampler)?;
        let (output_texture, output_view) = Self::create_render_target(
            device,
            canvas.width,
            canvas.height,
            "compositor_output_target",
        );
        let (outgoing_texture, outgoing_view) = Self::create_render_target(
            device,
            canvas.width,
            canvas.height,
            "compositor_outgoing_target",
        );
        let (incoming_texture, incoming_view) = Self::create_render_target(
            device,
            canvas.width,
            canvas.height,
            "compositor_incoming_target",
        );

        let crossfade_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vexs_crossfade_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("crossfade.wgsl").into()),
        });

        let crossfade_tex_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("crossfade_tex_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let crossfade_uniform_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("crossfade_uniform_bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<CrossfadeUniforms>() as u64
                        ),
                    },
                    count: None,
                }],
            });

        let crossfade_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("crossfade_pipeline_layout"),
            bind_group_layouts: &[Some(&crossfade_tex_bgl), Some(&crossfade_uniform_bgl)],
            immediate_size: 0,
        });

        let crossfade_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("crossfade_render_pipeline"),
            layout: Some(&crossfade_layout),
            vertex: wgpu::VertexState {
                module: &crossfade_shader,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &crossfade_shader,
                entry_point: Some("fs_crossfade"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: OUTPUT_TEXTURE_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            multiview_mask: None,
            cache: None,
        });

        let crossfade_bind_group = Self::create_crossfade_bind_group(
            device,
            &crossfade_tex_bgl,
            &outgoing_view,
            &incoming_view,
            &sampler,
        );

        let crossfade_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("crossfade_uniform_buffer"),
            size: std::mem::size_of::<CrossfadeUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let crossfade_uniform_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("crossfade_uniform_bg"),
            layout: &crossfade_uniform_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: crossfade_uniform_buffer.as_entire_binding(),
            }],
        });

        let preview_target = Self::create_bound_render_target(
            device,
            &texture_bind_group_layout,
            &sampler,
            canvas.width,
            canvas.height,
            "compositor_studio_preview_target",
        );

        let multiview_size = Self::compute_multiview_size(canvas.width, canvas.height);

        Ok(Self {
            pipeline,
            crossfade_pipeline,
            crossfade_tex_bgl,
            crossfade_bind_group,
            crossfade_uniform_buffer,
            crossfade_uniform_bg,
            texture_bind_group_layout,
            uniform_bind_group_layout,
            sampler,
            uniform_alignment,
            uniform_capacity_slots: initial_slots,
            uniform_buffer,
            uniform_bind_group,
            uniform_staging: Vec::with_capacity(initial_slots * uniform_alignment as usize),
            white_texture,
            cached_sources: HashMap::new(),
            nested_targets: HashMap::new(),
            multiview_targets: HashMap::new(),
            multiview_size,
            preview_target,
            outgoing_texture,
            incoming_texture,
            incoming_view,
            output_texture,
            output_view,
            output_size: [canvas.width, canvas.height],
            transition: None,
            fps_window_start: Instant::now(),
            fps_window_frames: 0,
            measured_fps: 0.0,
        })
    }

    fn create_crossfade_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        outgoing_view: &wgpu::TextureView,
        incoming_view: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("crossfade_tex_bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(outgoing_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(incoming_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        })
    }

    fn allocate_uniform_buffer(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        alignment: u32,
        slots: usize,
    ) -> (wgpu::Buffer, wgpu::BindGroup) {
        let byte_len = (alignment as u64) * (slots.max(1) as u64);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("compositor_dynamic_uniforms"),
            size: byte_len,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("compositor_uniform_bg"),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &buffer,
                    offset: 0,
                    size: NonZeroU64::new(std::mem::size_of::<DrawUniforms>() as u64),
                }),
            }],
        });
        (buffer, bind_group)
    }

    fn create_render_target(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        label: &str,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: OUTPUT_TEXTURE_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        (texture, view)
    }

    fn create_bound_render_target(
        device: &wgpu::Device,
        bind_group_layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        width: u32,
        height: u32,
        label: &str,
    ) -> GpuRenderTarget {
        let (texture, view) = Self::create_render_target(device, width, height, label);
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        });
        GpuRenderTarget {
            texture,
            view,
            bind_group,
        }
    }

    /// Resizes the off-screen render target if dimensions changed.
    ///
    /// Returns `Ok(true)` when a new texture was allocated (signaling UI integrations
    /// to rebind [`Self::output_view`] and [`Self::preview_view`]).
    pub fn resize_output(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> Result<bool> {
        if width == 0 || height == 0 {
            return Err(CompositorError::InvalidDimensions { width, height });
        }
        if self.output_size == [width, height] {
            return Ok(false);
        }
        let (output_texture, output_view) =
            Self::create_render_target(device, width, height, "compositor_output_target");
        let (outgoing_texture, outgoing_view) =
            Self::create_render_target(device, width, height, "compositor_outgoing_target");
        let (incoming_texture, incoming_view) =
            Self::create_render_target(device, width, height, "compositor_incoming_target");
        self.preview_target = Self::create_bound_render_target(
            device,
            &self.texture_bind_group_layout,
            &self.sampler,
            width,
            height,
            "compositor_studio_preview_target",
        );
        self.nested_targets.clear();
        self.multiview_targets.clear();
        self.multiview_size = Self::compute_multiview_size(width, height);
        self.crossfade_bind_group = Self::create_crossfade_bind_group(
            device,
            &self.crossfade_tex_bgl,
            &outgoing_view,
            &incoming_view,
            &self.sampler,
        );
        self.output_texture = output_texture;
        self.output_view = output_view;
        self.outgoing_texture = outgoing_texture;
        self.incoming_texture = incoming_texture;
        self.incoming_view = incoming_view;
        self.output_size = [width, height];
        self.transition = None;
        Ok(true)
    }

    /// Captures the current composited frame as the outgoing scene and begins a GPU transition.
    pub fn trigger_transition(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        config: TransitionConfig,
    ) {
        if config.kind == TransitionKind::Cut || config.duration_ms == 0 {
            self.transition = None;
            return;
        }

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("compositor_transition_snapshot"),
        });
        encoder.copy_texture_to_texture(
            self.output_texture.as_image_copy(),
            self.outgoing_texture.as_image_copy(),
            wgpu::Extent3d {
                width: self.output_size[0],
                height: self.output_size[1],
                depth_or_array_layers: 1,
            },
        );
        queue.submit(std::iter::once(encoder.finish()));

        self.transition = Some(TransitionState {
            kind: config.kind,
            started_at: Instant::now(),
            duration: Duration::from_millis(u64::from(config.duration_ms)),
        });
    }

    /// Returns `true` while a GPU crossfade transition is actively blending.
    #[must_use]
    pub fn is_transitioning(&self) -> bool {
        self.transition.is_some()
    }

    /// Returns `true` when any visible text item in `scene` reads dynamically from a `.txt` file.
    #[must_use]
    pub fn has_watched_text_sources(&self, scene: &Scene) -> bool {
        scene.items.iter().any(|item| {
            item.visible
                && matches!(
                    item.kind,
                    SourceKind::Text {
                        read_from_file: true,
                        file_path: Some(_),
                        ..
                    }
                )
        })
    }

    /// Returns measured compositor render rate in frames per second.
    #[must_use]
    pub const fn measured_fps(&self) -> f32 {
        self.measured_fps
    }

    /// Returns the composited off-screen texture view (Live Program output).
    #[must_use]
    pub const fn output_view(&self) -> &wgpu::TextureView {
        &self.output_view
    }

    fn compute_multiview_size(canvas_w: u32, canvas_h: u32) -> [u32; 2] {
        let aspect = (canvas_w as f32 / canvas_h.max(1) as f32).max(0.1);
        let w = 480_u32;
        let h = ((w as f32 / aspect).round() as u32).clamp(135, 480);
        [w, h]
    }

    /// Returns the off-screen Studio Mode Preview texture view.
    #[must_use]
    pub const fn preview_view(&self) -> &wgpu::TextureView {
        &self.preview_target.view
    }

    /// Returns the Multiview thumbnail texture view for `scene_id`, if rendered.
    #[must_use]
    pub fn multiview_view(&self, scene_id: SceneId) -> Option<&wgpu::TextureView> {
        self.multiview_targets.get(&scene_id).map(|t| &t.view)
    }

    /// Returns the pixel dimensions `[width, height]` of Multiview thumbnail textures.
    #[must_use]
    pub const fn multiview_size(&self) -> [u32; 2] {
        self.multiview_size
    }

    /// Collects natural `[width, height]` sizes of all items across `scenes`.
    #[must_use]
    pub fn collect_natural_sizes(&self, scenes: &[Scene]) -> HashMap<SourceId, [f32; 2]> {
        let mut out = HashMap::new();
        for scene in scenes {
            for item in &scene.items {
                out.insert(item.id, self.item_natural_size(item));
            }
        }
        out
    }

    /// Returns the current off-screen target dimensions `[width, height]`.
    #[must_use]
    pub const fn output_size(&self) -> [u32; 2] {
        self.output_size
    }

    /// Returns the underlying off-screen [`wgpu::Texture`].
    #[must_use]
    pub const fn output_texture(&self) -> &wgpu::Texture {
        &self.output_texture
    }

    /// Returns the logical natural size `[width, height]` of a scene item if loaded.
    #[must_use]
    pub fn item_natural_size(&self, item: &SceneItem) -> [f32; 2] {
        match &item.kind {
            SourceKind::Image { .. } | SourceKind::Text { .. } => self
                .cached_sources
                .get(&item.id)
                .map_or(DEFAULT_TEXT_SOURCE_SIZE, |cached| {
                    cached.texture().logical_size()
                }),
            SourceKind::Frame { size, .. } => self
                .cached_sources
                .get(&item.id)
                .map_or([size[0] as f32, size[1] as f32], |cached| {
                    cached.texture().logical_size()
                }),
            SourceKind::ScreenCapture { .. }
            | SourceKind::Webcam { .. }
            | SourceKind::MediaFile { .. } => self
                .cached_sources
                .get(&item.id)
                .map_or(DEFAULT_VIDEO_SOURCE_SIZE, |cached| {
                    cached.texture().logical_size()
                }),
            SourceKind::NestedScene { .. } => {
                [self.output_size[0] as f32, self.output_size[1] as f32]
            }
            SourceKind::Color { .. } => DEFAULT_COLOR_SOURCE_SIZE,
            SourceKind::Group { .. } => [0.0, 0.0],
        }
    }

    /// Uploads or updates the GPU texture for a live video source (`ScreenCapture` or `Webcam`).
    pub fn update_video_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source_id: SourceId,
        frame: &VideoFrame,
    ) -> Result<()> {
        let force_opaque = frame.format.is_opaque_x();
        if let Some(CachedEntry::Video {
            texture,
            force_opaque: opaque_slot,
        }) = self.cached_sources.get_mut(&source_id)
        {
            texture.update_from_video_frame(
                device,
                queue,
                &self.texture_bind_group_layout,
                &self.sampler,
                frame,
            )?;
            *opaque_slot = force_opaque;
            return Ok(());
        }

        let texture = create_gpu_texture_from_frame(
            device,
            queue,
            &self.texture_bind_group_layout,
            &self.sampler,
            frame,
        )?;
        self.cached_sources.insert(
            source_id,
            CachedEntry::Video {
                texture,
                force_opaque,
            },
        );
        Ok(())
    }

    /// Ensures GPU textures for all static/text/frame items in `scene` are uploaded.
    pub fn sync_scene_resources(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
    ) -> Vec<(SourceId, CompositorError)> {
        self.sync_all_scenes_resources(device, queue, std::slice::from_ref(scene))
    }

    /// Ensures GPU textures across all project scenes (for nested scenes and Studio Mode) are uploaded.
    pub fn sync_all_scenes_resources(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scenes: &[Scene],
    ) -> Vec<(SourceId, CompositorError)> {
        let total_items: usize = scenes.iter().map(|s| s.items.len()).sum();
        let mut active_ids = HashSet::with_capacity(total_items);
        let mut errors = Vec::new();

        for item in scenes.iter().flat_map(|s| s.items.iter()) {
            active_ids.insert(item.id);
            match &item.kind {
                SourceKind::Color { .. }
                | SourceKind::NestedScene { .. }
                | SourceKind::Group { .. } => {
                    self.cached_sources.remove(&item.id);
                }
                SourceKind::Frame {
                    rgba,
                    size,
                    border_thickness,
                    corner_radius,
                } => {
                    let wanted_key =
                        FrameCacheKey::from_params(*rgba, *size, *border_thickness, *corner_radius);
                    let needs_upload = !matches!(
                        self.cached_sources.get(&item.id),
                        Some(CachedEntry::Frame { key, .. }) if *key == wanted_key
                    );
                    if needs_upload {
                        let raster =
                            rasterize_frame_rgba(*rgba, *size, *border_thickness, *corner_radius);
                        match upload_rgba_texture(
                            device,
                            queue,
                            &self.texture_bind_group_layout,
                            &self.sampler,
                            RgbaUploadDesc {
                                pixel_width: raster.width,
                                pixel_height: raster.height,
                                logical_size: [raster.width as f32, raster.height as f32],
                                rgba_bytes: &raster.rgba,
                                label: "compositor_frame_overlay",
                            },
                        ) {
                            Ok(texture) => {
                                self.cached_sources.insert(
                                    item.id,
                                    CachedEntry::Frame {
                                        key: wanted_key,
                                        texture,
                                    },
                                );
                            }
                            Err(err) => {
                                warn!(source_id = %item.id, error = %err, "failed to upload frame texture");
                                errors.push((item.id, err));
                            }
                        }
                    }
                }
                SourceKind::Text {
                    text,
                    font_size,
                    color,
                    drop_shadow,
                    shadow_color,
                    monospace,
                    read_from_file,
                    file_path,
                } => {
                    let now = Instant::now();
                    let (prev_mtime, prev_file_text, should_poll) =
                        match self.cached_sources.get(&item.id) {
                            Some(CachedEntry::Text {
                                read_from_file: was_file,
                                file_path: prev_path,
                                last_file_poll,
                                last_mtime,
                                cached_file_text,
                                ..
                            }) if *was_file == *read_from_file && prev_path == file_path => (
                                *last_mtime,
                                cached_file_text.clone(),
                                *read_from_file
                                    && now.duration_since(*last_file_poll)
                                        >= Duration::from_millis(250),
                            ),
                            _ => (None, None, *read_from_file),
                        };

                    let mut new_mtime = prev_mtime;
                    let mut new_file_text = prev_file_text;
                    let mut polled_at = match self.cached_sources.get(&item.id) {
                        Some(CachedEntry::Text { last_file_poll, .. }) => *last_file_poll,
                        _ => now,
                    };

                    if *read_from_file && should_poll {
                        polled_at = now;
                        if let Some(path) = file_path.as_ref() {
                            if let Ok(meta) = fs::metadata(path) {
                                let modified = meta.modified().ok();
                                if (modified != new_mtime || new_file_text.is_none())
                                    && let Ok(raw) = fs::read_to_string(path)
                                {
                                    new_file_text =
                                        Some(raw.trim_end_matches(['\r', '\n']).to_owned());
                                    new_mtime = modified;
                                }
                            } else if new_file_text.is_none() {
                                new_file_text = Some("(fichier .txt introuvable)".to_owned());
                            }
                        } else if new_file_text.is_none() {
                            new_file_text = Some("(aucun fichier .txt sélectionné)".to_owned());
                        }
                    }

                    let effective_text = if *read_from_file {
                        new_file_text.as_deref().unwrap_or(text.as_str()).to_owned()
                    } else {
                        text.clone()
                    };

                    let wanted_key = TextCacheKey {
                        resolved_text: effective_text.clone(),
                        font_size_bits: font_size.to_bits(),
                        color_bits: color.map(f32::to_bits),
                        drop_shadow: *drop_shadow,
                        shadow_color_bits: shadow_color.map(f32::to_bits),
                        monospace: *monospace,
                    };

                    let key_matches = matches!(
                        self.cached_sources.get(&item.id),
                        Some(CachedEntry::Text { key, .. }) if *key == wanted_key
                    );

                    if key_matches {
                        if let Some(CachedEntry::Text {
                            last_file_poll,
                            last_mtime,
                            cached_file_text,
                            ..
                        }) = self.cached_sources.get_mut(&item.id)
                        {
                            *last_file_poll = polled_at;
                            *last_mtime = new_mtime;
                            *cached_file_text = new_file_text;
                        }
                    } else {
                        let raster = rasterize_text_rgba(TextRasterConfig {
                            text: &effective_text,
                            font_size: *font_size,
                            color: *color,
                            drop_shadow: *drop_shadow,
                            shadow_color: *shadow_color,
                            monospace: *monospace,
                        });
                        match upload_rgba_texture(
                            device,
                            queue,
                            &self.texture_bind_group_layout,
                            &self.sampler,
                            RgbaUploadDesc {
                                pixel_width: raster.width,
                                pixel_height: raster.height,
                                logical_size: [raster.width as f32, raster.height as f32],
                                rgba_bytes: &raster.rgba,
                                label: "compositor_text_overlay",
                            },
                        ) {
                            Ok(texture) => {
                                self.cached_sources.insert(
                                    item.id,
                                    CachedEntry::Text {
                                        key: wanted_key,
                                        read_from_file: *read_from_file,
                                        file_path: file_path.clone(),
                                        last_file_poll: polled_at,
                                        last_mtime: new_mtime,
                                        cached_file_text: new_file_text,
                                        texture,
                                    },
                                );
                            }
                            Err(err) => {
                                warn!(source_id = %item.id, error = %err, "failed to upload text texture");
                                errors.push((item.id, err));
                            }
                        }
                    }
                }
                SourceKind::ScreenCapture { .. }
                | SourceKind::Webcam { .. }
                | SourceKind::MediaFile { .. } => {
                    // Live video and decoded media textures are updated via update_video_frame.
                    if !matches!(
                        self.cached_sources.get(&item.id),
                        Some(CachedEntry::Video { .. })
                    ) {
                        self.cached_sources.remove(&item.id);
                    }
                }
                SourceKind::Image { path } => {
                    let needs_upload = !matches!(
                        self.cached_sources.get(&item.id),
                        Some(CachedEntry::Image { path: cached_path, .. }) if cached_path == path
                    );
                    if needs_upload {
                        match load_image_texture(
                            device,
                            queue,
                            &self.texture_bind_group_layout,
                            &self.sampler,
                            path,
                        ) {
                            Ok(texture) => {
                                self.cached_sources.insert(
                                    item.id,
                                    CachedEntry::Image {
                                        path: path.clone(),
                                        texture,
                                    },
                                );
                            }
                            Err(err) => {
                                warn!(source_id = %item.id, error = %err, "failed to load image texture");
                                self.cached_sources.remove(&item.id);
                                errors.push((item.id, err));
                            }
                        }
                    }
                }
            }
        }

        self.cached_sources.retain(|id, _| active_ids.contains(id));
        errors
    }

    /// Renders a single scene onto the off-screen output texture.
    pub fn render_scene(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        canvas: &CanvasConfig,
        scene: &Scene,
    ) -> Result<()> {
        self.render_studio_frame(
            device,
            queue,
            canvas,
            std::slice::from_ref(scene),
            scene.id,
            None,
        )
    }

    /// Renders `program_scene_id` (plus nested dependencies and optional Studio Mode `preview_scene_id`)
    /// into GPU textures using a single dynamic-uniform upload and command submission.
    pub fn render_studio_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        canvas: &CanvasConfig,
        scenes: &[Scene],
        program_scene_id: SceneId,
        preview_scene_id: Option<SceneId>,
    ) -> Result<()> {
        self.render_studio_frame_with_multiview(
            device,
            queue,
            canvas,
            scenes,
            program_scene_id,
            preview_scene_id,
            false,
        )
    }

    /// Renders Program, optional Studio Preview, and optional live Multiview thumbnails in one submission.
    #[allow(clippy::too_many_arguments)]
    pub fn render_studio_frame_with_multiview(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        canvas: &CanvasConfig,
        scenes: &[Scene],
        program_scene_id: SceneId,
        preview_scene_id: Option<SceneId>,
        render_multiview: bool,
    ) -> Result<()> {
        canvas.validate()?;
        self.resize_output(device, canvas.width, canvas.height)?;

        let mut nested_order = Vec::new();
        let mut visiting = HashSet::new();
        let mut rendered_nested = HashSet::new();
        collect_nested_deps(
            scenes,
            program_scene_id,
            &mut visiting,
            &mut rendered_nested,
            &mut nested_order,
        );
        if let Some(prev_id) = preview_scene_id {
            visiting.clear();
            collect_nested_deps(
                scenes,
                prev_id,
                &mut visiting,
                &mut rendered_nested,
                &mut nested_order,
            );
        }
        if render_multiview {
            for s in scenes {
                visiting.clear();
                collect_nested_deps(
                    scenes,
                    s.id,
                    &mut visiting,
                    &mut rendered_nested,
                    &mut nested_order,
                );
            }
        }

        for &child_id in &nested_order {
            if !self.nested_targets.contains_key(&child_id) {
                let target = Self::create_bound_render_target(
                    device,
                    &self.texture_bind_group_layout,
                    &self.sampler,
                    canvas.width,
                    canvas.height,
                    "compositor_nested_scene_target",
                );
                self.nested_targets.insert(child_id, target);
            }
        }
        self.nested_targets
            .retain(|id, _| scenes.iter().any(|s| s.id == *id));

        if render_multiview {
            let [mw, mh] = self.multiview_size;
            for s in scenes {
                if !self.multiview_targets.contains_key(&s.id) {
                    let target = Self::create_bound_render_target(
                        device,
                        &self.texture_bind_group_layout,
                        &self.sampler,
                        mw,
                        mh,
                        "compositor_multiview_target",
                    );
                    self.multiview_targets.insert(s.id, target);
                }
            }
            self.multiview_targets
                .retain(|id, _| scenes.iter().any(|s| s.id == *id));
        }

        enum PassTarget {
            Nested(SceneId),
            Program,
            Preview,
            Multiview(SceneId),
        }

        let mut pass_specs: Vec<(SceneId, PassTarget)> = nested_order
            .iter()
            .map(|&id| (id, PassTarget::Nested(id)))
            .collect();
        pass_specs.push((program_scene_id, PassTarget::Program));
        if let Some(prev_id) = preview_scene_id {
            pass_specs.push((prev_id, PassTarget::Preview));
        }
        if render_multiview {
            for s in scenes {
                pass_specs.push((s.id, PassTarget::Multiview(s.id)));
            }
        }

        let total_visible: usize = pass_specs
            .iter()
            .filter_map(|(sid, _)| scenes.iter().find(|s| s.id == *sid))
            .map(|s| {
                s.items
                    .iter()
                    .filter(|i| {
                        s.is_effectively_visible(i) && !matches!(i.kind, SourceKind::Group { .. })
                    })
                    .count()
            })
            .sum();

        if total_visible > self.uniform_capacity_slots {
            let new_slots = total_visible.next_power_of_two();
            let (buffer, bind_group) = Self::allocate_uniform_buffer(
                device,
                &self.uniform_bind_group_layout,
                self.uniform_alignment,
                new_slots,
            );
            self.uniform_buffer = buffer;
            self.uniform_bind_group = bind_group;
            self.uniform_capacity_slots = new_slots;
        }

        let align = self.uniform_alignment as usize;
        self.uniform_staging.clear();
        self.uniform_staging
            .resize(total_visible.saturating_mul(align), 0);

        struct PreparedPass {
            scene_idx: usize,
            target_kind: PassTarget,
            draws: Vec<(usize, u32)>,
        }

        let mut pass_draws: Vec<PreparedPass> = Vec::with_capacity(pass_specs.len());
        let mut slot = 0usize;

        for (sid, target_kind) in pass_specs {
            let Some(scene_idx) = scenes.iter().position(|s| s.id == sid) else {
                continue;
            };
            let scene = &scenes[scene_idx];
            let mut draws = Vec::with_capacity(scene.items.len());

            for (item_idx, item) in scene.items.iter().enumerate() {
                if !scene.is_effectively_visible(item) {
                    continue;
                }
                let is_drawable = match item.kind {
                    SourceKind::Color { .. } => true,
                    SourceKind::Group { .. } => false,
                    SourceKind::NestedScene { scene_id } => {
                        scene_id != sid && self.nested_targets.contains_key(&scene_id)
                    }
                    _ => self.cached_sources.contains_key(&item.id),
                };
                if !is_drawable {
                    continue;
                }

                let natural_size = self.item_natural_size(item);
                let force_opaque = self
                    .cached_sources
                    .get(&item.id)
                    .is_some_and(CachedEntry::force_opaque);
                let uniforms = DrawUniforms::from_scene_item_with_opaque(
                    item,
                    natural_size,
                    canvas,
                    force_opaque,
                );
                let offset = slot * align;
                let bytes = bytemuck::bytes_of(&uniforms);
                self.uniform_staging[offset..offset + bytes.len()].copy_from_slice(bytes);
                draws.push((item_idx, offset as u32));
                slot += 1;
            }
            pass_draws.push(PreparedPass {
                scene_idx,
                target_kind,
                draws,
            });
        }

        if slot > 0 {
            let total_bytes = slot * align;
            queue.write_buffer(
                &self.uniform_buffer,
                0,
                &self.uniform_staging[..total_bytes],
            );
        }

        let crossfade_progress = self.transition.and_then(|tr| {
            TransitionState::evaluate_progress(tr.kind, tr.started_at.elapsed(), tr.duration)
        });
        if crossfade_progress.is_none() {
            self.transition = None;
        }

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("compositor_render_encoder"),
        });

        let bg = canvas.background_color;
        let clear_color = wgpu::Color {
            r: f64::from(bg[0]),
            g: f64::from(bg[1]),
            b: f64::from(bg[2]),
            a: f64::from(bg[3]),
        };

        for PreparedPass {
            scene_idx,
            target_kind,
            draws,
        } in pass_draws
        {
            let scene = &scenes[scene_idx];
            let target_view = match target_kind {
                PassTarget::Nested(id) => {
                    let Some(target) = self.nested_targets.get(&id) else {
                        continue;
                    };
                    &target.view
                }
                PassTarget::Program => {
                    if crossfade_progress.is_some() {
                        &self.incoming_view
                    } else {
                        &self.output_view
                    }
                }
                PassTarget::Preview => &self.preview_target.view,
                PassTarget::Multiview(id) => {
                    let Some(target) = self.multiview_targets.get(&id) else {
                        continue;
                    };
                    &target.view
                }
            };

            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("compositor_scene_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_color),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });

            pass.set_pipeline(&self.pipeline);

            for (item_idx, dynamic_offset) in draws {
                let item = &scene.items[item_idx];
                let tex_bg = match item.kind {
                    SourceKind::Image { .. }
                    | SourceKind::Frame { .. }
                    | SourceKind::Text { .. }
                    | SourceKind::ScreenCapture { .. }
                    | SourceKind::Webcam { .. }
                    | SourceKind::MediaFile { .. } => {
                        let Some(cached) = self.cached_sources.get(&item.id) else {
                            continue;
                        };
                        &cached.texture().bind_group
                    }
                    SourceKind::NestedScene { scene_id } => {
                        let Some(nested) = self.nested_targets.get(&scene_id) else {
                            continue;
                        };
                        &nested.bind_group
                    }
                    SourceKind::Color { .. } => &self.white_texture.bind_group,
                    SourceKind::Group { .. } => continue,
                };
                pass.set_bind_group(0, tex_bg, &[]);
                pass.set_bind_group(1, &self.uniform_bind_group, &[dynamic_offset]);
                pass.draw(0..6, 0..1);
            }
        }

        if let Some(progress) = crossfade_progress {
            let xf_uniform = CrossfadeUniforms {
                progress,
                _pad: [0.0; 3],
            };
            queue.write_buffer(
                &self.crossfade_uniform_buffer,
                0,
                bytemuck::bytes_of(&xf_uniform),
            );

            let mut xf_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("compositor_crossfade_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.output_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            xf_pass.set_pipeline(&self.crossfade_pipeline);
            xf_pass.set_bind_group(0, &self.crossfade_bind_group, &[]);
            xf_pass.set_bind_group(1, &self.crossfade_uniform_bg, &[]);
            xf_pass.draw(0..3, 0..1);
        }

        queue.submit(std::iter::once(encoder.finish()));

        self.fps_window_frames += 1;
        let elapsed = self.fps_window_start.elapsed();
        if elapsed >= Duration::from_millis(500) {
            self.measured_fps = self.fps_window_frames as f32 / elapsed.as_secs_f32();
            self.fps_window_frames = 0;
            self.fps_window_start = Instant::now();
        }
        Ok(())
    }
}

fn collect_nested_deps(
    scenes: &[Scene],
    root_id: SceneId,
    visiting: &mut HashSet<SceneId>,
    collected: &mut HashSet<SceneId>,
    order: &mut Vec<SceneId>,
) {
    let Some(scene) = scenes.iter().find(|s| s.id == root_id) else {
        return;
    };
    if !visiting.insert(root_id) {
        return;
    }

    for item in &scene.items {
        if !item.visible {
            continue;
        }
        if let SourceKind::NestedScene { scene_id: child_id } = item.kind
            && !visiting.contains(&child_id)
            && !collected.contains(&child_id)
        {
            collect_nested_deps(scenes, child_id, visiting, collected, order);
            if collected.insert(child_id) {
                order.push(child_id);
            }
        }
    }

    visiting.remove(&root_id);
}
