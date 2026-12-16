//! Off-screen `wgpu` scene compositor with dynamic uniform batching.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

use bytemuck::{Pod, Zeroable};
use tracing::warn;
use vexs_core::{
    CanvasConfig, Scene, SceneId, SceneItem, SlideDirection, SourceId, SourceKind,
    TransitionConfig, TransitionKind, VideoFilter,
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
    /// `[border_thickness_px, border_r, border_g, border_b]`.
    pub border_params: [f32; 4],
    /// `[border_a, shadow_offset_x, shadow_offset_y, shadow_blur_px]`.
    pub border_extra: [f32; 4],
    /// `[shadow_r, shadow_g, shadow_b, shadow_a]`.
    pub shadow_color: [f32; 4],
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

        let filter_fields = Self::pack_builtin_filters(&item.filters);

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
            filter_flags: filter_fields.filter_flags,
            chroma_params: filter_fields.chroma_params,
            chroma_extra: filter_fields.chroma_extra,
            color_corr: filter_fields.color_corr,
            border_params: filter_fields.border_params,
            border_extra: filter_fields.border_extra,
            shadow_color: filter_fields.shadow_color,
        }
    }

    /// Computes full-canvas draw uniforms executing built-in `filters` as a post-pass.
    #[must_use]
    pub fn full_canvas_filters(canvas: &CanvasConfig, filters: &[VideoFilter]) -> Self {
        let f = Self::pack_builtin_filters(filters);
        Self {
            dest_rect: [0.0, 0.0, canvas.width as f32, canvas.height as f32],
            uv_bounds: [0.0, 0.0, 1.0, 1.0],
            tint_color: [1.0, 1.0, 1.0, 1.0],
            canvas_params: [canvas.width as f32, canvas.height as f32, 0.0, 0.0],
            filter_flags: f.filter_flags,
            chroma_params: f.chroma_params,
            chroma_extra: f.chroma_extra,
            color_corr: f.color_corr,
            border_params: f.border_params,
            border_extra: f.border_extra,
            shadow_color: f.shadow_color,
        }
    }

    fn pack_builtin_filters(filters: &[VideoFilter]) -> BuiltinFilterUniformFields {
        let mut chroma_enabled = 0.0_f32;
        let mut chroma_params = [0.0, 0.72, 0.25, 0.18];
        let mut chroma_extra = [0.08, 0.35, 0.0, 0.0];
        let mut color_corr_enabled = 0.0_f32;
        let mut color_corr = [0.0, 1.0, 1.0, 1.0];
        let mut border_radius_px = 0.0_f32;
        let mut border_params = [0.0, 1.0, 1.0, 1.0];
        let mut border_extra = [1.0, 4.0, 6.0, 0.0];
        let mut shadow_color = [0.0, 0.0, 0.0, 0.0];

        for filter in filters {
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
                    border_thickness,
                    border_color,
                    shadow_offset,
                    shadow_blur,
                    shadow_color: sc,
                } if enabled => {
                    border_radius_px = border_radius_px.max(border_radius);
                    if border_thickness > 0.0 {
                        border_params = [
                            border_thickness,
                            border_color[0],
                            border_color[1],
                            border_color[2],
                        ];
                        border_extra[0] = border_color[3];
                    }
                    if sc[3] > 0.0 || shadow_blur > 0.0 {
                        border_extra[1] = shadow_offset[0];
                        border_extra[2] = shadow_offset[1];
                        border_extra[3] = shadow_blur;
                        shadow_color = sc;
                    }
                }
                _ => {}
            }
        }

        BuiltinFilterUniformFields {
            filter_flags: [chroma_enabled, color_corr_enabled, border_radius_px, 0.0],
            chroma_params,
            chroma_extra,
            color_corr,
            border_params,
            border_extra,
            shadow_color,
        }
    }
}

struct BuiltinFilterUniformFields {
    filter_flags: [f32; 4],
    chroma_params: [f32; 4],
    chroma_extra: [f32; 4],
    color_corr: [f32; 4],
    border_params: [f32; 4],
    border_extra: [f32; 4],
    shadow_color: [f32; 4],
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

/// Uniform payload for [`transition.wgsl`] and custom WGSL transition shaders.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct TransitionUniforms {
    /// Eased blend progress in `[0.0, 1.0]`.
    pub progress: f32,
    /// Built-in effect kind (`1=Crossfade, 2=Slide, 3=Wipe, 4=ZoomRotate, 5=LumaMatte`).
    pub kind: u32,
    /// Directional index (`0=Left, 1=Right, 2=Up, 3=Down`).
    pub direction: u32,
    /// Effect intensity multiplier.
    pub intensity: f32,
    /// Effect rotation or wipe angle in radians.
    pub angle_rad: f32,
    /// Softness / feathering width.
    pub softness: f32,
    /// Elapsed compositor clock in seconds.
    pub time_sec: f32,
    /// Explicit padding for 16-byte WGSL uniform alignment.
    pub _pad: f32,
    /// Custom RGBA color parameter.
    pub color: [f32; 4],
}

/// Backward-compatible alias for [`TransitionUniforms`].
pub type CrossfadeUniforms = TransitionUniforms;

/// Uniform payload for custom WGSL video filter shaders.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct CustomFilterUniforms {
    /// Custom effect intensity.
    pub intensity: f32,
    /// Angle parameter in radians.
    pub angle_rad: f32,
    /// Elapsed compositor clock in seconds.
    pub time_sec: f32,
    /// Explicit padding for 16-byte WGSL uniform alignment.
    pub _pad: f32,
    /// Custom RGBA color parameter.
    pub color: [f32; 4],
}

/// Active GPU scene transition state.
#[derive(Debug, Clone)]
pub struct TransitionState {
    /// Transition configuration snapshot active for this run.
    pub config: TransitionConfig,
    /// Monotonic start timestamp.
    pub started_at: Instant,
}

impl TransitionState {
    /// Computes eased blend factor in `[0.0, 1.0]` at `elapsed`, returning `None` once finished.
    #[must_use]
    pub fn evaluate_progress(config: &TransitionConfig, elapsed: Duration) -> Option<f32> {
        if config.kind == TransitionKind::Cut || config.duration_ms == 0 {
            return None;
        }
        let duration_secs = (config.duration_ms as f32 * 0.001).max(1e-4);
        let raw = elapsed.as_secs_f32() / duration_secs;
        if raw >= 1.0 {
            None
        } else {
            Some(config.easing.evaluate(raw.clamp(0.0, 1.0)))
        }
    }
}

const TRANSITION_USER_PREAMBLE: &str = r#"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct TransitionUniforms {
    progress: f32,
    kind: u32,
    direction: u32,
    intensity: f32,
    angle_rad: f32,
    softness: f32,
    time_sec: f32,
    _pad: f32,
    color: vec4<f32>,
};

@group(0) @binding(0) var tex_outgoing: texture_2d<f32>;
@group(0) @binding(1) var tex_incoming: texture_2d<f32>;
@group(0) @binding(2) var blend_sampler: sampler;
@group(0) @binding(3) var tex_luma_mask: texture_2d<f32>;

@group(1) @binding(0) var<uniform> params: TransitionUniforms;

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> VertexOutput {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    let pos = positions[vid];
    var out: VertexOutput;
    out.position = vec4<f32>(pos, 0.0, 1.0);
    out.uv = vec2<f32>((pos.x + 1.0) * 0.5, (1.0 - pos.y) * 0.5);
    return out;
}
"#;

const CUSTOM_FILTER_USER_PREAMBLE: &str = r#"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct CustomFilterUniforms {
    intensity: f32,
    angle_rad: f32,
    time_sec: f32,
    _pad: f32,
    color: vec4<f32>,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;

@group(1) @binding(0) var<uniform> params: CustomFilterUniforms;

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> VertexOutput {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    let pos = positions[vid];
    var out: VertexOutput;
    out.position = vec4<f32>(pos, 0.0, 1.0);
    out.uv = vec2<f32>((pos.x + 1.0) * 0.5, (1.0 - pos.y) * 0.5);
    return out;
}
"#;

/// Wraps a user transition fragment snippet with the VEXS WGSL preamble when needed.
#[must_use]
pub fn wrap_user_transition_wgsl(user_source: &str) -> String {
    if user_source.contains("fn vs_fullscreen") {
        user_source.to_owned()
    } else {
        format!("{TRANSITION_USER_PREAMBLE}\n{user_source}")
    }
}

/// Wraps a user filter fragment snippet with the VEXS WGSL preamble when needed.
#[must_use]
pub fn wrap_user_filter_wgsl(user_source: &str) -> String {
    if user_source.contains("fn vs_fullscreen") {
        user_source.to_owned()
    } else {
        format!("{CUSTOM_FILTER_USER_PREAMBLE}\n{user_source}")
    }
}

struct CachedCustomPipeline {
    modified: Option<SystemTime>,
    last_checked: Instant,
    pipeline: Option<wgpu::RenderPipeline>,
}

#[derive(Debug)]
struct GpuRenderTarget {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    bind_group: wgpu::BindGroup,
}

/// Real-time GPU compositor rendering scenes into an off-screen `wgpu::Texture`.
pub struct Compositor {
    pipeline: wgpu::RenderPipeline,
    transition_pipeline: wgpu::RenderPipeline,
    transition_pipeline_layout: wgpu::PipelineLayout,
    transition_tex_bgl: wgpu::BindGroupLayout,
    transition_bind_group: wgpu::BindGroup,
    transition_uniform_buffer: wgpu::Buffer,
    transition_uniform_bg: wgpu::BindGroup,
    custom_filter_pipeline_layout: wgpu::PipelineLayout,
    custom_filter_uniform_bgl: wgpu::BindGroupLayout,
    custom_filter_alignment: u32,
    custom_filter_capacity_slots: usize,
    custom_filter_uniform_buffer: wgpu::Buffer,
    custom_filter_uniform_bg: wgpu::BindGroup,
    custom_filter_staging: Vec<u8>,
    custom_transition_cache: HashMap<PathBuf, CachedCustomPipeline>,
    custom_filter_cache: HashMap<PathBuf, CachedCustomPipeline>,
    shader_errors: HashMap<PathBuf, String>,
    luma_default_texture: GpuTexture,
    luma_mask_cache: HashMap<PathBuf, GpuTexture>,
    active_luma_mask_key: Option<PathBuf>,
    scratch_a: GpuRenderTarget,
    scratch_b: GpuRenderTarget,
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
    outgoing_view: wgpu::TextureView,
    incoming_texture: wgpu::Texture,
    incoming_view: wgpu::TextureView,
    output_texture: wgpu::Texture,
    output_view: wgpu::TextureView,
    output_size: [u32; 2],
    transition: Option<TransitionState>,
    start_time: Instant,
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

        let luma_default_texture =
            Self::create_default_luma_mask(device, queue, &texture_bind_group_layout, &sampler)?;

        let transition_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vexs_transition_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("transition.wgsl").into()),
        });

        let transition_tex_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("transition_tex_bgl"),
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
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                ],
            });

        let transition_uniform_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("transition_uniform_bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<TransitionUniforms>() as u64,
                        ),
                    },
                    count: None,
                }],
            });

        let transition_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("transition_pipeline_layout"),
                bind_group_layouts: &[Some(&transition_tex_bgl), Some(&transition_uniform_bgl)],
                immediate_size: 0,
            });

        let transition_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("transition_render_pipeline"),
            layout: Some(&transition_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &transition_shader,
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
                module: &transition_shader,
                entry_point: Some("fs_transition"),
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

        let transition_bind_group = Self::create_transition_bind_group(
            device,
            &transition_tex_bgl,
            &outgoing_view,
            &incoming_view,
            &sampler,
            &luma_default_texture.view,
        );

        let transition_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("transition_uniform_buffer"),
            size: std::mem::size_of::<TransitionUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let transition_uniform_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("transition_uniform_bg"),
            layout: &transition_uniform_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: transition_uniform_buffer.as_entire_binding(),
            }],
        });

        let custom_filter_uniform_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("custom_filter_uniform_bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<CustomFilterUniforms>() as u64,
                        ),
                    },
                    count: None,
                }],
            });
        let custom_filter_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("custom_filter_pipeline_layout"),
                bind_group_layouts: &[
                    Some(&texture_bind_group_layout),
                    Some(&custom_filter_uniform_bgl),
                ],
                immediate_size: 0,
            });
        let custom_raw_size = std::mem::size_of::<CustomFilterUniforms>() as u32;
        let custom_filter_alignment = custom_raw_size.div_ceil(min_align) * min_align;
        let custom_initial_slots = 16usize;
        let (custom_filter_uniform_buffer, custom_filter_uniform_bg) =
            Self::allocate_typed_uniform_buffer(
                device,
                &custom_filter_uniform_bgl,
                custom_filter_alignment,
                custom_initial_slots,
                std::mem::size_of::<CustomFilterUniforms>(),
                "custom_filter_uniforms",
            );

        let scratch_a = Self::create_bound_render_target(
            device,
            &texture_bind_group_layout,
            &sampler,
            canvas.width,
            canvas.height,
            "compositor_filter_scratch_a",
        );
        let scratch_b = Self::create_bound_render_target(
            device,
            &texture_bind_group_layout,
            &sampler,
            canvas.width,
            canvas.height,
            "compositor_filter_scratch_b",
        );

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
            transition_pipeline,
            transition_pipeline_layout,
            transition_tex_bgl,
            transition_bind_group,
            transition_uniform_buffer,
            transition_uniform_bg,
            custom_filter_pipeline_layout,
            custom_filter_uniform_bgl,
            custom_filter_alignment,
            custom_filter_capacity_slots: custom_initial_slots,
            custom_filter_uniform_buffer,
            custom_filter_uniform_bg,
            custom_filter_staging: Vec::with_capacity(
                custom_initial_slots * custom_filter_alignment as usize,
            ),
            custom_transition_cache: HashMap::new(),
            custom_filter_cache: HashMap::new(),
            shader_errors: HashMap::new(),
            luma_default_texture,
            luma_mask_cache: HashMap::new(),
            active_luma_mask_key: None,
            scratch_a,
            scratch_b,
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
            outgoing_view,
            incoming_texture,
            incoming_view,
            output_texture,
            output_view,
            output_size: [canvas.width, canvas.height],
            transition: None,
            start_time: Instant::now(),
            fps_window_start: Instant::now(),
            fps_window_frames: 0,
            measured_fps: 0.0,
        })
    }

    fn create_default_luma_mask(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
    ) -> Result<GpuTexture> {
        let size = 128u32;
        let mut rgba = Vec::with_capacity((size * size * 4) as usize);
        let center = (size as f32 - 1.0) * 0.5;
        let max_dist = (center * center * 2.0).sqrt().max(1.0);
        for y in 0..size {
            for x in 0..size {
                let dx = x as f32 - center;
                let dy = y as f32 - center;
                let norm = ((dx * dx + dy * dy).sqrt() / max_dist).clamp(0.0, 1.0);
                let val = (norm * 255.0).round() as u8;
                rgba.extend_from_slice(&[val, val, val, 255]);
            }
        }
        upload_rgba_texture(
            device,
            queue,
            layout,
            sampler,
            RgbaUploadDesc {
                label: "default_luma_mask",
                pixel_width: size,
                pixel_height: size,
                logical_size: [size as f32, size as f32],
                rgba_bytes: &rgba,
            },
        )
    }

    fn create_transition_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        outgoing_view: &wgpu::TextureView,
        incoming_view: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
        luma_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("transition_tex_bg"),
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
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(luma_view),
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
        Self::allocate_typed_uniform_buffer(
            device,
            layout,
            alignment,
            slots,
            std::mem::size_of::<DrawUniforms>(),
            "compositor_dynamic_uniforms",
        )
    }

    fn allocate_typed_uniform_buffer(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        alignment: u32,
        slots: usize,
        min_binding_bytes: usize,
        label: &str,
    ) -> (wgpu::Buffer, wgpu::BindGroup) {
        let byte_len = (alignment as u64) * (slots.max(1) as u64);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: byte_len,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &buffer,
                    offset: 0,
                    size: NonZeroU64::new(min_binding_bytes as u64),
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
        self.scratch_a = Self::create_bound_render_target(
            device,
            &self.texture_bind_group_layout,
            &self.sampler,
            width,
            height,
            "compositor_filter_scratch_a",
        );
        self.scratch_b = Self::create_bound_render_target(
            device,
            &self.texture_bind_group_layout,
            &self.sampler,
            width,
            height,
            "compositor_filter_scratch_b",
        );
        self.nested_targets.clear();
        self.multiview_targets.clear();
        self.multiview_size = Self::compute_multiview_size(width, height);
        self.transition_bind_group = Self::create_transition_bind_group(
            device,
            &self.transition_tex_bgl,
            &outgoing_view,
            &incoming_view,
            &self.sampler,
            &self.luma_default_texture.view,
        );
        self.active_luma_mask_key = None;
        self.output_texture = output_texture;
        self.output_view = output_view;
        self.outgoing_texture = outgoing_texture;
        self.outgoing_view = outgoing_view;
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

        if let TransitionKind::LumaMatte {
            mask_path: Some(ref mask_path),
            ..
        } = config.kind
        {
            self.ensure_luma_mask_loaded(device, queue, mask_path);
        }

        if let TransitionKind::CustomShader {
            shader_path: Some(ref shader_path),
        } = config.kind
        {
            self.resolve_custom_transition_pipeline(device, shader_path);
        }

        self.transition = Some(TransitionState {
            config,
            started_at: Instant::now(),
        });
    }

    /// Returns custom WGSL shader or luma matte validation errors keyed by file path.
    #[must_use]
    pub fn shader_errors(&self) -> &HashMap<PathBuf, String> {
        &self.shader_errors
    }

    /// Returns `true` while a GPU scene transition is actively blending.
    #[must_use]
    pub fn is_transitioning(&self) -> bool {
        self.transition.is_some()
    }

    fn ensure_luma_mask_loaded(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, path: &Path) {
        let key = path.to_path_buf();
        if !self.luma_mask_cache.contains_key(&key) {
            match load_image_texture(
                device,
                queue,
                &self.texture_bind_group_layout,
                &self.sampler,
                path,
            ) {
                Ok(tex) => {
                    self.shader_errors.remove(&key);
                    self.luma_mask_cache.insert(key.clone(), tex);
                }
                Err(err) => {
                    warn!(path = %path.display(), error = %err, "Failed to load luma matte mask image");
                    self.shader_errors
                        .insert(key.clone(), format!("Luma matte: {err}"));
                }
            }
        }

        let desired_view = self
            .luma_mask_cache
            .get(&key)
            .map_or(&self.luma_default_texture.view, |tex| &tex.view);

        if self.active_luma_mask_key.as_deref() != Some(path) {
            self.transition_bind_group = Self::create_transition_bind_group(
                device,
                &self.transition_tex_bgl,
                &self.outgoing_view,
                &self.incoming_view,
                &self.sampler,
                desired_view,
            );
            self.active_luma_mask_key = Some(key);
        }
    }

    fn sync_default_luma_binding(&mut self, device: &wgpu::Device) {
        if self.active_luma_mask_key.is_some() {
            self.transition_bind_group = Self::create_transition_bind_group(
                device,
                &self.transition_tex_bgl,
                &self.outgoing_view,
                &self.incoming_view,
                &self.sampler,
                &self.luma_default_texture.view,
            );
            self.active_luma_mask_key = None;
        }
    }

    fn resolve_custom_transition_pipeline(
        &mut self,
        device: &wgpu::Device,
        path: &Path,
    ) -> Option<&wgpu::RenderPipeline> {
        const RELOAD_CHECK_INTERVAL: Duration = Duration::from_millis(250);
        let now = Instant::now();
        let disk_mtime = fs::metadata(path).and_then(|m| m.modified()).ok();

        let needs_reload = match self.custom_transition_cache.get(path) {
            Some(cached) => {
                now.duration_since(cached.last_checked) >= RELOAD_CHECK_INTERVAL
                    && cached.modified != disk_mtime
            }
            None => true,
        };

        if needs_reload {
            let entry = compile_custom_wgsl_pipeline(
                device,
                path,
                disk_mtime,
                now,
                wrap_user_transition_wgsl,
                &self.transition_pipeline_layout,
                "fs_transition",
                None,
                &mut self.shader_errors,
            );
            self.custom_transition_cache
                .insert(path.to_path_buf(), entry);
        } else if let Some(cached) = self.custom_transition_cache.get_mut(path) {
            cached.last_checked = now;
        }

        self.custom_transition_cache
            .get(path)
            .and_then(|entry| entry.pipeline.as_ref())
    }

    fn resolve_custom_filter_pipeline(
        &mut self,
        device: &wgpu::Device,
        path: &Path,
    ) -> Option<&wgpu::RenderPipeline> {
        const RELOAD_CHECK_INTERVAL: Duration = Duration::from_millis(250);
        let now = Instant::now();
        let disk_mtime = fs::metadata(path).and_then(|m| m.modified()).ok();

        let needs_reload = match self.custom_filter_cache.get(path) {
            Some(cached) => {
                now.duration_since(cached.last_checked) >= RELOAD_CHECK_INTERVAL
                    && cached.modified != disk_mtime
            }
            None => true,
        };

        if needs_reload {
            let entry = compile_custom_wgsl_pipeline(
                device,
                path,
                disk_mtime,
                now,
                wrap_user_filter_wgsl,
                &self.custom_filter_pipeline_layout,
                "fs_filter",
                Some(wgpu::BlendState::ALPHA_BLENDING),
                &mut self.shader_errors,
            );
            self.custom_filter_cache.insert(path.to_path_buf(), entry);
        } else if let Some(cached) = self.custom_filter_cache.get_mut(path) {
            cached.last_checked = now;
        }

        self.custom_filter_cache
            .get(path)
            .and_then(|entry| entry.pipeline.as_ref())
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

    /// Returns the underlying off-screen Studio Mode Preview [`wgpu::Texture`].
    #[must_use]
    pub const fn preview_texture(&self) -> &wgpu::Texture {
        &self.preview_target.texture
    }

    /// Returns the Multiview thumbnail texture view for `scene_id`, if rendered.
    #[must_use]
    pub fn multiview_view(&self, scene_id: SceneId) -> Option<&wgpu::TextureView> {
        self.multiview_targets.get(&scene_id).map(|t| &t.view)
    }

    /// Returns the underlying Multiview thumbnail [`wgpu::Texture`] for `scene_id`, if rendered.
    #[must_use]
    pub fn multiview_texture(&self, scene_id: SceneId) -> Option<&wgpu::Texture> {
        self.multiview_targets.get(&scene_id).map(|t| &t.texture)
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

        // Pre-resolve any external WGSL transition/filter shaders before starting passes.
        if let Some(ref tr) = self.transition {
            match tr.config.kind {
                TransitionKind::CustomShader {
                    shader_path: Some(ref shader_path),
                } => {
                    let path = shader_path.clone();
                    self.resolve_custom_transition_pipeline(device, &path);
                    self.sync_default_luma_binding(device);
                }
                TransitionKind::LumaMatte {
                    mask_path: Some(ref mask_path),
                    ..
                } => {
                    let path = mask_path.clone();
                    self.ensure_luma_mask_loaded(device, queue, &path);
                }
                _ => {
                    self.sync_default_luma_binding(device);
                }
            }
        }

        let mut custom_filter_paths: Vec<PathBuf> = Vec::new();
        let mut custom_filter_count = 0usize;
        let mut extra_draw_slots = 1usize; // Slot 0 = full-canvas identity passthrough.
        for (sid, target_kind) in &pass_specs {
            let Some(scene) = scenes.iter().find(|s| s.id == *sid) else {
                continue;
            };
            for item in &scene.items {
                if !scene.is_effectively_visible(item)
                    || matches!(item.kind, SourceKind::Group { .. })
                {
                    continue;
                }
                extra_draw_slots += 1;
                let item_custom_count = item
                    .filters
                    .iter()
                    .filter_map(|f| match f {
                        VideoFilter::CustomShader {
                            enabled: true,
                            shader_path: Some(shader_path),
                            ..
                        } => Some(shader_path),
                        _ => None,
                    })
                    .inspect(|p| custom_filter_paths.push((*p).clone()))
                    .count();
                if item_custom_count > 0 {
                    custom_filter_count += item_custom_count;
                    extra_draw_slots += 1; // Blit back into scene target.
                }
            }
            if !matches!(target_kind, PassTarget::Multiview(_)) {
                let mut pending_builtin = false;
                for f in &scene.filters {
                    if !f.is_enabled() {
                        continue;
                    }
                    match f {
                        VideoFilter::CustomShader {
                            shader_path: Some(shader_path),
                            ..
                        } => {
                            if pending_builtin {
                                extra_draw_slots += 1;
                                pending_builtin = false;
                            }
                            custom_filter_paths.push(shader_path.clone());
                            custom_filter_count += 1;
                        }
                        VideoFilter::CustomShader {
                            shader_path: None, ..
                        } => {}
                        _ => {
                            pending_builtin = true;
                        }
                    }
                }
                if pending_builtin {
                    extra_draw_slots += 1;
                }
            }
        }
        for path in custom_filter_paths {
            self.resolve_custom_filter_pipeline(device, &path);
        }

        if extra_draw_slots > self.uniform_capacity_slots {
            let new_slots = extra_draw_slots.next_power_of_two();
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
        if custom_filter_count > self.custom_filter_capacity_slots {
            let new_slots = custom_filter_count.next_power_of_two();
            let (buffer, bind_group) = Self::allocate_typed_uniform_buffer(
                device,
                &self.custom_filter_uniform_bgl,
                self.custom_filter_alignment,
                new_slots,
                std::mem::size_of::<CustomFilterUniforms>(),
                "custom_filter_uniforms",
            );
            self.custom_filter_uniform_buffer = buffer;
            self.custom_filter_uniform_bg = bind_group;
            self.custom_filter_capacity_slots = new_slots;
        }

        let align = self.uniform_alignment as usize;
        self.uniform_staging.clear();
        self.uniform_staging
            .resize(extra_draw_slots.saturating_mul(align), 0);

        let cf_align = self.custom_filter_alignment as usize;
        self.custom_filter_staging.clear();
        self.custom_filter_staging
            .resize(custom_filter_count.saturating_mul(cf_align), 0);

        let identity_draw = DrawUniforms::full_canvas_filters(canvas, &[]);
        let identity_bytes = bytemuck::bytes_of(&identity_draw);
        self.uniform_staging[..identity_bytes.len()].copy_from_slice(identity_bytes);
        let identity_offset: u32 = 0;

        enum SceneFilterStep {
            BuiltIn(u32),
            Custom { path: PathBuf, uniform_offset: u32 },
        }

        struct PreparedItemDraw {
            item_idx: usize,
            draw_offset: u32,
            blit_offset: Option<u32>,
            custom_filters: Vec<(PathBuf, u32)>,
        }

        struct PreparedPass {
            scene_idx: usize,
            target_kind: PassTarget,
            draws: Vec<PreparedItemDraw>,
            scene_filters: Vec<SceneFilterStep>,
        }

        let time_sec = self.start_time.elapsed().as_secs_f32();
        let mut pass_draws: Vec<PreparedPass> = Vec::with_capacity(pass_specs.len());
        let mut slot = 1usize;
        let mut cf_slot = 0usize;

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
                let draw_offset = (slot * align) as u32;
                let bytes = bytemuck::bytes_of(&uniforms);
                self.uniform_staging[draw_offset as usize..draw_offset as usize + bytes.len()]
                    .copy_from_slice(bytes);
                slot += 1;

                let mut custom_filters = Vec::new();
                for filter in &item.filters {
                    if let VideoFilter::CustomShader {
                        enabled: true,
                        shader_path: Some(shader_path),
                        intensity,
                        angle_deg,
                        color,
                    } = filter
                    {
                        let cf_uniform = CustomFilterUniforms {
                            intensity: *intensity,
                            angle_rad: angle_deg.to_radians(),
                            time_sec,
                            _pad: 0.0,
                            color: *color,
                        };
                        let cf_off = (cf_slot * cf_align) as u32;
                        let cf_bytes = bytemuck::bytes_of(&cf_uniform);
                        self.custom_filter_staging
                            [cf_off as usize..cf_off as usize + cf_bytes.len()]
                            .copy_from_slice(cf_bytes);
                        cf_slot += 1;
                        custom_filters.push((shader_path.clone(), cf_off));
                    }
                }

                let blit_offset = if custom_filters.is_empty() {
                    None
                } else {
                    let blit_off = (slot * align) as u32;
                    self.uniform_staging
                        [blit_off as usize..blit_off as usize + identity_bytes.len()]
                        .copy_from_slice(identity_bytes);
                    slot += 1;
                    Some(blit_off)
                };

                draws.push(PreparedItemDraw {
                    item_idx,
                    draw_offset,
                    blit_offset,
                    custom_filters,
                });
            }

            let mut scene_filters = Vec::new();
            if !matches!(target_kind, PassTarget::Multiview(_)) {
                let mut builtin_group: Vec<VideoFilter> = Vec::new();
                for filter in &scene.filters {
                    if !filter.is_enabled() {
                        continue;
                    }
                    match filter {
                        VideoFilter::CustomShader {
                            shader_path: Some(shader_path),
                            intensity,
                            angle_deg,
                            color,
                            ..
                        } => {
                            if !builtin_group.is_empty() {
                                let step_u =
                                    DrawUniforms::full_canvas_filters(canvas, &builtin_group);
                                let off = (slot * align) as u32;
                                let bytes = bytemuck::bytes_of(&step_u);
                                self.uniform_staging[off as usize..off as usize + bytes.len()]
                                    .copy_from_slice(bytes);
                                slot += 1;
                                scene_filters.push(SceneFilterStep::BuiltIn(off));
                                builtin_group.clear();
                            }
                            let cf_uniform = CustomFilterUniforms {
                                intensity: *intensity,
                                angle_rad: angle_deg.to_radians(),
                                time_sec,
                                _pad: 0.0,
                                color: *color,
                            };
                            let cf_off = (cf_slot * cf_align) as u32;
                            let cf_bytes = bytemuck::bytes_of(&cf_uniform);
                            self.custom_filter_staging
                                [cf_off as usize..cf_off as usize + cf_bytes.len()]
                                .copy_from_slice(cf_bytes);
                            cf_slot += 1;
                            scene_filters.push(SceneFilterStep::Custom {
                                path: shader_path.clone(),
                                uniform_offset: cf_off,
                            });
                        }
                        VideoFilter::CustomShader {
                            shader_path: None, ..
                        } => {}
                        _ => {
                            builtin_group.push(filter.clone());
                        }
                    }
                }
                if !builtin_group.is_empty() {
                    let step_u = DrawUniforms::full_canvas_filters(canvas, &builtin_group);
                    let off = (slot * align) as u32;
                    let bytes = bytemuck::bytes_of(&step_u);
                    self.uniform_staging[off as usize..off as usize + bytes.len()]
                        .copy_from_slice(bytes);
                    slot += 1;
                    scene_filters.push(SceneFilterStep::BuiltIn(off));
                }
            }

            pass_draws.push(PreparedPass {
                scene_idx,
                target_kind,
                draws,
                scene_filters,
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
        if cf_slot > 0 {
            let total_cf_bytes = cf_slot * cf_align;
            queue.write_buffer(
                &self.custom_filter_uniform_buffer,
                0,
                &self.custom_filter_staging[..total_cf_bytes],
            );
        }

        let active_transition = self.transition.as_ref().and_then(|tr| {
            TransitionState::evaluate_progress(&tr.config, tr.started_at.elapsed())
                .map(|progress| (progress, tr.config.clone()))
        });
        if active_transition.is_none() {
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
            scene_filters,
        } in pass_draws
        {
            let scene = &scenes[scene_idx];
            let (target_tex, target_view) = match target_kind {
                PassTarget::Nested(id) => {
                    let Some(target) = self.nested_targets.get(&id) else {
                        continue;
                    };
                    (&target.texture, &target.view)
                }
                PassTarget::Program => {
                    if active_transition.is_some() {
                        (&self.incoming_texture, &self.incoming_view)
                    } else {
                        (&self.output_texture, &self.output_view)
                    }
                }
                PassTarget::Preview => (&self.preview_target.texture, &self.preview_target.view),
                PassTarget::Multiview(id) => {
                    let Some(target) = self.multiview_targets.get(&id) else {
                        continue;
                    };
                    (&target.texture, &target.view)
                }
            };

            let mut need_clear = true;
            let mut idx = 0usize;
            while idx < draws.len() || need_clear {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("compositor_scene_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: target_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: if need_clear {
                                wgpu::LoadOp::Clear(clear_color)
                            } else {
                                wgpu::LoadOp::Load
                            },
                            store: wgpu::StoreOp::Store,
                        },
                        depth_slice: None,
                    })],
                    depth_stencil_attachment: None,
                    occlusion_query_set: None,
                    timestamp_writes: None,
                    multiview_mask: None,
                });
                need_clear = false;
                pass.set_pipeline(&self.pipeline);

                while idx < draws.len() && draws[idx].custom_filters.is_empty() {
                    let draw = &draws[idx];
                    let item = &scene.items[draw.item_idx];
                    let Some(tex_bg) = self.item_bind_group(item) else {
                        idx += 1;
                        continue;
                    };
                    pass.set_bind_group(0, tex_bg, &[]);
                    pass.set_bind_group(1, &self.uniform_bind_group, &[draw.draw_offset]);
                    pass.draw(0..6, 0..1);
                    idx += 1;
                }
                drop(pass);

                if idx < draws.len() && !draws[idx].custom_filters.is_empty() {
                    let draw = &draws[idx];
                    let item = &scene.items[draw.item_idx];
                    if let Some(tex_bg) = self.item_bind_group(item) {
                        {
                            let mut item_pass =
                                encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                    label: Some("compositor_item_custom_base"),
                                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                        view: &self.scratch_a.view,
                                        resolve_target: None,
                                        ops: wgpu::Operations {
                                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                            store: wgpu::StoreOp::Store,
                                        },
                                        depth_slice: None,
                                    })],
                                    depth_stencil_attachment: None,
                                    occlusion_query_set: None,
                                    timestamp_writes: None,
                                    multiview_mask: None,
                                });
                            item_pass.set_pipeline(&self.pipeline);
                            item_pass.set_bind_group(0, tex_bg, &[]);
                            item_pass.set_bind_group(
                                1,
                                &self.uniform_bind_group,
                                &[draw.draw_offset],
                            );
                            item_pass.draw(0..6, 0..1);
                        }

                        let mut read_a = true;
                        for (path, cf_off) in &draw.custom_filters {
                            let src_bg = if read_a {
                                &self.scratch_a.bind_group
                            } else {
                                &self.scratch_b.bind_group
                            };
                            let dst_view = if read_a {
                                &self.scratch_b.view
                            } else {
                                &self.scratch_a.view
                            };
                            let custom_pipe = self
                                .custom_filter_cache
                                .get(path)
                                .and_then(|c| c.pipeline.as_ref());
                            let mut fpass =
                                encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                    label: Some("compositor_item_custom_step"),
                                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                        view: dst_view,
                                        resolve_target: None,
                                        ops: wgpu::Operations {
                                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                            store: wgpu::StoreOp::Store,
                                        },
                                        depth_slice: None,
                                    })],
                                    depth_stencil_attachment: None,
                                    occlusion_query_set: None,
                                    timestamp_writes: None,
                                    multiview_mask: None,
                                });
                            if let Some(cp) = custom_pipe {
                                fpass.set_pipeline(cp);
                                fpass.set_bind_group(0, src_bg, &[]);
                                fpass.set_bind_group(1, &self.custom_filter_uniform_bg, &[*cf_off]);
                                fpass.draw(0..3, 0..1);
                            } else {
                                fpass.set_pipeline(&self.pipeline);
                                fpass.set_bind_group(0, src_bg, &[]);
                                fpass.set_bind_group(
                                    1,
                                    &self.uniform_bind_group,
                                    &[identity_offset],
                                );
                                fpass.draw(0..6, 0..1);
                            }
                            read_a = !read_a;
                        }

                        if let Some(blit_off) = draw.blit_offset {
                            let final_bg = if read_a {
                                &self.scratch_a.bind_group
                            } else {
                                &self.scratch_b.bind_group
                            };
                            let mut blit_pass =
                                encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                    label: Some("compositor_item_custom_blit"),
                                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                        view: target_view,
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
                            blit_pass.set_pipeline(&self.pipeline);
                            blit_pass.set_bind_group(0, final_bg, &[]);
                            blit_pass.set_bind_group(1, &self.uniform_bind_group, &[blit_off]);
                            blit_pass.draw(0..6, 0..1);
                        }
                    }
                    idx += 1;
                }
            }

            if !scene_filters.is_empty() {
                encoder.copy_texture_to_texture(
                    target_tex.as_image_copy(),
                    self.scratch_a.texture.as_image_copy(),
                    wgpu::Extent3d {
                        width: self.output_size[0],
                        height: self.output_size[1],
                        depth_or_array_layers: 1,
                    },
                );
                let mut read_a = true;
                for (step_idx, step) in scene_filters.iter().enumerate() {
                    let is_last = step_idx + 1 == scene_filters.len();
                    let src_bg = if read_a {
                        &self.scratch_a.bind_group
                    } else {
                        &self.scratch_b.bind_group
                    };
                    let dst_view = if is_last {
                        target_view
                    } else if read_a {
                        &self.scratch_b.view
                    } else {
                        &self.scratch_a.view
                    };
                    let mut sf_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("compositor_scene_filter_pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: dst_view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                store: wgpu::StoreOp::Store,
                            },
                            depth_slice: None,
                        })],
                        depth_stencil_attachment: None,
                        occlusion_query_set: None,
                        timestamp_writes: None,
                        multiview_mask: None,
                    });
                    match step {
                        SceneFilterStep::BuiltIn(u_off) => {
                            sf_pass.set_pipeline(&self.pipeline);
                            sf_pass.set_bind_group(0, src_bg, &[]);
                            sf_pass.set_bind_group(1, &self.uniform_bind_group, &[*u_off]);
                            sf_pass.draw(0..6, 0..1);
                        }
                        SceneFilterStep::Custom {
                            path,
                            uniform_offset,
                        } => {
                            let custom_pipe = self
                                .custom_filter_cache
                                .get(path)
                                .and_then(|c| c.pipeline.as_ref());
                            if let Some(cp) = custom_pipe {
                                sf_pass.set_pipeline(cp);
                                sf_pass.set_bind_group(0, src_bg, &[]);
                                sf_pass.set_bind_group(
                                    1,
                                    &self.custom_filter_uniform_bg,
                                    &[*uniform_offset],
                                );
                                sf_pass.draw(0..3, 0..1);
                            } else {
                                sf_pass.set_pipeline(&self.pipeline);
                                sf_pass.set_bind_group(0, src_bg, &[]);
                                sf_pass.set_bind_group(
                                    1,
                                    &self.uniform_bind_group,
                                    &[identity_offset],
                                );
                                sf_pass.draw(0..6, 0..1);
                            }
                        }
                    }
                    read_a = !read_a;
                }
            }
        }

        if let Some((progress, ref cfg)) = active_transition {
            let (kind_id, dir_id, intensity, angle_rad, softness, color, custom_path) =
                match &cfg.kind {
                    TransitionKind::Cut => (0u32, 0u32, cfg.intensity, 0.0, 0.05, cfg.color, None),
                    TransitionKind::Crossfade => {
                        (1u32, 0u32, cfg.intensity, 0.0, 0.05, cfg.color, None)
                    }
                    TransitionKind::Slide { direction } => {
                        let d = match direction {
                            SlideDirection::Left => 0u32,
                            SlideDirection::Right => 1u32,
                            SlideDirection::Up => 2u32,
                            SlideDirection::Down => 3u32,
                        };
                        (2u32, d, cfg.intensity, 0.0, 0.05, cfg.color, None)
                    }
                    TransitionKind::Wipe {
                        angle_deg,
                        softness,
                    } => (
                        3u32,
                        0u32,
                        cfg.intensity,
                        angle_deg.to_radians(),
                        *softness,
                        cfg.color,
                        None,
                    ),
                    TransitionKind::ZoomRotate => (
                        4u32,
                        0u32,
                        cfg.intensity,
                        cfg.angle_deg.to_radians(),
                        0.05,
                        cfg.color,
                        None,
                    ),
                    TransitionKind::LumaMatte { softness, .. } => {
                        (5u32, 0u32, cfg.intensity, 0.0, *softness, cfg.color, None)
                    }
                    TransitionKind::CustomShader { shader_path } => (
                        1u32,
                        0u32,
                        cfg.intensity,
                        cfg.angle_deg.to_radians(),
                        0.05,
                        cfg.color,
                        shader_path.as_ref(),
                    ),
                };

            let tr_uniform = TransitionUniforms {
                progress,
                kind: kind_id,
                direction: dir_id,
                intensity,
                angle_rad,
                softness,
                time_sec,
                _pad: 0.0,
                color,
            };
            queue.write_buffer(
                &self.transition_uniform_buffer,
                0,
                bytemuck::bytes_of(&tr_uniform),
            );

            let active_pipeline = custom_path
                .and_then(|p| self.custom_transition_cache.get(p))
                .and_then(|c| c.pipeline.as_ref())
                .unwrap_or(&self.transition_pipeline);

            let mut tr_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("compositor_transition_pass"),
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
            tr_pass.set_pipeline(active_pipeline);
            tr_pass.set_bind_group(0, &self.transition_bind_group, &[]);
            tr_pass.set_bind_group(1, &self.transition_uniform_bg, &[]);
            tr_pass.draw(0..3, 0..1);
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

    fn item_bind_group(&self, item: &SceneItem) -> Option<&wgpu::BindGroup> {
        match item.kind {
            SourceKind::Image { .. }
            | SourceKind::Frame { .. }
            | SourceKind::Text { .. }
            | SourceKind::ScreenCapture { .. }
            | SourceKind::Webcam { .. }
            | SourceKind::MediaFile { .. } => self
                .cached_sources
                .get(&item.id)
                .map(|c| &c.texture().bind_group),
            SourceKind::NestedScene { scene_id } => {
                self.nested_targets.get(&scene_id).map(|t| &t.bind_group)
            }
            SourceKind::Color { .. } => Some(&self.white_texture.bind_group),
            SourceKind::Group { .. } => None,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compile_custom_wgsl_pipeline(
    device: &wgpu::Device,
    path: &Path,
    modified: Option<SystemTime>,
    checked_at: Instant,
    wrap_source: fn(&str) -> String,
    pipeline_layout: &wgpu::PipelineLayout,
    entry_point: &str,
    blend: Option<wgpu::BlendState>,
    shader_errors: &mut HashMap<PathBuf, String>,
) -> CachedCustomPipeline {
    let key = path.to_path_buf();
    let raw_source = match fs::read_to_string(path) {
        Ok(src) => src,
        Err(err) => {
            let msg = format!("Erreur de lecture ({}): {err}", path.display());
            shader_errors.insert(key, msg);
            return CachedCustomPipeline {
                modified,
                last_checked: checked_at,
                pipeline: None,
            };
        }
    };

    let wrapped = wrap_source(&raw_source);
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("vexs_custom_wgsl"),
        source: wgpu::ShaderSource::Wgsl(wrapped.into()),
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("vexs_custom_wgsl_pipeline"),
        layout: Some(pipeline_layout),
        vertex: wgpu::VertexState {
            module: &module,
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
            module: &module,
            entry_point: Some(entry_point),
            targets: &[Some(wgpu::ColorTargetState {
                format: OUTPUT_TEXTURE_FORMAT,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        multiview_mask: None,
        cache: None,
    });

    if let Some(err) = pollster::block_on(scope.pop()) {
        let msg = format!("{err}");
        warn!(path = %path.display(), error = %msg, "Custom WGSL shader validation failed");
        shader_errors.insert(key, msg);
        CachedCustomPipeline {
            modified,
            last_checked: checked_at,
            pipeline: None,
        }
    } else {
        shader_errors.remove(&key);
        CachedCustomPipeline {
            modified,
            last_checked: checked_at,
            pipeline: Some(pipeline),
        }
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
