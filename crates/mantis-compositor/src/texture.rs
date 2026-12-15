//! GPU texture upload and image decoding helpers.

use std::fs;
use std::path::Path;

use mantis_platform::{PixelFormat, VideoFrame};

use crate::error::{CompositorError, Result};

/// Default logical dimensions for solid color sources before scaling.
pub const DEFAULT_COLOR_SOURCE_SIZE: [f32; 2] = [400.0, 300.0];

/// Default logical dimensions for a live video source before its first frame arrives.
pub const DEFAULT_VIDEO_SOURCE_SIZE: [f32; 2] = [1280.0, 720.0];

/// An uploaded 2D GPU texture together with its view and compositor bind group.
#[derive(Debug)]
pub struct GpuTexture {
    /// Underlying `wgpu` texture.
    pub texture: wgpu::Texture,
    /// Texture view bound to the fragment shader.
    pub view: wgpu::TextureView,
    /// Bind group containing `(texture_view, sampler)` at `@group(0)`.
    pub bind_group: wgpu::BindGroup,
    /// Texture pixel width.
    pub pixel_width: u32,
    /// Texture pixel height.
    pub pixel_height: u32,
    /// GPU pixel format (`Rgba8Unorm` or `Bgra8Unorm`).
    pub format: wgpu::TextureFormat,
    /// Logical width used for `Transform2D` layout calculations.
    pub logical_width: f32,
    /// Logical height used for `Transform2D` layout calculations.
    pub logical_height: f32,
}

impl GpuTexture {
    /// Returns the logical `[width, height]` in canvas pixels at `scale = [1.0, 1.0]`.
    #[must_use]
    pub const fn logical_size(&self) -> [f32; 2] {
        [self.logical_width, self.logical_height]
    }

    /// Updates this GPU texture in-place from a [`VideoFrame`], reallocating only if
    /// dimensions or format changed.
    pub fn update_from_video_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bind_group_layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        frame: &VideoFrame,
    ) -> Result<()> {
        let target_format = wgpu_format_for(frame.format);
        validate_frame_buffer(frame)?;

        if self.pixel_width != frame.width
            || self.pixel_height != frame.height
            || self.format != target_format
        {
            *self =
                create_gpu_texture_from_frame(device, queue, bind_group_layout, sampler, frame)?;
            return Ok(());
        }

        write_texture_bytes(
            queue,
            &self.texture,
            frame.width,
            frame.height,
            frame.stride_bytes,
            &frame.data,
        );
        Ok(())
    }
}

/// Maps a [`PixelFormat`] to its native `wgpu::TextureFormat`.
#[must_use]
pub const fn wgpu_format_for(format: PixelFormat) -> wgpu::TextureFormat {
    match format {
        PixelFormat::Rgba8 | PixelFormat::Rgbx8 => wgpu::TextureFormat::Rgba8Unorm,
        PixelFormat::Bgra8 | PixelFormat::Bgrx8 => wgpu::TextureFormat::Bgra8Unorm,
    }
}

fn validate_frame_buffer(frame: &VideoFrame) -> Result<()> {
    if frame.width == 0 || frame.height == 0 {
        return Err(CompositorError::InvalidDimensions {
            width: frame.width,
            height: frame.height,
        });
    }
    let min_stride = frame.width.saturating_mul(4);
    let stride = frame.stride_bytes.max(min_stride);
    let expected = (stride as usize).saturating_mul(frame.height as usize);
    if frame.data.len() < expected {
        return Err(CompositorError::BufferSizeMismatch {
            expected,
            actual: frame.data.len(),
        });
    }
    Ok(())
}

fn write_texture_bytes(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
    stride_bytes: u32,
    bytes: &[u8],
) {
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let effective_stride = stride_bytes.max(width.saturating_mul(4));
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(effective_stride),
            rows_per_image: Some(height),
        },
        size,
    );
}

fn create_gpu_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    bind_group_layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    params: TextureCreateParams<'_>,
) -> GpuTexture {
    let size = wgpu::Extent3d {
        width: params.pixel_width,
        height: params.pixel_height,
        depth_or_array_layers: 1,
    };

    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(params.label),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: params.format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    write_texture_bytes(
        queue,
        &texture,
        params.pixel_width,
        params.pixel_height,
        params.stride_bytes,
        params.bytes,
    );

    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("compositor_source_bind_group"),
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

    GpuTexture {
        texture,
        view,
        bind_group,
        pixel_width: params.pixel_width,
        pixel_height: params.pixel_height,
        format: params.format,
        logical_width: params.logical_size[0],
        logical_height: params.logical_size[1],
    }
}

struct TextureCreateParams<'a> {
    pixel_width: u32,
    pixel_height: u32,
    stride_bytes: u32,
    format: wgpu::TextureFormat,
    logical_size: [f32; 2],
    bytes: &'a [u8],
    label: &'a str,
}

/// Allocates and uploads a [`GpuTexture`] from a [`VideoFrame`].
pub fn create_gpu_texture_from_frame(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    bind_group_layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    frame: &VideoFrame,
) -> Result<GpuTexture> {
    validate_frame_buffer(frame)?;
    Ok(create_gpu_texture(
        device,
        queue,
        bind_group_layout,
        sampler,
        TextureCreateParams {
            pixel_width: frame.width,
            pixel_height: frame.height,
            stride_bytes: frame.stride_bytes,
            format: wgpu_format_for(frame.format),
            logical_size: [frame.width as f32, frame.height as f32],
            bytes: &frame.data,
            label: "compositor_video_frame",
        },
    ))
}

/// Descriptor for uploading an RGBA8 pixel buffer as a [`GpuTexture`].
#[derive(Debug, Clone, Copy)]
pub struct RgbaUploadDesc<'a> {
    /// Texture width in pixels.
    pub pixel_width: u32,
    /// Texture height in pixels.
    pub pixel_height: u32,
    /// Logical `[width, height]` in canvas pixels at `scale = [1.0, 1.0]`.
    pub logical_size: [f32; 2],
    /// Tightly packed `Rgba8Unorm` pixel bytes.
    pub rgba_bytes: &'a [u8],
    /// Debug label for the GPU texture.
    pub label: &'a str,
}

/// Uploads raw `Rgba8Unorm` bytes into a new [`GpuTexture`].
pub fn upload_rgba_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    bind_group_layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    desc: RgbaUploadDesc<'_>,
) -> Result<GpuTexture> {
    let RgbaUploadDesc {
        pixel_width,
        pixel_height,
        logical_size,
        rgba_bytes,
        label,
    } = desc;

    if pixel_width == 0 || pixel_height == 0 {
        return Err(CompositorError::InvalidDimensions {
            width: pixel_width,
            height: pixel_height,
        });
    }

    let expected = (pixel_width as usize)
        .saturating_mul(pixel_height as usize)
        .saturating_mul(4);
    if rgba_bytes.len() != expected {
        return Err(CompositorError::BufferSizeMismatch {
            expected,
            actual: rgba_bytes.len(),
        });
    }

    Ok(create_gpu_texture(
        device,
        queue,
        bind_group_layout,
        sampler,
        TextureCreateParams {
            pixel_width,
            pixel_height,
            stride_bytes: pixel_width * 4,
            format: wgpu::TextureFormat::Rgba8Unorm,
            logical_size,
            bytes: rgba_bytes,
            label,
        },
    ))
}

/// Decodes an image file (PNG, JPEG, WebP) from disk and uploads it to the GPU.
pub fn load_image_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    bind_group_layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    path: &Path,
) -> Result<GpuTexture> {
    let raw_bytes = fs::read(path).map_err(|source| CompositorError::Io {
        path: path.to_path_buf(),
        source,
    })?;

    let decoded =
        image::load_from_memory(&raw_bytes).map_err(|source| CompositorError::ImageDecode {
            path: path.to_path_buf(),
            source,
        })?;
    let rgba = decoded.to_rgba8();
    let (width, height) = rgba.dimensions();
    let label = format!("source_image:{}", path.display());

    upload_rgba_texture(
        device,
        queue,
        bind_group_layout,
        sampler,
        RgbaUploadDesc {
            pixel_width: width,
            pixel_height: height,
            logical_size: [width as f32, height as f32],
            rgba_bytes: rgba.as_raw(),
            label: &label,
        },
    )
}

/// Creates a 1x1 opaque white GPU texture tinted via shader uniforms for color sources.
pub fn create_white_pixel_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    bind_group_layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
) -> Result<GpuTexture> {
    upload_rgba_texture(
        device,
        queue,
        bind_group_layout,
        sampler,
        RgbaUploadDesc {
            pixel_width: 1,
            pixel_height: 1,
            logical_size: DEFAULT_COLOR_SOURCE_SIZE,
            rgba_bytes: &[255, 255, 255, 255],
            label: "compositor_white_pixel",
        },
    )
}
